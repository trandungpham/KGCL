"""
Baselines B1 - B7 (README section 5.2).

All baselines read the **same** per-image perception record dump so the
evaluation is information-symmetric: any one of them sees exactly the
fields the agentic loop sees, no more and no less.

Each baseline returns a 1-D ``np.ndarray`` of malignancy scores aligned
with the input record list. Where a baseline produces hard predictions
only (B1), the score is the binary 0/1.

Entry points:

* B1 — :func:`b1_diagnosis_head`
* B2 — :func:`b2_logistic_regression`
* B3 — :func:`b3_gradient_boosting`
* B4 — :func:`b4_mlp_gating`
* B5 — :func:`b5_knn_uniform_vote`
* B6 — :func:`b6_single_shot_llm`
* B7 — :func:`b7_agentic_loop`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..agent.aggregator import AggregatorConfig, aggregate
from ..agent.abstain    import AbstainConfig, abstain_check
from ..agent.loop       import AgentLoop, LLMCallable, LoopConfig
from ..perception.record import PerceptionRecord
from ..retrieval.retrieve import RetrievalQuery, Retriever


def _featurise(record: PerceptionRecord) -> np.ndarray:
    """Flatten a record into the fixed feature vector used by B2-B4."""
    return np.asarray(
        [record.diag_probs[1]]
        + list(record.clue_probs)
        + list(record.chaos_probs)
        + list(record.clue_confidence)
        + list(record.chaos_confidence),
        dtype=np.float32,
    )


# ----------------------------------------------------------------------
# B1 — Diagnosis head only
# ----------------------------------------------------------------------
def b1_diagnosis_head(records: Sequence[PerceptionRecord]) -> np.ndarray:
    return np.asarray([r.diag_probs[1] for r in records], dtype=np.float64)


# ----------------------------------------------------------------------
# B2 — Logistic regression fusion
# ----------------------------------------------------------------------
def b2_logistic_regression(
    train_records: Sequence[PerceptionRecord],
    train_labels:  Sequence[int],
    test_records:  Sequence[PerceptionRecord],
    C: float = 1.0,
) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    X_train = np.vstack([_featurise(r) for r in train_records])
    X_test  = np.vstack([_featurise(r) for r in test_records])
    y_train = np.asarray(train_labels, dtype=int)
    model = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


# ----------------------------------------------------------------------
# B3 — Gradient-boosted tree fusion
# ----------------------------------------------------------------------
def b3_gradient_boosting(
    train_records: Sequence[PerceptionRecord],
    train_labels:  Sequence[int],
    test_records:  Sequence[PerceptionRecord],
    n_estimators: int = 300,
    max_depth: int = 4,
) -> np.ndarray:
    try:
        from xgboost import XGBClassifier
        X_train = np.vstack([_featurise(r) for r in train_records])
        X_test  = np.vstack([_featurise(r) for r in test_records])
        y_train = np.asarray(train_labels, dtype=int)
        n_pos = max(int((y_train == 1).sum()), 1)
        n_neg = max(int((y_train == 0).sum()), 1)
        model = XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.05,
            scale_pos_weight=n_neg / n_pos, eval_metric="auc", use_label_encoder=False,
        )
        model.fit(X_train, y_train)
        return model.predict_proba(X_test)[:, 1]
    except ImportError:
        # Fall back to sklearn's gradient boosting if xgboost is absent.
        from sklearn.ensemble import GradientBoostingClassifier
        X_train = np.vstack([_featurise(r) for r in train_records])
        X_test  = np.vstack([_featurise(r) for r in test_records])
        y_train = np.asarray(train_labels, dtype=int)
        model = GradientBoostingClassifier(n_estimators=n_estimators, max_depth=max_depth)
        model.fit(X_train, y_train)
        return model.predict_proba(X_test)[:, 1]


# ----------------------------------------------------------------------
# B4 — Small MLP gating
# ----------------------------------------------------------------------
def b4_mlp_gating(
    train_records: Sequence[PerceptionRecord],
    train_labels:  Sequence[int],
    test_records:  Sequence[PerceptionRecord],
    hidden: int = 64,
    epochs: int = 200,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
) -> np.ndarray:
    import torch
    import torch.nn as nn
    X_train = torch.tensor(np.vstack([_featurise(r) for r in train_records]))
    y_train = torch.tensor(np.asarray(train_labels, dtype=np.float32))
    X_test  = torch.tensor(np.vstack([_featurise(r) for r in test_records]))

    in_dim = X_train.shape[1]
    model = nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(hidden, 1),
    )
    pos_weight = torch.tensor([
        max(1.0, (y_train == 0).sum().item() / max(1.0, (y_train == 1).sum().item()))
    ])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(X_train).squeeze(-1)
        loss = loss_fn(logits, y_train)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(X_test).squeeze(-1)).numpy()
    return scores.astype(np.float64)


# ----------------------------------------------------------------------
# B5 — Naive kNN retrieval (uniform vote)
# ----------------------------------------------------------------------
def b5_knn_uniform_vote(
    retriever: Retriever,
    test_records: Sequence[PerceptionRecord],
    k: int = 10,
) -> np.ndarray:
    scores = np.zeros(len(test_records), dtype=np.float64)
    for i, rec in enumerate(test_records):
        cases = retriever.search(rec.embedding, RetrievalQuery(k=k, mode="pure"))
        if not cases:
            scores[i] = rec.diag_probs[1]
            continue
        scores[i] = sum(c.label_idx for c in cases) / len(cases)
    return scores


# ----------------------------------------------------------------------
# B6 — Single-shot LLM
# ----------------------------------------------------------------------
def b6_single_shot_llm(
    retriever: Retriever,
    test_records: Sequence[PerceptionRecord],
    llm: LLMCallable,
    aggregator_config: Optional[AggregatorConfig] = None,
    abstain_config:    Optional[AbstainConfig]    = None,
) -> np.ndarray:
    """
    One retrieval call per case, no loop. The LLM picks the filters once;
    the aggregator handles the math.
    """
    loop = AgentLoop(
        retriever=retriever, llm=llm,
        aggregator_config=aggregator_config, abstain_config=abstain_config,
        loop_config=LoopConfig(max_iterations=1),
    )
    return np.asarray([loop.run(r).score for r in test_records], dtype=np.float64)


# ----------------------------------------------------------------------
# B7 — Full agentic loop
# ----------------------------------------------------------------------
def b7_agentic_loop(
    retriever: Retriever,
    test_records: Sequence[PerceptionRecord],
    llm: LLMCallable,
    aggregator_config: Optional[AggregatorConfig] = None,
    abstain_config:    Optional[AbstainConfig]    = None,
    loop_config:       Optional[LoopConfig]       = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (scores, abstain_flags).
    """
    loop = AgentLoop(
        retriever=retriever, llm=llm,
        aggregator_config=aggregator_config, abstain_config=abstain_config,
        loop_config=loop_config or LoopConfig(),
    )
    scores  = np.zeros(len(test_records), dtype=np.float64)
    abstain = np.zeros(len(test_records), dtype=bool)
    for i, rec in enumerate(test_records):
        decision = loop.run(rec)
        scores[i]  = decision.score
        abstain[i] = decision.abstain
    return scores, abstain
