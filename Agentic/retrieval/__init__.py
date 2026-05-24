"""FAISS retrieval over the labelled C&C corpus (sanity-check use only)."""

from .retrieve     import Retriever, RetrievedCase, RetrievalQuery, load_index
from .build_index  import encode_corpus, write_index, sanity_check_self_neighbour

__all__ = [
    "Retriever", "RetrievedCase", "RetrievalQuery", "load_index",
    "encode_corpus", "write_index", "sanity_check_self_neighbour",
]
