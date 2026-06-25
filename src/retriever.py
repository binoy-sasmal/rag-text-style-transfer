from typing import List

from langchain_community.retrievers import BM25Retriever as LCBm25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from config import EmbeddingConfig, RetrieverConfig


def build_bm25(docs: List[Document], k: int) -> LCBm25Retriever:
    retriever = LCBm25Retriever.from_documents(docs)
    retriever.k = k
    return retriever


def build_chroma(docs: List[Document], cfg: EmbeddingConfig, k: int) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=cfg.model_name)
    store = Chroma(
        collection_name=cfg.collection_name,
        embedding_function=embeddings,
    )
    store.add_documents(docs)
    return store.as_retriever(search_type="mmr", search_kwargs={"k": k})


def build_ensemble(
    docs: List[Document],
    embed_cfg: EmbeddingConfig,
    ret_cfg: RetrieverConfig,
) -> EnsembleRetriever:
    """Combine BM25 (lexical) and Chroma (semantic) retrievers."""
    bm25 = build_bm25(docs, ret_cfg.top_k)
    chroma = build_chroma(docs, embed_cfg, ret_cfg.top_k)
    return EnsembleRetriever(
        retrievers=[bm25, chroma],
        weights=[ret_cfg.bm25_weight, ret_cfg.chroma_weight],
    )
