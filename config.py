from dataclasses import dataclass


@dataclass
class LLMConfig:
    repo_id: str = "mistralai/Mistral-7B-Instruct-v0.3"
    temperature: float = 0.7


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
    collection_name: str = "rag-style-transfer"


@dataclass
class ChunkConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 100


@dataclass
class RetrieverConfig:
    top_k: int = 5
    bm25_weight: float = 0.5   # weight in ensemble (Chroma gets 1 - bm25_weight)
    chroma_weight: float = 0.5
