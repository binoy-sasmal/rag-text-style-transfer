"""
Entry point: RAG-powered text style transfer.

Usage:
    python app.py

Set HUGGINGFACEHUB_API_TOKEN in your environment:
    export HUGGINGFACEHUB_API_TOKEN=your_token_here
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from config import ChunkConfig, EmbeddingConfig, LLMConfig, RetrieverConfig
from src.chain import build_qa_chain, build_style_transfer_chain
from src.loader import doc_stats, urls_to_documents
from src.retriever import build_ensemble

URLS = [
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Machine_learning",
]

DEMO_STYLE_TRANSFERS = [
    {
        "text": "Artificial intelligence is transforming industries worldwide.",
        "style": "a cooking recipe",
    },
    {
        "text": "Machine learning models learn patterns from data.",
        "style": "a Shakespearean sonnet",
    },
]

DEMO_QUESTIONS = [
    "What are the main applications of machine learning?",
    "How does reinforcement learning differ from supervised learning?",
]


def main():
    chunk_cfg = ChunkConfig()
    embed_cfg = EmbeddingConfig()
    ret_cfg = RetrieverConfig()
    llm_cfg = LLMConfig()

    print(f"Scraping {len(URLS)} URLs...")
    docs = urls_to_documents(URLS, chunk_cfg)
    stats = doc_stats(docs)
    print(f"  {stats['num_docs']} chunks | avg {stats['avg_words']:.0f} words each")

    print("Building ensemble retriever (BM25 + Chroma)...")
    retriever = build_ensemble(docs, embed_cfg, ret_cfg)

    style_transfer = build_style_transfer_chain(retriever, llm_cfg)
    qa = build_qa_chain(retriever, llm_cfg)

    print("\n" + "=" * 60)
    print("STYLE TRANSFER DEMO")
    print("=" * 60)
    for demo in DEMO_STYLE_TRANSFERS:
        print(f"\nOriginal : {demo['text']}")
        print(f"Style    : {demo['style']}")
        result = style_transfer(demo["text"], demo["style"])
        print(f"Output   :\n{result}\n")

    print("=" * 60)
    print("Q&A DEMO")
    print("=" * 60)
    for question in DEMO_QUESTIONS:
        print(f"\nQ: {question}")
        answer = qa.invoke(question)
        print(f"A: {answer}\n")


if __name__ == "__main__":
    main()
