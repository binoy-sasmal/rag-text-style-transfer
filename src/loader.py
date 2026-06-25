from typing import List

import requests
from bs4 import BeautifulSoup
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import ChunkConfig


def fetch_and_parse(url: str) -> str:
    """Fetch a webpage and return clean text."""
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def urls_to_documents(urls: List[str], chunk_cfg: ChunkConfig) -> List[Document]:
    """Scrape a list of URLs, parse text, and split into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_cfg.chunk_size,
        chunk_overlap=chunk_cfg.chunk_overlap,
    )
    all_docs: List[Document] = []
    for url in urls:
        raw = fetch_and_parse(url)
        chunks = splitter.create_documents([raw], metadatas=[{"source": url}])
        all_docs.extend(chunks)
    return all_docs


def doc_stats(docs: List[Document]) -> dict:
    words = [len(d.page_content.split()) for d in docs]
    chars = [len(d.page_content) for d in docs]
    return {
        "num_docs": len(docs),
        "avg_words": sum(words) / len(words) if words else 0,
        "avg_chars": sum(chars) / len(chars) if chars else 0,
    }
