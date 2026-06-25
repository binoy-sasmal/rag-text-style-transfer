# RAG Pipeline with Text Style Transfer

A **Retrieval-Augmented Generation (RAG)** system that rewrites text in any target style - poetry, Shakespeare, a cooking recipe - while keeping the content grounded through retrieved context. Built with LangChain, using a hybrid **BM25 + Chroma** ensemble retriever and Mistral-7B-Instruct.

---

## What It Does

1. **Scrapes** web content from specified URLs (e.g., Wikipedia articles)
2. **Chunks** the text into overlapping segments for efficient retrieval
3. **Indexes** chunks in both a BM25 sparse index and a Chroma vector store
4. **Retrieves** the most relevant chunks using an ensemble of lexical + semantic search
5. **Rewrites** your input text in a target style, grounded by the retrieved context

**Example outputs:**

> **Input:** "Artificial intelligence is transforming industries worldwide."  
> **Style:** "a cooking recipe"  
> **Output:** *"Ingredients: Large dataset, ML algorithms, performance measures. Instructions: 1. Gather your data... 2. Select your algorithms... Serve when model accuracy is satisfying."*

---

## Why Ensemble Retrieval?

| Method | Strength | Weakness |
|---|---|---|
| BM25 (sparse) | Exact keyword match, no setup cost | Misses synonyms and concepts |
| Chroma (dense) | Captures semantic meaning | Can drift from the query |
| **Ensemble (this project)** | **Best of both** | Slightly more latency |

The two retrievers are combined with configurable weights (default 50/50) using LangChain's `EnsembleRetriever`.

---

## Project Structure

```
rag-text-style-transfer/
├── config.py        # LLM, embedding, chunking, retriever settings
├── app.py           # Entry point: runs style transfer and Q&A demos
├── src/
│   ├── loader.py    # Web scraping, text parsing, chunking
│   ├── retriever.py # BM25, Chroma, and Ensemble retriever builders
│   └── chain.py     # LangChain RAG chains for style transfer and Q&A
├── data/            # (gitignored) local cache
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/binoy-sasmal/rag-text-style-transfer
cd rag-text-style-transfer
pip install -r requirements.txt
```

Set your HuggingFace token:

```bash
export HUGGINGFACEHUB_API_TOKEN=your_token_here
# Get one at: https://huggingface.co/settings/tokens
```

---

## Usage

### Run the demo

```bash
python app.py
```

This scrapes Wikipedia articles on AI and Machine Learning, builds the retriever, and runs both style transfer and Q&A demos.

### Use as a library

```python
from config import ChunkConfig, EmbeddingConfig, LLMConfig, RetrieverConfig
from src.loader import urls_to_documents
from src.retriever import build_ensemble
from src.chain import build_style_transfer_chain

docs = urls_to_documents(["https://en.wikipedia.org/wiki/Deep_learning"], ChunkConfig())
retriever = build_ensemble(docs, EmbeddingConfig(), RetrieverConfig())
style_transfer = build_style_transfer_chain(retriever, LLMConfig())

result = style_transfer(
    original_text="Deep learning uses neural networks to learn from data.",
    style="a motivational speech",
)
print(result)
```

### Configuration (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `chunk_size` | 1000 | Characters per chunk |
| `chunk_overlap` | 100 | Overlap between consecutive chunks |
| `top_k` | 5 | Documents returned per retriever |
| `bm25_weight` | 0.5 | Weight of BM25 in ensemble |
| `temperature` | 0.7 | LLM sampling temperature |

---

## Architecture

```
      User Input
   ┌──────────────┐
   │ original_text│   +   target style
   └──────┬───────┘
          │
          ▼
  ┌───────────────────────────────────────┐
  │         Ensemble Retriever            │
  │                                       │
  │  BM25 (lexical)  +  Chroma (semantic) │
  │  50% weight          50% weight       │
  └──────────────────┬────────────────────┘
                     │  top-k chunks
                     ▼
  ┌───────────────────────────────────────┐
  │         Style Transfer Prompt         │
  │                                       │
  │  "Rewrite in the style of {style}.   │
  │   Context: {retrieved_chunks}         │
  │   Original: {original_text}"          │
  └──────────────────┬────────────────────┘
                     │
                     ▼
         Mistral-7B-Instruct-v0.3
                     │
                     ▼
           Styled Output Text
```

---

## Key Concepts

**Retrieval-Augmented Generation (RAG)** - Augments an LLM's response with information retrieved from an external corpus, reducing hallucination and enabling domain-specific answers beyond the model's training data.

**Hybrid Retrieval** - BM25 ensures keyword precision (critical for technical terms); dense embeddings capture semantic relatedness (useful for paraphrases and concepts). Combining both consistently outperforms either method alone.

**Text Style Transfer** - Modifies the surface form and tone of text while preserving its semantic content. The RAG context grounds the style transfer in factual information from the retrieved documents.

**Sentence Transformers** - `all-mpnet-base-v2` maps text to a 768-dimensional dense vector space optimized for semantic textual similarity.

---

## References

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) - [arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)
- [LangChain RAG documentation](https://python.langchain.com/docs/tutorials/rag)
- [Chroma vector database](https://www.trychroma.com)
- [BM25 - Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25)
