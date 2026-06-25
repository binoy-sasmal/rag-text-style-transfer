from typing import List

from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEndpoint

from config import LLMConfig

STYLE_TRANSFER_TEMPLATE = """\
You are a writing style transfer assistant.

Rewrite the following text in the style of '{style}'.
Use the provided context to make the rewrite more grounded and accurate.

Context:
{context}

Original Text:
{original_text}

Rewritten Text:"""

RAG_QA_TEMPLATE = """\
Answer the question using only the provided context.

Context:
{context}

Question: {question}

Answer:"""


def _format_docs(docs: List[Document]) -> str:
    if not docs:
        return "No relevant context found."
    return "\n\n".join(
        f"[{i+1}] {d.page_content.strip()}" for i, d in enumerate(docs)
    )


def build_llm(cfg: LLMConfig) -> HuggingFaceEndpoint:
    return HuggingFaceEndpoint(repo_id=cfg.repo_id, temperature=cfg.temperature)


def build_style_transfer_chain(retriever, llm_cfg: LLMConfig):
    """RAG chain for style transfer: retrieves context, then rewrites text in target style."""
    llm = build_llm(llm_cfg)
    prompt = PromptTemplate(
        input_variables=["style", "context", "original_text"],
        template=STYLE_TRANSFER_TEMPLATE,
    )

    def run(original_text: str, style: str) -> str:
        docs = retriever.invoke(original_text)
        context = _format_docs(docs)
        return (prompt | llm | StrOutputParser()).invoke({
            "style": style,
            "context": context,
            "original_text": original_text,
        })

    return run


def build_qa_chain(retriever, llm_cfg: LLMConfig):
    """Standard RAG Q&A chain."""
    llm = build_llm(llm_cfg)
    prompt = PromptTemplate.from_template(RAG_QA_TEMPLATE)
    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
