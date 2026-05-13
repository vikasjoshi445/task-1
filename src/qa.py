from typing import List, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import pipeline

from src.config import CHROMA_DIR, TOP_K


def _load_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)


def retrieve_context(question: str, k: int = TOP_K) -> List[Document]:
    vectorstore = _load_vectorstore()
    return vectorstore.similarity_search(question, k=k)


def _context_block(docs: List[Document]) -> str:
    lines = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "n/a")
        lines.append(f"[{idx}] ({source} page {page})\n{doc.page_content}")
    return "\n\n".join(lines)


def _fallback_answer(question: str, docs: List[Document]) -> str:
    if not docs:
        return "I could not find relevant context in the indexed documents."
    first = docs[0].page_content.strip()
    return (
        "Local model could not generate a complete answer, so this is an extractive response.\n\n"
        f"Closest context for your question '{question}':\n\n{first[:1200]}"
    )


def _local_llm() -> HuggingFacePipeline:
    # Small instruct model that runs locally and is free to use.
    text2text = pipeline(
        task="text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=256,
    )
    return HuggingFacePipeline(pipeline=text2text)


def answer_question(question: str) -> Tuple[str, List[Document]]:
    docs = retrieve_context(question)
    context = _context_block(docs)

    try:
        llm = _local_llm()
        prompt = (
            "Answer only from the provided context. If context is insufficient, "
            "say so clearly.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}"
        )
        answer = llm.invoke(prompt)
    except Exception:
        answer = _fallback_answer(question, docs)

    return answer, docs
