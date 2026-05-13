import time
from pathlib import Path
from typing import List

import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, PDF_DIR, PDF_URLS


def _safe_filename_from_url(url: str) -> str:
    name = url.split("/")[-1] or "paper.pdf"
    if not name.endswith(".pdf"):
        name = f"{name}.pdf"
    return name


def download_pdfs(pdf_urls: List[str] = PDF_URLS, target_dir: Path = PDF_DIR) -> List[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    for url in pdf_urls:
        filename = _safe_filename_from_url(url)
        output_path = target_dir / filename
        if output_path.exists():
            saved_paths.append(output_path)
            continue

        response = requests.get(url, timeout=60)
        response.raise_for_status()
        output_path.write_bytes(response.content)
        saved_paths.append(output_path)

    return saved_paths


def load_documents(pdf_paths: List[Path]) -> List[Document]:
    docs: List[Document] = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        pdf_docs = loader.load()
        for doc in pdf_docs:
            doc.metadata["source_file"] = pdf_path.name
        docs.extend(pdf_docs)
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vector_db(chunks: List[Document], persist_dir: Path = CHROMA_DIR) -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    persist_dir.mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    return vectorstore


def ingest_pipeline() -> dict:
    start = time.perf_counter()
    pdf_paths = download_pdfs()
    docs = load_documents(pdf_paths)
    chunks = split_documents(docs)
    build_vector_db(chunks)
    duration = time.perf_counter() - start

    return {
        "pdf_count": len(pdf_paths),
        "page_count": len(docs),
        "chunk_count": len(chunks),
        "seconds": round(duration, 2),
    }
