from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma"

PDF_URLS = [
    "https://arxiv.org/pdf/2506.02153",
    "https://assets.anthropic.com/m/71876fabef0f0ed4/original/reasoning_models_paper.pdf",
]

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 4
