# Searchable PDF Q&A (Interview Task)

This project builds a basic Retrieval-Augmented Generation (RAG) app over two required PDFs.

## What it does

- Downloads the 2 PDFs from the task prompt.
- Extracts text page-by-page using `PyPDFLoader`.
- Splits text into meaningful chunks using `RecursiveCharacterTextSplitter`.
- Converts chunks into embeddings and stores them in local `Chroma` DB.
- Generates answers with a free local Hugging Face model (`google/flan-t5-base`).
- Provides a Streamlit UI to:
  - Enter a question
  - Retrieve relevant chunks
  - Show final answer
  - Show context used
  - Display query response time

## Tech stack

- Python
- LangChain
- Chroma
- Streamlit

## Project structure

- `app.py` - Streamlit frontend
- `src/config.py` - constants and paths
- `src/ingest.py` - download, parse, chunk, embed, store
- `src/qa.py` - retrieval and answer generation
- `scripts/run_ingest.py` - optional ingestion-only entrypoint

## Setup

1. Create a virtual environment and activate it.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

No OpenAI API key is required. The app is fully local and free to run after dependency installation.

## Run

```bash
streamlit run app.py
```

In the app:

1. Click **Build / Rebuild Vector Database**
2. Ask a question in the text box
3. Click **Get Answer**

## Notes

- Vector DB is stored in `data/chroma`.
- PDFs are stored in `data/pdfs`.
- First-time ingestion can take a few minutes based on network and hardware.
- First question can be slower while the local answer model loads into memory.
