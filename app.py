import time

import streamlit as st
from dotenv import load_dotenv

from src.ingest import ingest_pipeline
from src.qa import answer_question

load_dotenv()

st.set_page_config(page_title="PDF Q&A", layout="wide")
st.title("Searchable PDF Q&A")
st.caption("Ask questions over the two required research PDFs.")

with st.sidebar:
    st.subheader("Index Setup")
    if st.button("Build / Rebuild Vector Database"):
        with st.spinner("Downloading, parsing, chunking, and indexing PDFs..."):
            stats = ingest_pipeline()
        st.success("Indexing complete.")
        st.json(stats)

question = st.text_input("Enter your question")

if st.button("Get Answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        start = time.perf_counter()
        answer, docs = answer_question(question)
        elapsed = time.perf_counter() - start

        st.subheader("Final Answer")
        st.write(answer)

        st.subheader("Context Used")
        if not docs:
            st.info("No context retrieved. Build the vector DB first.")
        for idx, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source_file", "unknown")
            page = doc.metadata.get("page", "n/a")
            with st.expander(f"Chunk {idx} - {source} (page {page})"):
                st.write(doc.page_content)

        st.metric("Query Response Time (seconds)", f"{elapsed:.2f}")
