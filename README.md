# DocuMind — Multi-PDF RAG Document Assistant

An interactive Retrieval-Augmented Generation (RAG) assistant built with **Streamlit**, **Google GenAI SDK (`google-genai`)**, **pypdf**, **FAISS** (with automatic NumPy cosine-similarity fallback on Python 3.15+), and **NumPy**.

## Features

- **Multi-PDF Ingestion**: Upload one or more PDFs, extract text page-by-page with `pypdf`, and split into overlapping `800`-character chunks (`150`-character overlap) preserving source filename and page number.
- **Vector Indexing**: Embeds document chunks using Gemini's `gemini-embedding-001` model and stores L2-normalized vectors in a local FAISS `IndexFlatIP` index (or `NumpyFlatIPIndex` fallback on Python 3.15).
- **Grounded Q&A with Exact Citations**: Retrieves the top 4 most relevant chunks per question and instructs Gemini (`gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.5-flash-lite` with automatic `503`/`429` fallback) to answer strictly from the retrieved context with `[Filename, Page X]` citations—or reply `"Not found in the uploaded documents"`.

## Project Structure

```text
documind_rag_sprint/
├── app.py             # Streamlit RAG application (PDF indexing, FAISS search, grounded chat)
├── requirements.txt   # Python dependencies
├── .gitignore         # Ignores .env, __pycache__/, *.faiss, and secret files
└── README.md          # Project documentation
```

## Setup & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch the app**:
   ```bash
   python -m streamlit run app.py
   ```
3. Open `http://localhost:8501` (or the port printed by Streamlit), paste your Gemini API key (or set `GEMINI_API_KEY`), upload PDFs, click **Index Documents**, and start chatting.
