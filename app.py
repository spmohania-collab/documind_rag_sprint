import os
from pathlib import Path

import numpy as np
from pypdf import PdfReader
import streamlit as st
from google import genai

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None


class NumpyFlatIPIndex:
    """Drop-in NumPy cosine/inner-product index fallback when faiss-cpu is unavailable (e.g. Python 3.15)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors = np.empty((0, dim), dtype=np.float32)

    def add(self, vecs: np.ndarray) -> None:
        self.vectors = vecs if self.vectors.size == 0 else np.vstack([self.vectors, vecs])

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        sims = query @ self.vectors.T
        top_idx = np.argsort(-sims, axis=1)[:, :k]
        top_scores = np.take_along_axis(sims, top_idx, axis=1)
        return top_scores, top_idx


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    if faiss is not None:
        faiss.normalize_L2(vectors)
        return vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)

CHAT_MODELS = ["gemini-4-hydrogen", "gemini-4-argon", "gemini-3.5-flash-lite"]
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4
INDEX_PATH = Path(__file__).resolve().parent / "vector_store.faiss"

st.set_page_config(
    page_title="DocuMind RAG Assistant",
    page_icon="📚",
    layout="wide",
)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def extract_pdf_chunks(uploaded_files: list) -> list[dict]:
    """Extract text page-by-page from uploaded PDFs and chunk with metadata."""
    records: list[dict] = []
    for file in uploaded_files:
        reader = PdfReader(file)
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk in chunk_text(page_text):
                records.append(
                    {
                        "filename": file.name,
                        "page": page_idx,
                        "text": chunk,
                    }
                )
    return records


def embed_texts(client: genai.Client, texts: list[str], batch_size: int = 50) -> np.ndarray:
    """Generate L2-normalized float32 embeddings using Gemini's embedding model."""
    all_vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
        )
        all_vectors.extend(emb.values for emb in response.embeddings)

    vectors = _l2_normalize(np.array(all_vectors, dtype=np.float32))
    return vectors


def build_faiss_index(api_key: str, uploaded_files: list):
    """Extract PDF chunks, embed them, and store in a local vector index (FAISS or NumPy fallback)."""
    chunks = extract_pdf_chunks(uploaded_files)
    if not chunks:
        raise ValueError("No extractable text found in the uploaded PDFs.")

    client = genai.Client(api_key=api_key)
    vectors = embed_texts(client, [c["text"] for c in chunks])
    if faiss is not None:
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(INDEX_PATH))
    else:
        index = NumpyFlatIPIndex(vectors.shape[1])
        index.add(vectors)
        np.savez_compressed(INDEX_PATH.with_suffix(".npz"), vectors=vectors)
    return index, chunks


def retrieve_top_chunks(
    api_key: str,
    question: str,
    index,
    chunks: list[dict],
    top_k: int = TOP_K,
) -> list[dict]:
    """Embed the query and retrieve the top_k most relevant chunks from FAISS."""
    client = genai.Client(api_key=api_key)
    q_vec = embed_texts(client, [question])
    k = min(top_k, len(chunks))
    scores, indices = index.search(q_vec, k)

    results: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        item = dict(chunks[idx])
        item["score"] = float(score)
        results.append(item)
    return results


def answer_with_rag(
    api_key: str,
    question: str,
    retrieved: list[dict],
    primary_model: str,
) -> tuple[str, str]:
    """Answer strictly from retrieved chunks with [Filename, Page X] citations and 503/429 fallback."""
    context_blocks = [
        f"[{item['filename']}, Page {item['page']}]\n{item['text']}"
        for item in retrieved
    ]
    context_str = "\n\n---\n\n".join(context_blocks)

    system_instruction = (
        "You are DocuMind, a strict document-grounded RAG assistant. "
        "Answer the user's question using ONLY the provided context chunks. "
        "Every factual statement MUST include an exact inline citation in the format [Filename, Page X]. "
        "Do NOT use outside knowledge or extrapolate beyond the chunks. "
        "If the answer is not explicitly supported by the provided chunks, reply with exactly: "
        "Not found in the uploaded documents"
    )

    prompt = (
        f"Retrieved Context Chunks:\n\n{context_str}\n\n"
        f"Question: {question}"
    )

    client = genai.Client(api_key=api_key)
    candidates = [primary_model] + [m for m in CHAT_MODELS if m != primary_model]
    last_exc: Exception | None = None

    for model_name in candidates:
        try:
            interaction = client.interactions.create(
                model=model_name,
                system_instruction=system_instruction,
                input=prompt,
                store=False,
                timeout=25.0,
            )
            return (interaction.output_text or "Not found in the uploaded documents"), model_name
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            if "503" in err_str or "429" in err_str or "service_unavailable" in err_str or "rate" in err_str.lower():
                continue
            raise

    assert last_exc is not None
    raise last_exc


def main() -> None:
    st.title("DocuMind — RAG Document Assistant")
    st.caption(
        f"Upload PDFs, index page-level chunks ({CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap) "
        f"into FAISS with `{EMBEDDING_MODEL}`, and ask grounded questions with `[Filename, Page X]` citations."
    )

    with st.sidebar:
        st.header("Configuration")
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste your Gemini API key...",
        )
        selected_model = st.selectbox(
            "Chat Model (auto-fallback on 503/429)",
            options=CHAT_MODELS,
            index=0,
        )
        uploaded_files = st.file_uploader(
            "Upload PDF Documents",
            type=["pdf"],
            accept_multiple_files=True,
        )

        effective_api_key = api_key_input.strip() or os.environ.get("GEMINI_API_KEY", "").strip()

        if st.button("Index Documents", type="primary", use_container_width=True):
            if not effective_api_key:
                st.warning("Please paste your Gemini API key before indexing.")
            elif not uploaded_files:
                st.warning("Please upload at least one PDF file.")
            else:
                with st.spinner("Extracting pages, generating embeddings, and building FAISS index..."):
                    try:
                        index, chunks = build_faiss_index(effective_api_key, uploaded_files)
                        st.session_state["faiss_index"] = index
                        st.session_state["rag_chunks"] = chunks
                        st.session_state["indexed_files"] = [f.name for f in uploaded_files]
                        st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s).")
                    except Exception as exc:
                        st.error(f"Indexing error: {exc}")

        if "rag_chunks" in st.session_state:
            st.divider()
            st.metric("Indexed Chunks", len(st.session_state["rag_chunks"]))
            st.caption("Files: " + ", ".join(st.session_state.get("indexed_files", [])))

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Retrieved Context (Top 4 Chunks)"):
                    for src in msg["sources"]:
                        st.markdown(
                            f"**[{src['filename']}, Page {src['page']}]** *(score: {src['score']:.3f})*\n\n"
                            f"{src['text']}"
                        )

    if question := st.chat_input("Ask a question across your uploaded PDFs..."):
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not effective_api_key:
                reply = "Please paste your Gemini API key in the sidebar."
                st.warning(reply)
                st.session_state["messages"].append({"role": "assistant", "content": reply})
            elif "faiss_index" not in st.session_state or "rag_chunks" not in st.session_state:
                reply = "Please upload PDF documents and click **Index Documents** in the sidebar first."
                st.info(reply)
                st.session_state["messages"].append({"role": "assistant", "content": reply})
            else:
                with st.spinner("Searching FAISS index and generating grounded answer..."):
                    try:
                        retrieved = retrieve_top_chunks(
                            effective_api_key,
                            question,
                            st.session_state["faiss_index"],
                            st.session_state["rag_chunks"],
                            top_k=TOP_K,
                        )
                        answer, used_model = answer_with_rag(
                            effective_api_key,
                            question,
                            retrieved,
                            selected_model,
                        )
                        if used_model != selected_model:
                            st.caption(f"Fell back from `{selected_model}` to `{used_model}`.")
                        st.markdown(answer)
                        with st.expander("Retrieved Context (Top 4 Chunks)"):
                            for src in retrieved:
                                st.markdown(
                                    f"**[{src['filename']}, Page {src['page']}]** *(score: {src['score']:.3f})*\n\n"
                                    f"{src['text']}"
                                )
                        st.session_state["messages"].append(
                            {"role": "assistant", "content": answer, "sources": retrieved}
                        )
                    except Exception as exc:
                        err = f"RAG query failed: {exc}"
                        st.error(err)
                        st.session_state["messages"].append({"role": "assistant", "content": err})


if __name__ == "__main__":
    main()
