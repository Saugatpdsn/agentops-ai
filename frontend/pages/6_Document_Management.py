"""Document Management: upload, ingest, inspect, delete, and test retrieval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.api import ApiError, get_client
from components.ui import empty_state, error_box, fmt, hero, inject_css, json_viewer, section

st.set_page_config(page_title="AgentOps AI · Documents", page_icon="📄", layout="wide")
inject_css()
client = get_client()

hero(
    "Document Management",
    "Upload PDF, DOCX, TXT, or Markdown files, inspect indexed chunks, delete documents, and test retrieval.",
)

try:
    stats = client.knowledge_stats()
except ApiError as exc:
    error_box(exc)
    stats = None

if stats:
    columns = st.columns(6)
    columns[0].metric("Documents", fmt(stats.get("document_count")))
    columns[1].metric("Chunks", fmt(stats.get("chunk_count")))
    columns[2].metric("Embedding model", stats.get("embedding_model") or "—")
    columns[3].metric("Dimension", fmt(stats.get("embedding_dimension")))
    columns[4].metric("Chunk size", fmt(stats.get("chunk_size")))
    columns[5].metric("Overlap", fmt(stats.get("chunk_overlap")))
    if not stats.get("enabled"):
        st.warning("RAG is disabled. Set RAG_ENABLED=true to ingest and retrieve documents.")

upload_tab, text_tab, library_tab, search_tab = st.tabs(
    ["Upload file", "Paste text", "Library", "Test retrieval"]
)

with upload_tab:
    section("Upload a file", "Extensions are validated, size limits are enforced, and DOCX archives are checked.")
    uploaded = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "txt", "md", "markdown"],
        accept_multiple_files=False,
    )
    title = st.text_input("Title override (optional)")
    source = st.text_input("Source override (optional)")
    metadata_text = st.text_area("Metadata JSON (optional)", value="{}", height=100)
    if uploaded is not None and st.button("Ingest uploaded file"):
        try:
            metadata = json.loads(metadata_text or "{}")
            if not isinstance(metadata, dict):
                raise ValueError("Metadata must be a JSON object.")
            content = uploaded.getvalue()
            with st.spinner("Extracting, chunking, embedding, and indexing…"):
                result = client.upload_document(
                    filename=uploaded.name,
                    content=content,
                    title=title or None,
                    source=source or None,
                    metadata=json.dumps(metadata),
                )
            st.success(
                f"Ingested `{result['title']}`: {result['chunk_count']} chunks, "
                f"{'created' if result.get('created') else 'unchanged/replaced'}."
            )
            st.dataframe([result], use_container_width=True, hide_index=True)
        except (ValueError, ApiError) as exc:
            error_box(exc)

with text_tab:
    section("Ingest text directly", "Useful for quick tests without a file.")
    with st.form("ingest_text"):
        text_title = st.text_input("Title")
        text_source = st.text_input("Source", value="manual://note")
        content = st.text_area("Content", height=260)
        metadata_text = st.text_area("Metadata JSON", value="{}", height=90)
        submitted = st.form_submit_button("Ingest text")
    if submitted:
        try:
            metadata = json.loads(metadata_text or "{}")
            if not isinstance(metadata, dict):
                raise ValueError("Metadata must be a JSON object.")
            with st.spinner("Chunking, embedding, and indexing…"):
                result = client.ingest_text(
                    title=text_title,
                    content=content,
                    source=text_source,
                    metadata=metadata,
                )
            st.success(f"Ingested {result['chunk_count']} chunks.")
            st.dataframe([result], use_container_width=True, hide_index=True)
        except (ValueError, ApiError) as exc:
            error_box(exc)

with library_tab:
    section("Indexed documents", "Metadata comes from Chroma; document text is only shown on demand.")
    try:
        documents_payload = client.list_documents()
        documents = documents_payload.get("documents", [])
    except ApiError as exc:
        error_box(exc)
        documents = []

    if not documents:
        empty_state("No documents are indexed yet.")
    else:
        st.dataframe(
            [
                {
                    "title": item.get("title"),
                    "source": item.get("source"),
                    "chunks": item.get("chunk_count"),
                    "mime_type": item.get("mime_type"),
                    "created_at": item.get("created_at"),
                    "document_id": item.get("document_id"),
                }
                for item in documents
            ],
            use_container_width=True,
            hide_index=True,
        )
        document_ids = [item["document_id"] for item in documents]
        selected = st.selectbox("Inspect document", document_ids)
        try:
            detail = client.get_document(selected)
            st.markdown(f"**{detail.get('title')}**")
            st.caption(
                f"{detail.get('source')} · {detail.get('chunk_count')} chunks · "
                f"{detail.get('mime_type') or 'unknown type'} · {detail.get('created_at')}"
            )
            st.json(detail.get("metadata") or {})
            with st.expander("Chunks", expanded=False):
                st.dataframe(
                    [
                        {
                            "index": chunk.get("chunk_index"),
                            "chars": chunk.get("char_end", 0) - chunk.get("char_start", 0),
                            "text": (chunk.get("text") or "")[:240],
                        }
                        for chunk in detail.get("chunks", [])
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            json_viewer(detail, label="Raw document detail")
        except ApiError as exc:
            error_box(exc)

        confirm = st.checkbox("Confirm deletion of the selected document")
        if st.button("Delete document", disabled=not confirm):
            try:
                result = client.delete_document(selected)
                st.success(f"Deleted {result.get('deleted_chunks', 0)} chunks.")
                st.rerun()
            except ApiError as exc:
                error_box(exc)

with search_tab:
    section("Test retrieval", "Runs the same semantic search used by grounded answers.")
    with st.form("retrieval_test"):
        query = st.text_input("Query", value="What is this knowledge base about?")
        top_k = st.slider("Top-k", 1, 12, 4)
        submitted = st.form_submit_button("Search")
    if submitted:
        try:
            with st.spinner("Searching…"):
                result = client.search(query, top_k=top_k)
            st.caption(
                f"{result.get('count')} hit(s) · embedding `{result.get('embedding_model')}` · "
                f"{fmt(result.get('latency_ms'), digits=1)} ms"
            )
            hits = result.get("results", [])
            if not hits:
                empty_state("No chunks matched. Try another query or ingest a relevant document.")
            for hit in hits:
                with st.expander(
                    f"{hit.get('title')} · chunk {hit.get('chunk_index')} · score {fmt(hit.get('score'), digits=4)}"
                ):
                    st.write(hit.get("text"))
                    st.caption(f"{hit.get('source')} · {hit.get('chunk_id')}")
            json_viewer(result, label="Raw search response")
        except ApiError as exc:
            error_box(exc)
