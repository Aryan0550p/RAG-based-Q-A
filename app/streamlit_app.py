"""
Streamlit App: Interactive RAG-based Document Q&A System.
Upload documents, ask questions, see answers with source citations.
"""

import streamlit as st
import os
import tempfile
import time
from pathlib import Path

# Page config (must be first Streamlit command)
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Add project root to path for imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_chain import RAGChain


# =============================================================
# Session State Initialization
# =============================================================
def init_session_state():
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "ingestion_stats" not in st.session_state:
        st.session_state.ingestion_stats = None
    if "uploaded_files_count" not in st.session_state:
        st.session_state.uploaded_files_count = 0


init_session_state()


# =============================================================
# Sidebar: Configuration & File Upload
# =============================================================
with st.sidebar:
    st.title("⚙️ Configuration")

    # LLM Provider
    llm_provider = st.selectbox(
        "LLM Provider",
        ["ollama", "openai"],
        index=0,
        help="Ollama runs locally (free). OpenAI requires API key.",
    )

    if llm_provider == "openai":
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
            help="Enter your OpenAI API key",
        )
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

    # Retrieval settings
    st.divider()
    st.subheader("🔍 Retrieval Settings")
    use_hybrid = st.checkbox("Hybrid Search (Dense + BM25)", value=True)
    use_reranker = st.checkbox("Cross-Encoder Reranking", value=True)

    vector_store = st.selectbox(
        "Vector Store", ["faiss", "chroma"], index=0,
    )

    # File Upload
    st.divider()
    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md", "html"],
        accept_multiple_files=True,
    )

    # Process button
    if uploaded_files:
        if st.button("🚀 Process Documents", type="primary", use_container_width=True):
            with st.spinner("Processing documents..."):
                # Save uploaded files to temp directory
                temp_dir = tempfile.mkdtemp()
                file_paths = []
                for uf in uploaded_files:
                    fp = os.path.join(temp_dir, uf.name)
                    with open(fp, "wb") as f:
                        f.write(uf.getbuffer())
                    file_paths.append(fp)

                # Initialize RAG chain
                chain = RAGChain(
                    llm_provider=llm_provider,
                    vector_store_type=vector_store,
                    use_reranker=use_reranker,
                    use_hybrid=use_hybrid,
                )
                stats = chain.ingest(file_paths=file_paths)

                st.session_state.rag_chain = chain
                st.session_state.ingestion_stats = stats
                st.session_state.uploaded_files_count = len(uploaded_files)
                st.session_state.messages = []  # Reset chat

            st.success(f"✅ Processed {len(uploaded_files)} files!")

    # Stats
    if st.session_state.ingestion_stats:
        st.divider()
        st.subheader("📊 Pipeline Stats")
        stats = st.session_state.ingestion_stats
        col1, col2 = st.columns(2)
        col1.metric("Chunks", stats.get("total_chunks", 0))
        col2.metric("Files", stats.get("total_documents", 0))

    # Clear chat
    if st.session_state.messages:
        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.rag_chain:
                st.session_state.rag_chain.reset_memory()
            st.rerun()


# =============================================================
# Main Chat Area
# =============================================================
st.title("📚 RAG Document Q&A")

if not st.session_state.rag_chain:
    st.info(
        "👈 Upload documents in the sidebar and click **Process Documents** to get started.\n\n"
        "**Supported formats:** PDF, DOCX, TXT, MD, HTML\n\n"
        "**Features:**\n"
        "- 🔍 Hybrid search (semantic + keyword)\n"
        "- 🎯 Cross-encoder reranking\n"
        "- 💬 Multi-turn conversation memory\n"
        "- 📎 Source citations with page numbers"
    )
else:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("📎 Sources"):
                    for src in message["sources"]:
                        st.markdown(
                            f"**{src['source']}** (Page {src['page']}) — "
                            f"Relevance: {src['relevance']:.3f}\n\n"
                            f"_{src['preview']}_"
                        )
            if "timing" in message:
                st.caption(
                    f"⏱️ Retrieval: {message['timing']['retrieval']}s | "
                    f"Generation: {message['timing']['generation']}s | "
                    f"Total: {message['timing']['total']}s"
                )

    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        # Validate API key before querying
        if llm_provider == "openai" and not os.getenv("OPENAI_API_KEY"):
            st.error("⚠️ Please enter your OpenAI API Key in the sidebar before asking questions.")
            st.stop()

        # Display user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer
        with st.chat_message("assistant"):
            try:
                # Use streaming for better UX
                answer_placeholder = st.empty()
                with st.spinner("Retrieving relevant documents..."):
                    # Get the streaming response
                    token_stream, sources, scores = st.session_state.rag_chain.query_stream(question)
                
                # Stream the answer tokens and capture full answer
                full_answer = ""
                for token in token_stream:
                    full_answer += token
                    answer_placeholder.markdown(full_answer + "▌")  # Show cursor while streaming
                
                # Remove cursor and show final answer
                answer_placeholder.markdown(full_answer)
                
                # Get the final timing after streaming completes
                try:
                    # Access timing from the rag_chain (last query's timing)
                    timing = {
                        "retrieval": getattr(st.session_state.rag_chain, '_last_retrieval_time', 0),
                        "generation": getattr(st.session_state.rag_chain, '_last_generation_time', 0), 
                        "total": getattr(st.session_state.rag_chain, '_last_total_time', 0),
                    }
                except:
                    timing = {"retrieval": 0, "generation": 0, "total": 0}
                
            except ValueError as e:
                st.error(f"⚠️ {e}")
                st.stop()
            except Exception as e:
                if "timed out" in str(e).lower() or "timeout" in str(e).lower():
                    st.error("⏳ The model took too long to respond. Try a shorter question or fewer documents.")
                else:
                    st.error(f"❌ Error generating answer: {e}")
                st.stop()

            # Sources expander
            if 'sources' in locals():
                with st.expander("📎 Sources"):
                    for i, (doc, score) in enumerate(zip(sources, scores)):
                        source = doc.metadata.get("source", "Unknown")
                        page = doc.metadata.get("page_number", "N/A") 
                        preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                        st.markdown(
                            f"**{source}** (Page {page}) — "
                            f"Relevance: {score:.3f}\n\n"
                            f"_{preview}_"
                        )

            # Display timing information
            st.caption(
                f"⏱️ Retrieval: {timing['retrieval']}s | "
                f"Generation: {timing['generation']}s | "
                f"Total: {timing['total']}s"
            )

        # Save assistant message
        if 'full_answer' in locals():
            # Process sources into the expected dictionary format
            processed_sources = []
            if 'sources' in locals() and 'scores' in locals():
                for doc, score in zip(sources, scores):
                    processed_sources.append({
                        'source': doc.metadata.get('source', 'Unknown'),
                        'page': doc.metadata.get('page_number', 'N/A'),
                        'relevance': float(score),
                        'preview': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                    })
            
            st.session_state.messages.append({
                "role": "assistant", 
                "content": full_answer,
                "sources": processed_sources,
                "timing": timing if 'timing' in locals() else {},
            })
