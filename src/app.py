# src/app.py
# The web interface for the entire RAG pipeline
# Streamlit turns this Python script into a web app
# No HTML, no CSS, no JavaScript needed
# Pure Python

import os
import sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Add src folder to path so we can import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from document_loader import load_document
from chunker import chunk_text
from embeddings import store_embeddings, load_vector_store
from rag_pipeline import query_documents

# ─────────────────────────────────────────────────────
# PAGE CONFIGURATION
# This must be the first Streamlit command
# Sets the browser tab title and layout
# ─────────────────────────────────────────────────────

st.set_page_config(
    page_title="Document Intelligence",
    page_icon="📄",
    layout="wide"
)

# ─────────────────────────────────────────────────────
# SESSION STATE
# Streamlit reruns the entire script on every
# user interaction. Session state persists data
# between reruns — like a conversation memory.
#
# Without session state:
#   user uploads file → asks question →
#   Streamlit reruns → file is gone
#
# With session state:
#   everything persists until browser closes
# ─────────────────────────────────────────────────────

if "messages" not in st.session_state:
    # messages stores the entire chat history
    # each message is a dict with role and content
    st.session_state.messages = []

if "document_loaded" not in st.session_state:
    # tracks whether a document has been indexed
    st.session_state.document_loaded = False

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# ─────────────────────────────────────────────────────
# SIDEBAR
# The left panel where user uploads documents
# ─────────────────────────────────────────────────────

with st.sidebar:
    st.title("📄 Document Intelligence")
    st.markdown("Upload a document and ask questions about it.")
    st.divider()

    # ── File uploader ─────────────────────────────────
    # st.file_uploader creates a drag and drop area
    # type parameter restricts which files are allowed
    uploaded_file = st.file_uploader(
        "Upload your document",
        type=["pdf", "docx", "txt"],
        help="Supported formats: PDF, Word, Text"
    )

    if uploaded_file is not None:
        # Show what was uploaded
        st.success(f"File: {uploaded_file.name}")

        # Process button — only index when user clicks
        if st.button("Process Document", type="primary"):

            # ── Save uploaded file to disk ─────────────
            # Streamlit gives us the file as bytes
            # We save it to uploads/ folder
            # so our document_loader can read it
            save_path = f"uploads/{uploaded_file.name}"
            os.makedirs("uploads", exist_ok=True)

            with open(save_path, "wb") as f:
                # getbuffer() gets the raw bytes
                f.write(uploaded_file.getbuffer())

            # ── Process the document ───────────────────
            # We use st.spinner to show a loading message
            with st.spinner("Reading document..."):
                try:
                    # Step 1: Load and extract text
                    text = load_document(save_path)

                    # Step 2: Split into chunks
                    chunks = chunk_text(
                        text=text,
                        source=uploaded_file.name
                    )

                    # Step 3: Embed and store
                    with st.spinner(
                        f"Creating embeddings for "
                        f"{len(chunks)} chunks..."
                    ):
                        import shutil
                        if os.path.exists("./chroma_db"):
                            shutil.rmtree("./chroma_db")
                        store_embeddings(chunks)

                    # Update session state
                    st.session_state.document_loaded = True
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.messages = []

                    st.success(
                        f"Ready! Indexed {len(chunks)} chunks."
                    )

                except ValueError as e:
                    st.error(f"Error: {e}")
                except Exception as e:
                    st.error(f"Could not process file: {e}")

    st.divider()

    # ── Document status ───────────────────────────────
    if st.session_state.document_loaded:
        st.info(f"Active: {st.session_state.document_name}")
    else:
        st.warning("No document loaded yet.")

    # ── Clear chat button ─────────────────────────────
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Built with LangChain + Groq + ChromaDB")


# ─────────────────────────────────────────────────────
# MAIN AREA
# The chat interface on the right side
# ─────────────────────────────────────────────────────

st.title("Ask questions about your document")

# Show welcome message if no document loaded
if not st.session_state.document_loaded:
    st.info(
        "Upload a document in the sidebar to get started. "
        "Supported formats: PDF, Word (.docx), Text (.txt)"
    )

    # Show example questions
    st.markdown("### What you can do")
    st.markdown("""
    - Upload your CV and ask: *What are my key skills?*
    - Upload a research paper and ask: *What is the main conclusion?*
    - Upload a contract and ask: *What are the payment terms?*
    - Upload lecture notes and ask: *Explain the key concepts*
    """)

# ── Display chat history ──────────────────────────────
# Loop through all previous messages and display them
# st.chat_message creates a chat bubble
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ── Chat input ────────────────────────────────────────
# st.chat_input creates the message box at the bottom
# It returns the text when user presses Enter
if prompt := st.chat_input("Ask a question about your document..."):

    # Check a document is loaded first
    if not st.session_state.document_loaded:
        st.warning("Please upload and process a document first.")

    else:
        # Add user message to chat history
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        # Display user message immediately
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate AI answer
        with st.chat_message("assistant"):
            with st.spinner("Searching document..."):
                try:
                    # This calls our entire RAG pipeline
                    result = query_documents(prompt)

                    answer = result["answer"]
                    sources = result["sources"]

                    # Display the answer
                    st.markdown(answer)

                    # Display source citation
                    if sources:
                        st.caption(
                            f"Source: {', '.join(sources)}"
                        )

                except Exception as e:
                    answer = f"Error generating answer: {e}"
                    st.error(answer)

        # Add assistant response to chat history
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })