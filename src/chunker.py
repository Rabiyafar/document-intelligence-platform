# src/chunker.py
# This file is responsible for ONE thing only:
# Take a long string of text → return a list of chunks
#
# WHY DO WE CHUNK?
# ─────────────────
# Imagine your project_report.pdf has 8299 characters
# We cannot feed all 8299 characters to the AI every
# time someone asks a question because:
#
# 1. COST — AI APIs charge per token (word)
#           feeding 8299 chars every query = expensive
#
# 2. ACCURACY — AI gets confused with too much text
#               giving it 3 relevant paragraphs is better
#               than giving it the entire document
#
# 3. CONTEXT WINDOW — AI models have a maximum input size
#                     large documents exceed this limit
#
# SOLUTION: split the document into small chunks
# store each chunk separately
# at query time retrieve only the relevant chunks

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# ─────────────────────────────────────────────────────
# WHAT IS A CHUNK?
# A chunk is a small piece of text — typically
# 500 to 1000 characters long
#
# WHAT IS OVERLAP?
# Overlap means consecutive chunks share some text
#
# Example with chunk_size=20, overlap=5:
# Text:    "The cat sat on the mat in the room"
# Chunk 1: "The cat sat on the m"
# Chunk 2: "n the mat in the roo"  ← overlaps 5 chars
# Chunk 3: "n the room"
#
# WHY OVERLAP?
# Without overlap, if a sentence falls exactly at a
# chunk boundary it gets split in half and loses meaning
# Overlap ensures every idea appears fully in at least
# one chunk
# ─────────────────────────────────────────────────────

def chunk_text(
    text: str,
    source: str = "unknown",
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> list[Document]:
    """
    Split a long text string into overlapping chunks.

    Args:
        text        : the full text from document loader
        source      : filename — stored as metadata
                      so we know which file each chunk
                      came from
        chunk_size  : maximum characters per chunk
                      500 is a good starting point
        chunk_overlap: how many characters to repeat
                      between consecutive chunks
                      50 prevents meaning being cut off

    Returns:
        list of Document objects
        each Document has:
          .page_content → the chunk text
          .metadata     → dict with source, chunk number
    """

    # ── Step 1: Create the text splitter ─────────────
    #
    # WHY RecursiveCharacterTextSplitter?
    # It tries to split on natural boundaries in order:
    #   1. First tries to split on paragraph breaks \n\n
    #   2. Then on single newlines \n
    #   3. Then on sentences ending with . ! ?
    #   4. Then on spaces between words
    #   5. Only as last resort splits mid-character
    #
    # This means chunks respect natural text boundaries
    # A chunk will not split a sentence in half
    # if it can avoid it
    #
    # Compare to simple character splitting which just
    # cuts every 500 characters regardless of meaning
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,     # measure size in characters
        separators=[
            "\n\n",   # paragraph break — try this first
            "\n",     # line break — try this second
            ". ",     # sentence end — try this third
            " ",      # word boundary — try this fourth
            ""        # character — last resort
        ]
    )

    # ── Step 2: Split the text into chunks ───────────
    #
    # split_text() returns a plain list of strings
    # each string is one chunk of text
    raw_chunks = splitter.split_text(text)

    print(f"Text length  : {len(text)} characters")
    print(f"Chunk size   : {chunk_size} characters")
    print(f"Chunk overlap: {chunk_overlap} characters")
    print(f"Total chunks : {len(raw_chunks)}")

    # ── Step 3: Wrap each chunk in a Document object ──
    #
    # WHY Document objects?
    # A plain string only holds text
    # A Document object holds text PLUS metadata
    #
    # Metadata is extra information attached to each chunk
    # We store:
    #   source      → which file this chunk came from
    #   chunk_index → position of this chunk (0, 1, 2...)
    #   total_chunks→ how many chunks total
    #
    # This metadata is stored in ChromaDB alongside
    # the vector and is returned with search results
    # so we can show users "Source: project_report.pdf"
    documents = []

    for i, chunk in enumerate(raw_chunks):
        doc = Document(
            page_content=chunk,
            metadata={
                "source": source,
                "chunk_index": i,
                "total_chunks": len(raw_chunks),
                "chunk_size": chunk_size
            }
        )
        documents.append(doc)

    return documents


# ─────────────────────────────────────────────────────
# HELPER FUNCTION
# This gives us a readable summary of our chunks
# Useful for debugging and understanding what
# the chunker produced
# ─────────────────────────────────────────────────────

def print_chunk_summary(documents: list[Document]) -> None:
    """
    Print a readable summary of all chunks.
    Shows index, character count, and text preview.
    """

    print()
    print("=" * 60)
    print(f"CHUNK SUMMARY — {len(documents)} chunks total")
    print("=" * 60)

    for doc in documents:
        idx = doc.metadata["chunk_index"]
        size = len(doc.page_content)
        # show first 80 characters of each chunk
        preview = doc.page_content[:80].replace("\n", " ")

        print(f"Chunk {idx:02d} | {size:4d} chars | {preview}...")

    print("=" * 60)


# ─────────────────────────────────────────────────────
# TEST BLOCK
# Only runs when you execute this file directly
# ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import sys

    # Add parent directory to path so we can import
    # document_loader from the src folder
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from document_loader import load_document

    print("=" * 60)
    print("Testing Chunker")
    print("=" * 60)
    print()

    # ── Test 1: Chunk the sample PDF ─────────────────
    print("--- Test 1: Chunk sample PDF ---")
    print()

    sample_pdf = "uploads/sample.pdf"
    text = load_document(sample_pdf)

    chunks = chunk_text(
        text=text,
        source="sample.pdf"
    )

    print_chunk_summary(chunks)
    print()

    # ── Test 2: Chunk YOUR project report ────────────
    print("--- Test 2: Chunk your project report ---")
    print()

    report_pdf = "uploads/project_report.pdf"

    if not os.path.exists(report_pdf):
        print("project_report.pdf not found in uploads/")
        print("Copy it with:")
        print("cp ~/Desktop/project_report.pdf uploads/")
    else:
        text = load_document(report_pdf)

        chunks = chunk_text(
            text=text,
            source="project_report.pdf"
        )

        print_chunk_summary(chunks)
        print()

        # ── Show one chunk in full detail ─────────────
        # This is important — look at a real chunk
        # so you understand exactly what gets stored
        # in the vector database later
        print("=" * 60)
        print("FULL DETAIL — Chunk 0 (first chunk)")
        print("=" * 60)
        print()
        print("page_content:")
        print(chunks[0].page_content)
        print()
        print("metadata:")
        for key, value in chunks[0].metadata.items():
            print(f"  {key}: {value}")

        print()
        print("=" * 60)
        print("FULL DETAIL — Chunk 1 (second chunk)")
        print("=" * 60)
        print()
        print("page_content:")
        print(chunks[1].page_content)
        print()
        print("This chunk overlaps with chunk 0 above.")
        print("Find the repeated text between them.")
        print("That overlap is what prevents meaning")
        print("being lost at chunk boundaries.")

    print()
    print("=" * 60)
    print("Chunker test complete!")
    print("=" * 60)