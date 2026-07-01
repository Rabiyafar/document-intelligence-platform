# src/document_loader.py
# This file is responsible for ONE thing only:
# Take a file path → return the text inside it

import os
from pypdf import PdfReader
from docx import Document


def load_document(file_path: str) -> str:
    """
    Master function — decides which loader to use
    based on the file extension.

    Args:
        file_path: full path to the file
                   example: "uploads/handbook.pdf"

    Returns:
        A single string containing all the text
        from the document
    """

    # ── Step 1: Check the file actually exists ────────
    # os.path.exists() returns True or False
    # If False we stop immediately with a clear error
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}\n"
            f"Make sure the file is in the uploads/ folder"
        )

    # ── Step 2: Validate it is actually a real PDF ────
    # Every real PDF starts with the bytes %PDF
    # We check the actual file content not just
    # the extension — this catches fake PDFs
    if file_path.lower().endswith('.pdf'):
        with open(file_path, 'rb') as f:
            header = f.read(4)
        if header != b'%PDF':
            raise ValueError(
                f"File '{file_path}' is not a real PDF.\n"
                f"It starts with: {header}\n"
                f"A real PDF must start with: %PDF\n"
                f"Please export/save the file properly as PDF."
            )

    # ── Step 3: Normalize the path ────────────────────
    # Converts relative path to absolute full path
    # Handles spaces and special characters safely
    file_path = os.path.abspath(file_path)

    # ── Step 4: Get the file extension ────────────────
    # os.path.splitext("handbook.pdf") → ("handbook", ".pdf")
    # .lower() so .PDF and .pdf both work
    _, extension = os.path.splitext(file_path)
    extension = extension.lower()

    print(f"Loading file : {file_path}")
    print(f"File type    : {extension}")

    # ── Step 5: Call the right loader ─────────────────
    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_word(file_path)

    elif extension == ".txt":
        return load_text(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {extension}\n"
            f"Supported types: .pdf, .docx, .txt"
        )


def load_pdf(file_path: str) -> str:
    """
    Read a PDF file and extract all text using pypdf.
    pypdf is pure Python — no system dependencies,
    works reliably on every Mac.
    """

    # PdfReader opens and parses the entire PDF
    reader = PdfReader(file_path)

    total_pages = len(reader.pages)
    print(f"PDF pages    : {total_pages}")

    all_text = []

    # Loop through every page
    for i, page in enumerate(reader.pages):

        # extract_text() pulls the text from this page
        page_text = page.extract_text()

        # Only keep pages that have actual text
        # Some pages are pure images — skip those
        if page_text and page_text.strip():
            all_text.append(page_text)

        print(f"  Read page {i + 1}/{total_pages}", end="\r")

    print()

    # Join all pages with double newline between them
    full_text = "\n\n".join(all_text)

    print(f"Characters extracted: {len(full_text)}")
    return full_text


def load_word(file_path: str) -> str:
    """
    Read a Word (.docx) file and extract all text.
    Word documents are made of paragraphs —
    we collect every paragraph's text.
    """

    # Document() opens and parses the Word file
    doc = Document(file_path)

    # doc.paragraphs gives list of paragraph objects
    # para.text is the text string of each paragraph
    # We skip empty paragraphs with .strip() check
    all_paragraphs = [
        para.text
        for para in doc.paragraphs
        if para.text.strip()
    ]

    print(f"Paragraphs found     : {len(all_paragraphs)}")

    full_text = "\n".join(all_paragraphs)

    print(f"Characters extracted : {len(full_text)}")
    return full_text


def load_text(file_path: str) -> str:
    """
    Read a plain text (.txt) file.
    """

    # open() in read mode with utf-8 encoding
    # utf-8 handles all special characters safely
    with open(file_path, 'r', encoding='utf-8') as f:
        full_text = f.read()

    print(f"Characters extracted : {len(full_text)}")
    return full_text


if __name__ == "__main__":
    print("=" * 50)
    print("Testing Document Loader")
    print("=" * 50)
    print()

    # ── Test 1: Plain text file ───────────────────────
    print("--- Test 1: TXT file ---")

    txt_file = "uploads/test.txt"
    with open(txt_file, 'w') as f:
        f.write("This is a test document.\n")
        f.write("It has multiple lines.\n")
        f.write("The document loader should read all of them.\n")

    text = load_document(txt_file)
    print(f"Result: {text[:80]}")
    print()

    # ── Test 2: Downloaded sample PDF ─────────────────
    print("--- Test 2: Sample PDF (downloaded) ---")

    sample_pdf = "uploads/sample.pdf"

    if not os.path.exists(sample_pdf):
        print("Downloading sample PDF...")
        import urllib.request
        urllib.request.urlretrieve(
            "https://www.orimi.com/pdf-test.pdf",
            sample_pdf
        )
        print("Downloaded successfully")

    text = load_document(sample_pdf)
    print(f"Result preview: {text[:150]}")
    print()

    # ── Test 3: Your own PDF ──────────────────────────
    print("--- Test 3: Your project report PDF ---")

    my_pdf = "uploads/project_report.pdf"

    if not os.path.exists(my_pdf):
        print("project_report.pdf not found in uploads/")
        print()
        print("To create it:")
        print("1. Open Pages on your Mac")
        print("2. Paste the report content provided")
        print("3. Click File -> Export To -> PDF")
        print("4. Name it: project_report")
        print("5. Save to Desktop")
        print("6. Run this command:")
        print("   cp ~/Desktop/project_report.pdf uploads/project_report.pdf")
        print("7. Run this file again")
    else:
        text = load_document(my_pdf)
        print(f"Result preview: {text[:200]}")
        print()
        print("Your personal PDF is working!")

    print()
    print("=" * 50)
    print("Document Loader tests complete!")
    print("=" * 50)