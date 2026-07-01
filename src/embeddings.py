# src/embeddings.py
import os
from dotenv import load_dotenv
from google import genai
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

load_dotenv()


class GeminiEmbeddings(Embeddings):
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.model = "models/gemini-embedding-001"
        self.dimensions = 3072

    def embed_documents(self, texts):
        result = self.client.models.embed_content(
            model=self.model,
            contents=texts
        )
        return [embedding.values for embedding in result.embeddings]

    def embed_query(self, text):
        result = self.client.models.embed_content(
            model=self.model,
            contents=[text]
        )
        return result.embeddings[0].values


def get_embedding_model():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in .env file")
    return GeminiEmbeddings(api_key=api_key)


def store_embeddings(chunks):
    model = get_embedding_model()
    print(f"Embedding {len(chunks)} chunks...")
    print(f"Model: gemini-embedding-001")
    print(f"Dimensions per vector: {model.dimensions}")

    if os.path.exists("./chroma_db"):
        import shutil
        shutil.rmtree("./chroma_db")
        print("Cleared old ChromaDB")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=model,
        persist_directory="./chroma_db"
    )
    count = vector_store._collection.count()
    print(f"Stored {count} vectors in ChromaDB")
    print(f"Database saved to: ./chroma_db/")
    return vector_store


def load_vector_store():
    model = get_embedding_model()
    return Chroma(
        persist_directory="./chroma_db",
        embedding_function=model
    )


def search_similar_chunks(query, k=4):
    vector_store = load_vector_store()
    results = vector_store.similarity_search_with_score(
        query=query,
        k=k
    )
    return results


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from document_loader import load_document
    from chunker import chunk_text

    print("=" * 60)
    print("Testing Embeddings Engine")
    print("=" * 60)
    print()

    print("Step 1: Loading document...")
    text = load_document("uploads/project_report.pdf")
    print(f"Loaded: {len(text)} characters")
    print()

    print("Step 2: Chunking...")
    chunks = chunk_text(text=text, source="project_report.pdf")
    print(f"Created: {len(chunks)} chunks")
    print()

    print("Step 3: Embedding and storing...")
    vector_store = store_embeddings(chunks)
    print()

    print("Step 4: Testing semantic search...")
    print()

    test_questions = [
        "What challenges were faced during development?",
        "What is the technology stack used?",
        "What is RAG and how does it work?",
        "Who is the author of this project?"
    ]

    for question in test_questions:
        print(f"Question: {question}")
        results = search_similar_chunks(question, k=2)
        for i, (doc, score) in enumerate(results):
            print(f"  Result {i+1} | Score: {score:.3f} | Chunk: {doc.metadata['chunk_index']}")
            print(f"  Preview: {doc.page_content[:100]}...")
        print()

    print("=" * 60)
    print("Embeddings engine working correctly!")
    print("=" * 60)
