# src/rag_pipeline.py
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from embeddings import search_similar_chunks


def get_llm_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")
    return Groq(api_key=api_key)


def query_documents(user_question, k=4):
    print(f"Question: {user_question}")
    print()

    print("Step 1: Retrieving relevant chunks...")
    results = search_similar_chunks(user_question, k=k)

    if not results:
        return {"answer": "No relevant information found.", "sources": [], "chunks": []}

    good_results = [(doc, score) for doc, score in results if score < 1.2]

    if not good_results:
        return {"answer": "I could not find relevant information about that in the uploaded documents.", "sources": [], "chunks": []}

    print(f"Found {len(good_results)} relevant chunks")
    for doc, score in good_results:
        print(f"  Chunk {doc.metadata['chunk_index']} | Score: {score:.3f}")
    print()

    print("Step 2: Building augmented prompt...")
    context_chunks = [doc.page_content for doc, _ in good_results]
    sources = list(set([doc.metadata.get("source", "unknown") for doc, _ in good_results]))
    context_text = "\n\n---\n\n".join(context_chunks)

    prompt = f"""You are a helpful assistant that answers questions about documents uploaded by the user.

IMPORTANT RULES:
- Answer ONLY using the context provided below
- If the answer is not in the context say: I do not have that information in the uploaded documents.
- Always mention which document your answer comes from
- Be clear and concise
- Do not make up information

CONTEXT FROM DOCUMENTS:
{context_text}

USER QUESTION:
{user_question}

YOUR ANSWER:"""

    print(f"Prompt length: {len(prompt)} characters")
    print()

    print("Step 3: Generating answer with Groq...")
    client = get_llm_client()

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a helpful document assistant. Answer only from the provided context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    answer = response.choices[0].message.content
    print("Answer generated!")
    print()

    return {"answer": answer, "sources": sources, "chunks": good_results}


if __name__ == "__main__":
    print("=" * 60)
    print("Testing RAG Pipeline")
    print("=" * 60)
    print()

    if not os.path.exists("./chroma_db"):
        print("ChromaDB not found!")
        print("Run first: python src/embeddings.py")
        exit()

    questions = [
        "Who is the author of this project?",
        "What challenges were faced during development?",
        "What is RAG and how does it work?",
        "What technology stack is used in this project?",
        "What is the status of Phase 8?"
    ]

    for question in questions:
        print("=" * 60)
        result = query_documents(question)
        print("ANSWER:")
        print(result["answer"])
        print()
        print(f"Sources: {result['sources']}")
        print()
