import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("ERROR: Key not found in .env file")
    exit()

if api_key == "paste-your-key-here":
    print("ERROR: Replace placeholder with real key")
    exit()

print(f"Key found: AIza...{api_key[-4:]}")
print()

print("Testing embeddings...")
try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )
    vector = embedding_model.embed_query("hello world")
    print(f"  OK — vector created")
    print(f"  Length: {len(vector)} dimensions")
except Exception as e:
    print(f"  FAIL: {e}")

print()

print("Testing answer generation...")
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import HumanMessage
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0
    )
    response = llm.invoke([
        HumanMessage(content="Say hello in exactly three words.")
    ])
    print(f"  OK — model replied: {response.content}")
except Exception as e:
    print(f"  FAIL: {e}")

print()
print("All done! Ready for Phase 3.")