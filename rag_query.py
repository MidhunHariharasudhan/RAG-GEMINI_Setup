import os
import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai

# --- Load API key ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
assert API_KEY, "❌ Missing GOOGLE_API_KEY in .env"

# --- Init Gemini client ---
client = genai.Client(api_key=API_KEY)

# --- Load FAISS index + metadata ---
index = faiss.read_index("faiss_index.bin")
metadata = np.load("metadata.npy", allow_pickle=True)

# --- Embed query ---
def embed_query(query):
    resp = client.models.embed_content(
        model="models/text-embedding-004",
        contents=query
    )
    return np.array(resp.embeddings[0].values, dtype="float32")

# --- Retrieve top-k chunks ---
def retrieve(query, k=3):
    vec = embed_query(query)
    faiss.normalize_L2(vec.reshape(1, -1))
    D, I = index.search(vec.reshape(1, -1), k)
    results = [metadata[i] for i in I[0]]
    return results

# --- Generate answer using Gemini 2.5 Pro ---
def generate_answer(query, retrieved_chunks):
    context = "\n\n".join([r["text"] for r in retrieved_chunks])
    prompt = f"""
You are a helpful AI assistant. 
Answer the question using the following context. 
If context is not enough, say you don’t know.

Context:
{context}

Question:
{query}
"""
    resp = client.models.generate_content(
        model="models/gemini-2.5-pro",
        contents=prompt
    )
    return resp.text

# --- Demo ---
if __name__ == "__main__":
    query = input("🔍 Ask a question: ")
    chunks = retrieve(query, k=3)
    print("\n📄 Retrieved chunks:")
    for c in chunks:
        print("-", c["id"])

    answer = generate_answer(query, chunks)
    print("\n🤖 Gemini Answer:\n", answer)
