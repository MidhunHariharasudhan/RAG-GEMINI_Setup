import os
from dotenv import load_dotenv
import numpy as np
import faiss
from google import genai

# --- Load API key ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
assert API_KEY, "❌ Missing GOOGLE_API_KEY in .env"

# --- Init Gemini client ---
client = genai.Client(api_key=API_KEY)

# --- Make one embedding ---
text = "RAG sanity check: embeddings + FAISS."
resp = client.models.embed_content(
    model="models/text-embedding-004",
    contents=text
)

emb = resp.embeddings[0].values  # ✅ fixed
vec = np.array(emb, dtype="float32")
print("Embedding dim:", vec.shape)

# --- FAISS quick index & search ---
faiss.normalize_L2(vec.reshape(1, -1))
index = faiss.IndexFlatIP(vec.shape[0])   # inner product
index.add(vec.reshape(1, -1))

# query = same text, should return itself
q = vec.reshape(1, -1)
D, I = index.search(q, k=1)
print("Top-1 id:", I[0][0], "Score:", float(D[0][0]))
print("✅ Sanity OK")
