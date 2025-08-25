import os
import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai
from ingest import process_documents

# --- Load API key ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
assert API_KEY, "❌ Missing GOOGLE_API_KEY in .env"

# --- Init Gemini client ---
client = genai.Client(api_key=API_KEY)

# --- Embed a single chunk ---
def embed_text(text):
    resp = client.models.embed_content(
        model="models/text-embedding-004",
        contents=text
    )
    return np.array(resp.embeddings[0].values, dtype="float32")

# --- Build FAISS index ---
def build_faiss_index(chunks, index_file="faiss_index.bin", metadata_file="metadata.npy"):
    dim = 768  # embedding dimension for Gemini embeddings
    index = faiss.IndexFlatIP(dim)  # inner product (cosine if normalized)

    vectors = []
    metadata = []

    for ch in chunks:
        vec = embed_text(ch["text"])
        faiss.normalize_L2(vec.reshape(1, -1))
        index.add(vec.reshape(1, -1))
        vectors.append(vec)
        metadata.append(ch)

    # Save FAISS index
    faiss.write_index(index, index_file)
    np.save(metadata_file, metadata, allow_pickle=True)

    print(f"✅ Stored {len(chunks)} chunks in FAISS index")

if __name__ == "__main__":
    chunks = process_documents("data")
    build_faiss_index(chunks)
