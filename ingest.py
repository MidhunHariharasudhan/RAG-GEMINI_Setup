import os
from pypdf import PdfReader

# --- Load PDF / TXT files ---
def load_documents(data_folder="data"):
    docs = []
    for fname in os.listdir(data_folder):
        fpath = os.path.join(data_folder, fname)
        
        if fname.lower().endswith(".pdf"):
            reader = PdfReader(fpath)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            docs.append({"filename": fname, "text": text})
        
        elif fname.lower().endswith(".txt"):
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
            docs.append({"filename": fname, "text": text})
    
    return docs

# --- Chunk text into overlapping segments ---
def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# --- Process documents into chunks ---
def process_documents(data_folder="data"):
    raw_docs = load_documents(data_folder)
    processed = []
    for d in raw_docs:
        chunks = chunk_text(d["text"])
        for i, chunk in enumerate(chunks):
            processed.append({
                "id": f"{d['filename']}_chunk{i}",
                "text": chunk
            })
    return processed

if __name__ == "__main__":
    chunks = process_documents()
    print(f"✅ Total chunks: {len(chunks)}")
    print("Example chunk:", chunks[0])
