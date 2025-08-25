import faiss
import numpy as np

# Load FAISS index + metadata
index = faiss.read_index("faiss_index.bin")
metadata = np.load("metadata.npy", allow_pickle=True)

# Query (turn into embedding in Step 4, for now dummy test)
print("Total entries in index:", index.ntotal)
print("Example metadata:", metadata[0])
