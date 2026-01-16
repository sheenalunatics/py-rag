from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
import os 

os.makedirs("embeddings", exist_ok=True)

documents = [
    "The cat sits on the mat.",
    "Dogs are great pets.",
    "Birds can fly high in the sky.",
    "Fish swim in the sea.",
    "Lions are known as the kings of the jungle.",
    "The cat is Lora."
]


embedder = SentenceTransformer('all-MiniLM-L6-v2')
doc_embeddings = embedder.encode(documents)
dimension = doc_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

faiss.write_index(index, "embeddings/faiss_index.bin")

with open("embeddings/documents.json", "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=2)