import numpy as np
import json
import faiss
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import os 

load_dotenv()

client = OpenAI()
client.api_key = os.getenv("OPENAI_API_KEY")

embedder = SentenceTransformer('all-MiniLM-L6-v2') 

index = faiss.read_index("embeddings/faiss_index.bin")
with open("embeddings/documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

def rag_query(query, top_k=3):
    query_embedding = embedder.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)
    
    context = "\n".join([documents[idx] for idx in indices[0]])

    prompt = f"""ตอบคำถามโดยใช้ข้อมูลต่อไปนี้:\n\n{context}\n\nคำถาม: {query}\nคำตอบ:

    {context}
    
    คำถาม: {query}
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=500,
        temperature=0.7
    )

    return response.choices[0].message.content    