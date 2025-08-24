from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# --- krok 1: model embeddingowy ---
embedder = SentenceTransformer("intfloat/multilingual-e5-small")

# --- krok 2: nasza mini-baza artykułów ---
docs = [
    "Art. 278 KK: Kto zabiera cudzą rzecz ruchomą w celu jej przywłaszczenia, podlega karze pozbawienia wolności od 3 miesięcy do lat 5.",
    "Art. 279 KK: Kto dopuszcza się kradzieży z włamaniem, podlega karze pozbawienia wolności od roku do lat 10.",
    "Art. 280 KK: Kto kradnie używając przemocy wobec osoby, podlega karze pozbawienia wolności od 2 do 12 lat."
]

# --- krok 3: policz embeddingi ---
embeddings = embedder.encode(docs, convert_to_numpy=True)

# --- krok 4: zbuduj index FAISS ---
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

# --- krok 5: zapytanie ---
query = "Na czym polega kradzież z włamaniem?"
q_emb = embedder.encode([query], convert_to_numpy=True)
D, I = index.search(q_emb, k=2)  # top 2 wyniki

print("Pytanie:", query)
for rank, idx in enumerate(I[0]):
    print(f"Rank {rank+1}: {docs[idx]}")
