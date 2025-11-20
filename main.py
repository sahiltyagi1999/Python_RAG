from sentence_transformers import SentenceTransformer # to convert chunks to embedding
import faiss #it works as a vector database and helps in search in similarity serach in Vector DB
import numpy as np
import google.generativeai as genai


#Rag that we will feed to our LLM
docs = [
    "Python is a programming language used for automation, AI, and web development.",
    "FAISS is a vector search library used for similarity search on embeddings.",
    "Chroma is a vector database used to store embeddings for LLM applications."
]


chunks = []
for d in docs:
    for part in d.split("."):
        text = part.strip()
        if len(text) > 0:
            chunks.append(text)


model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(chunks, convert_to_numpy=True)

#NumPy format means the embeddings are returned as NumPy arrays instead of Python lists.
#NumPy arrays are stored in a compact, typed, continuous memory block, which makes mathematical operations extremely fast. FAISS also requires embeddings in NumPy float32 format because it’s a C++ library and can’t work with Python lists.
#So convert_to_numpy=True ensures the embeddings are efficient, fast, and compatible with FAISS.”

# Normalize for cosine similarity
def norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10) 
#(np.linalg.norm- computes the vector length
#axis =1 means compute teh morm for each row
#keepdims=True → keep the result as a column vector shape (N, 1) so broadcasting works cleanly when dividing.

emb_norm = norm(emb.astype("float32"))


dim = emb_norm.shape[1] #here we are getting number if vectors (chunks) and dimensions so that we can index it
index = faiss.IndexFlatIP(dim)  # Inner Product → works like cosine similarity
index.add(emb_norm)


query = "What is Python?"
q_emb = norm(model.encode([query], convert_to_numpy=True).astype("float32"))


#k means how many top similar chunks you want to retrieve
k = 2
#“Give me top 2 most relevant chunks for this query.” 3-5 is common
scores, idxs = index.search(q_emb, k)

#scores - These are the similarity scores (dot-product values) between the query embedding and each retrieved chunk.
retrieved_chunks = [chunks[i] for i in idxs[0]]

print("\nTop Retrieved Chunks:")
for c in retrieved_chunks:
    print(" -", c)



genai.configure(api_key="YOUR_GENAI_KEY")

context = "\n".join(retrieved_chunks)
prompt = f"Use the context below to answer:\n\nContext:\n{context}\n\nQuestion: {query}"

try:
    model = genai.GenerativeModel("gemini-pro")
    response = model.generate_content(prompt)
    ans = response.text
except Exception as e:
    ans = f"(MOCK ANSWER) Based on context: {retrieved_chunks[0]}"

print("\nFinal Answer:\n", ans)
