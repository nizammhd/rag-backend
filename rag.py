import os
import uuid
from pypdf import PdfReader
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from google import genai

COLLECTION = "docs"
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

embedder = TextEmbedding("BAAI/bge-small-en-v1.5")  # 384-dim, runs locally, free
db = QdrantClient(path="qdrant_data")                # local Qdrant, no Docker needed
llm = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

if not db.collection_exists(COLLECTION):
    db.create_collection(COLLECTION, vectors_config=VectorParams(size=384, distance=Distance.COSINE))


def chunk(text, size=800, overlap=150):
    pieces = (text[i:i + size] for i in range(0, len(text), size - overlap))
    return [p for p in pieces if p.strip()]


def ingest(file, filename):
    items = [(c, page_no)
             for page_no, page in enumerate(PdfReader(file).pages, 1)
             for c in chunk(page.extract_text() or "")]
    if not items:
        return 0
    vectors = embedder.embed([c for c, _ in items])
    db.upsert(COLLECTION, [
        PointStruct(id=str(uuid.uuid4()), vector=v.tolist(),
                    payload={"text": c, "page": p, "source": filename})
        for v, (c, p) in zip(vectors, items)
    ])
    return len(items)


def retrieve(question, k=4):
    vec = next(iter(embedder.embed([question]))).tolist()
    return [h.payload for h in db.query_points(COLLECTION, query=vec, limit=k).points]


def ask(question):
    hits = retrieve(question)
    context = "\n\n".join(f"[{i}] (page {h['page']}) {h['text']}" for i, h in enumerate(hits, 1))
    prompt = (
        "Answer using only the context below. Cite sources like [1]. "
        "If the answer is not in the context, say \"I don't know.\"\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    answer = llm.models.generate_content(model=MODEL, contents=prompt).text
    return {"answer": answer, "sources": hits}
