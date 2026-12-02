from dotenv import load_dotenv

load_dotenv()  # must run before importing rag (rag reads env vars)

from fastapi import FastAPI, UploadFile, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware      # noqa: E402
from pydantic import BaseModel                          # noqa: E402
import rag                                              # noqa: E402

app = FastAPI(title="PDF Q&A (RAG)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Question(BaseModel):
    question: str


@app.post("/upload")
def upload(file: UploadFile):
    n = rag.ingest(file.file, file.filename)
    if n == 0:
        raise HTTPException(400, "No text found in this PDF (scanned PDFs are not supported).")
    return {"chunks": n}


@app.post("/ask")
def ask(q: Question):
    try:
        return rag.ask(q.question)
    except Exception as e:
        raise HTTPException(500, f"Failed to answer: {e}")
