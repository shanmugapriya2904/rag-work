from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
  from .ml_engine import MiniRAGEngine
except ImportError:
  # Fallback when running as a direct script from backend/ directory.
  from ml_engine import MiniRAGEngine


class ChatRequest(BaseModel):
  query: str
  api_name: str = "OpenAI"
  language: str = "Python"
  response_format: str = "Code + Explanation"


class SettingsRequest(BaseModel):
  language: str
  response_format: str


app = FastAPI(title="AI Docs Bot Backend")
app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_credentials=True,
  allow_methods=["*"],
  allow_headers=["*"],
)

engine = MiniRAGEngine()
settings_store = {"language": "Python", "response_format": "Code + Explanation"}
DATA_DIR = Path(__file__).parent / "uploaded_docs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR = Path(__file__).resolve().parent.parent

static_dir = FRONTEND_DIR / "static"
if static_dir.exists():
  app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


def read_upload_file(file: UploadFile) -> Tuple[str, str]:
  raw = file.file.read()
  suffix = Path(file.filename or "").suffix.lower()
  if suffix in {".txt", ".md", ".html", ".json"}:
    return raw.decode("utf-8", errors="ignore"), "text-decoded"
  if suffix == ".pdf":
    try:
      import pypdf  # type: ignore

      pdf_path = DATA_DIR / (file.filename or "uploaded.pdf")
      pdf_path.write_bytes(raw)
      reader = pypdf.PdfReader(str(pdf_path))
      extracted = "\n".join([page.extract_text() or "" for page in reader.pages]).strip()
      if extracted:
        return extracted, "pdf-extracted"
      # Scanned PDFs may have no extractable text.
      return "", "pdf-no-text"
    except Exception:
      # Keep processing instead of hard failing the whole upload.
      fallback = raw.decode("latin-1", errors="ignore").strip()
      if fallback:
        return fallback, "pdf-fallback-latin1"
      return "", "pdf-unreadable"
  fallback = raw.decode("utf-8", errors="ignore").strip()
  if fallback:
    return fallback, "generic-decoded"
  return "", "unsupported-or-empty"


@app.get("/api/health")
def health():
  return {"ok": True}


@app.get("/", include_in_schema=False)
def root():
  return RedirectResponse(url="/home.html")


@app.get("/index.html", include_in_schema=False)
def index_page():
  path = FRONTEND_DIR / "index.html"
  if path.exists():
    return FileResponse(path)
  return RedirectResponse(url="/home.html")


@app.get("/home.html", include_in_schema=False)
def home_page():
  return FileResponse(FRONTEND_DIR / "home.html")


@app.get("/chat.html", include_in_schema=False)
def chat_page():
  return FileResponse(FRONTEND_DIR / "chat.html")


@app.get("/upload.html", include_in_schema=False)
def upload_page():
  return FileResponse(FRONTEND_DIR / "upload.html")


@app.get("/apis.html", include_in_schema=False)
def apis_page():
  return FileResponse(FRONTEND_DIR / "apis.html")


@app.get("/settings.html", include_in_schema=False)
def settings_page():
  return FileResponse(FRONTEND_DIR / "settings.html")


@app.post("/api/upload")
def upload_docs(
  files: List[UploadFile] = File(...),
  api_name: str = Form("OpenAI"),
):
  indexed = 0
  total_chunks = 0
  indexed_file_names: List[str] = []
  skipped_files: List[Dict[str, str]] = []
  for file in files:
    content, mode = read_upload_file(file)
    if not content.strip():
      skipped_files.append(
        {
          "file": file.filename or "unknown",
          "reason": mode,
        }
      )
      continue
    chunks = engine.add_document(content=content, source=file.filename or "unknown", api_name=api_name)
    indexed += 1
    total_chunks += chunks
    indexed_file_names.append(file.filename or "unknown")
  return {
    "indexed_files": indexed,
    "indexed_file_names": indexed_file_names,
    "indexed_chunks": total_chunks,
    "skipped_files": skipped_files,
    "api_name": api_name,
  }


@app.post("/api/chat")
def chat(req: ChatRequest):
  answer = engine.answer(
    query=req.query,
    api_name=req.api_name,
    language=req.language,
    response_format=req.response_format,
  )
  return {"answer": answer}


@app.post("/api/settings")
def save_settings(req: SettingsRequest):
  settings_store["language"] = req.language
  settings_store["response_format"] = req.response_format
  return {"saved": True, "settings": settings_store}


@app.get("/api/stats")
def stats():
  return {"settings": settings_store, "ml": engine.stats()}
