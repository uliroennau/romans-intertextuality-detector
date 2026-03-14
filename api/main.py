"""
main.py

FastAPI application for the NT Intertextuality Detector.

Endpoints:
  GET  /health  — Returns {"status": "ok"} to confirm the server is running.
  POST /search  — Accepts a Romans verse reference, runs the detection pipeline,
                  and returns a ranked list of OT allusion candidates.

The IntertextualityPipeline is initialized in a background thread at server
startup so that the heavy model/embedding load does not block Render's health
check. /search returns HTTP 503 until the pipeline is ready (usually 1-3 min).

To start the server:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api.schemas import SearchRequest, SearchResponse, AllusionResult
from src.data_loader import load_verses
from src.embedder import Embedder
from src.pipeline import IntertextualityPipeline


app = FastAPI(
    title="NT Intertextuality Detector",
    description=(
        "Detects Old Testament quotations, allusions, and echoes "
        "in the book of Romans using lexical matching, semantic embeddings, "
        "and an SVM classifier."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance — None until background loading completes.
pipeline = None
romans_verses = None

# Resolve paths relative to the project root (one level above the api/ directory)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FRONTEND_DIR = os.path.join(_PROJECT_ROOT, "frontend")
OT_VERSES_PATH = os.path.join(_PROJECT_ROOT, "data", "raw", "ot_esv.json")
OT_EMBEDDINGS_PATH = os.path.join(_PROJECT_ROOT, "data", "processed", "ot_embeddings.npy")
ROMANS_VERSES_PATH = os.path.join(_PROJECT_ROOT, "data", "raw", "romans_esv.json")


def _load_pipeline():
    """
    Load data files, embedding model, and initialize the pipeline.
    Runs in a background daemon thread so server startup is not blocked.
    Writes to the global `pipeline` and `romans_verses` once ready.
    """
    global pipeline, romans_verses

    # Point sentence-transformers at the pre-cached model directory built
    # during the Render build step. Without this, it would attempt a fresh
    # download from HuggingFace on every cold start.
    model_cache_dir = os.path.join(_PROJECT_ROOT, ".model_cache")
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", model_cache_dir)
    print(f"[pipeline] model cache: {model_cache_dir} (exists: {os.path.exists(model_cache_dir)})")

    missing = []
    for path in [OT_VERSES_PATH, OT_EMBEDDINGS_PATH, ROMANS_VERSES_PATH]:
        if not os.path.exists(path):
            missing.append(path)

    if missing:
        print("[pipeline] WARNING — required files missing:")
        for p in missing:
            print(f"  - {p}")
        print("[pipeline] Pipeline not loaded. /search will return 503.")
        return

    try:
        print("[pipeline] Loading verse data...")
        ot_verses = load_verses(OT_VERSES_PATH)
        _romans = load_verses(ROMANS_VERSES_PATH)

        print("[pipeline] Loading embedding model and OT embeddings...")
        embedder = Embedder()
        ot_embeddings = embedder.load_embeddings(OT_EMBEDDINGS_PATH)

        _pipeline = IntertextualityPipeline(
            ot_verses=ot_verses,
            ot_embeddings=ot_embeddings,
            embedder=embedder,
        )

        # Assign globals atomically after full construction
        romans_verses = _romans
        pipeline = _pipeline
        print(f"[pipeline] Ready. Romans corpus: {len(romans_verses)} verses.")

    except Exception as exc:
        print(f"[pipeline] ERROR: {type(exc).__name__}: {exc}")
        print("[pipeline] Pipeline not loaded. /search will return 503.")


@app.on_event("startup")
async def startup_event():
    """
    Kick off pipeline loading in a background thread and return immediately.
    This prevents blocking Render's health check during the slow model load.
    """
    print("Starting pipeline loader in background thread...")
    thread = threading.Thread(target=_load_pipeline, daemon=True, name="pipeline-loader")
    thread.start()


@app.get("/")
async def serve_index():
    """Serve the frontend HTML at the root URL."""
    return FileResponse(os.path.join(_FRONTEND_DIR, "index.html"))


@app.get("/health")
async def health():
    """Health check. Also reports whether the pipeline has finished loading."""
    status = "ready" if pipeline is not None else "loading (retry in ~60s)"
    return {"status": "ok", "pipeline": status}


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Detect Old Testament intertextuality for a given Romans verse reference.

    Returns HTTP 503 while the pipeline is still loading after a cold start.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Pipeline is still loading — please wait about 60 seconds "
                "after a cold start and try again."
            ),
        )

    verse_text = None
    for verse in romans_verses:
        ref = f"{verse['book']} {verse['chapter']}:{verse['verse']}"
        if ref == request.verse_ref:
            verse_text = verse["text"]
            break

    if verse_text is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Verse reference '{request.verse_ref}' not found in the Romans corpus. "
                "Use the format 'Romans chapter:verse', e.g. 'Romans 3:10'."
            ),
        )

    raw_results = pipeline.run(verse_text, top_k=request.top_k)

    allusion_results = [
        AllusionResult(
            ot_ref=item["ot_ref"],
            ot_text=item["ot_text"],
            tier=item["tier"],
            semantic_score=item["semantic_score"],
            lexical_score=item["lexical_score"],
        )
        for item in raw_results
    ]

    return SearchResponse(
        romans_ref=request.verse_ref,
        romans_text=verse_text,
        results=allusion_results,
        count=len(allusion_results),
    )


# Serve frontend static assets (style.css, app.js).
# The explicit GET "/" route above handles index.html directly.
# This mount must come AFTER all API routes.
app.mount("/", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")
