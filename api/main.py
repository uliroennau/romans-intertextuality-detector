"""
main.py

FastAPI application for the NT Intertextuality Detector.

Endpoints:
  GET  /health  — Returns {"status": "ok"} to confirm the server is running.
  POST /search  — Accepts a Romans verse reference, runs the detection pipeline,
                  and returns a ranked list of OT allusion candidates.

The IntertextualityPipeline is initialized once at server startup from the
pre-built OT verse data and embeddings. If those files are not present, the
/search endpoint will return HTTP 503 until the data is populated.

To start the server:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys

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

# Allow all origins for local frontend development.
# TODO: Restrict allow_origins to your deployment domain before going to production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance — initialized at startup, None if data is missing.
pipeline = None
romans_verses = None

# Resolve paths relative to the project root (one level above the api/ directory)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OT_VERSES_PATH = os.path.join(_PROJECT_ROOT, "data", "raw", "ot_esv.json")
OT_EMBEDDINGS_PATH = os.path.join(_PROJECT_ROOT, "data", "processed", "ot_embeddings.npy")
ROMANS_VERSES_PATH = os.path.join(_PROJECT_ROOT, "data", "raw", "romans_esv.json")


@app.on_event("startup")
async def startup_event():
    """
    Load verse data and initialize the IntertextualityPipeline when the server starts.

    If required files are missing, the pipeline is not loaded and a warning is printed.
    The /health endpoint will still respond, but /search will return HTTP 503.
    """
    global pipeline
    global romans_verses

    # Point sentence-transformers at the pre-cached model directory.
    # The build step downloads the model there; without this the runtime would
    # attempt a fresh download from HuggingFace and likely fail or time out.
    model_cache_dir = os.path.join(_PROJECT_ROOT, ".model_cache")
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", model_cache_dir)
    print(f"Model cache directory: {model_cache_dir} (exists: {os.path.exists(model_cache_dir)})")

    missing = []
    if not os.path.exists(OT_VERSES_PATH):
        missing.append(OT_VERSES_PATH)
    if not os.path.exists(OT_EMBEDDINGS_PATH):
        missing.append(OT_EMBEDDINGS_PATH)
    if not os.path.exists(ROMANS_VERSES_PATH):
        missing.append(ROMANS_VERSES_PATH)

    if missing:
        print("WARNING: The following required files are missing:")
        for path in missing:
            print(f"  - {path}")
        print("Pipeline not loaded. Run scripts/fetch_data.py and scripts/build_embeddings.py first.")
        return

    try:
        print("Loading verse data...")
        ot_verses = load_verses(OT_VERSES_PATH)
        romans_verses = load_verses(ROMANS_VERSES_PATH)

        print("Loading embeddings and initializing pipeline...")
        embedder = Embedder()
        ot_embeddings = embedder.load_embeddings(OT_EMBEDDINGS_PATH)

        pipeline = IntertextualityPipeline(
            ot_verses=ot_verses,
            ot_embeddings=ot_embeddings,
            embedder=embedder,
        )

        print(f"Startup complete. Romans corpus: {len(romans_verses)} verses.")
    except Exception as exc:
        print(f"ERROR during pipeline initialization: {type(exc).__name__}: {exc}")
        print("Pipeline not loaded. /search will return HTTP 503.")


@app.get("/")
async def serve_index():
    """Serve the frontend HTML at the root URL."""
    return FileResponse(os.path.join(_FRONTEND_DIR, "index.html"))


@app.get("/health")
async def health():
    """
    Health check endpoint.

    Returns:
        dict: {"status": "ok"} if the server is running.
              Also reports whether the pipeline is loaded.
    """
    pipeline_status = "loaded" if pipeline is not None else "not loaded (missing data)"
    return {"status": "ok", "pipeline": pipeline_status}


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Detect Old Testament intertextuality for a given Romans verse reference.

    Looks up the verse text from the loaded Romans corpus, runs it through
    the three-stage detection pipeline, and returns ranked OT candidates.

    Parameters:
        request (SearchRequest): JSON body with verse_ref and optional top_k.

    Returns:
        SearchResponse: Romans reference, ranked list of AllusionResult objects,
                        and the count of results returned.

    Raises:
        HTTPException 503: If the pipeline has not been initialized (data files missing).
        HTTPException 404: If the given verse_ref is not found in the Romans corpus.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Pipeline not initialized. "
                "Populate data files and restart the server. "
                "See data/README.md and scripts/fetch_data.py for instructions."
            ),
        )

    # Look up the verse text from the loaded Romans corpus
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
                "Check that the reference uses the format 'Romans chapter:verse', "
                "e.g. 'Romans 3:10'."
            ),
        )

    raw_results = pipeline.run(verse_text, top_k=request.top_k)

    allusion_results = []
    for item in raw_results:
        result = AllusionResult(
            ot_ref=item["ot_ref"],
            ot_text=item["ot_text"],
            tier=item["tier"],
            semantic_score=item["semantic_score"],
            lexical_score=item["lexical_score"],
        )
        allusion_results.append(result)

    response = SearchResponse(
        romans_ref=request.verse_ref,
        romans_text=verse_text,
        results=allusion_results,
        count=len(allusion_results),
    )

    return response


# Serve the frontend at the root URL.
# This must come AFTER all API route definitions so that /health and /search
# are matched first by FastAPI before the static file catch-all.
_FRONTEND_DIR = os.path.join(_PROJECT_ROOT, "frontend")
app.mount("/", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")
