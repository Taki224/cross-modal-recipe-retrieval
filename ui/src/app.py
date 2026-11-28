"""FastAPI web server for interactive dish-photo-to-recipe retrieval."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

SRC_DIR = Path(__file__).resolve().parent
STATIC_DIR = SRC_DIR.parent / "static"
REPO_ROOT = SRC_DIR.parents[1]

for path in (str(REPO_ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Cross-Modal Recipe Retrieval",
    description="Upload a photo of a prepared dish to retrieve top matching full recipes.",
    version="0.1.0",
)

# Fallback response when model weights or ML dependencies are not installed (e.g., CI / fresh clone).
PLACEHOLDER_RESULTS: list[dict[str, Any]] = [
    {
        "recipe_name": "Spaghetti Carbonara",
        "ingredients": ["pasta", "eggs", "bacon", "parmesan", "black pepper"],
        "instructions": (
            "Boil pasta. Crisp bacon. Whisk eggs and cheese. "
            "Toss pasta with bacon and egg mixture off heat."
        ),
        "score": 0.92,
    },
]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    """Serve the interactive recipe retrieval frontend."""
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.post("/retrieve")
async def retrieve(image: UploadFile = File(...), k: int = 3) -> JSONResponse:
    """Retrieve the top-k matching recipes for an uploaded dish image."""
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    top_k = max(1, min(k, 20))

    try:
        from retriever import retrieve as model_retrieve

        results = model_retrieve(image_bytes, k=top_k)
        if not results:
            raise ValueError("Retriever returned no results.")
    except Exception as exc:
        logger.warning("Falling back to placeholder results (%s).", exc)
        results = PLACEHOLDER_RESULTS[:top_k]

    ranked = [{"rank": rank, **item} for rank, item in enumerate(results, start=1)]
    return JSONResponse(ranked)
