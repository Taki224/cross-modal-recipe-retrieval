"""CLIP/LongCLIP + residual adapter inference engine behind ``POST /retrieve``.

Imported lazily by ``ui/src/app.py`` so lightweight environments (such as CI tests)
can boot FastAPI without loading PyTorch or downloading model weights.

Index lookup order:
  1. Pre-computed full corpus index (``recipe_index_fp16.npy`` or ``recipe_index.npy``)
     found in ``RECIPE_INDEX_DIR``, ``data/indexes/``, or ``ui/src/``.
  2. Bundled seed corpus (``ui/src/recipes_seed.json``), embedded once and cached.
"""

from __future__ import annotations

import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recipe_retrieval.models import (
    load_adapter_checkpoint,
    load_clip_backbone,
    tokenize_texts,
)
from recipe_retrieval.paths import find_first_existing
from recipe_retrieval.text import build_full_text, normalize_ingredient_list

MODEL_NAME = "ViT-L-14"
CONTEXT_LENGTH = 248
SEED_RECIPES = SRC_DIR / "recipes_seed.json"
SEED_CACHE = SRC_DIR / "seed_index.npy"


def _resolve_checkpoint_path() -> Path | None:
    env_ckpt = os.environ.get("RECIPE_CHECKPOINT_PATH")
    candidates: list[Path] = []
    if env_ckpt:
        candidates.append(Path(env_ckpt))
    candidates.extend(
        [
            SRC_DIR / "best_model.pt",
            REPO_ROOT / "models/checkpoints/best_model.pt",
            REPO_ROOT / "models/checkpoints/dar_74k/best_model.pt",
            REPO_ROOT / "models/checkpoints/phase2_74k/best_model.pt",
            REPO_ROOT / "models/checkpoints/phase1/best_model.pt",
        ]
    )
    return find_first_existing(candidates)


def _resolve_index_dir() -> Path:
    env_dir = os.environ.get("RECIPE_INDEX_DIR")
    if env_dir:
        return Path(env_dir)
    for candidate in (REPO_ROOT / "data/indexes", SRC_DIR):
        if (candidate / "recipe_index_fp16.npy").exists() or (candidate / "recipe_index.npy").exists():
            return candidate
    return SRC_DIR


@lru_cache(maxsize=1)
def _load_model() -> tuple[str, Any, Any, torch.nn.Module, torch.nn.Module, int]:
    checkpoint_path = _resolve_checkpoint_path()
    if checkpoint_path is None:
        raise FileNotFoundError(
            "No trained adapter checkpoint found. Place best_model.pt in "
            "models/checkpoints/ or set RECIPE_CHECKPOINT_PATH."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, _ = load_clip_backbone(
        model_name=MODEL_NAME,
        pretrained="longclip",
        context_length=CONTEXT_LENGTH,
        device=device,
    )
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    ctx = int(getattr(model, "context_length", CONTEXT_LENGTH))
    image_adapter, text_adapter, _ = load_adapter_checkpoint(checkpoint_path, device=device)
    return device, model, preprocess, image_adapter, text_adapter, ctx


def _load_full_index(index_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    emb_path = find_first_existing(
        [
            index_dir / "recipe_index_fp16.npy",
            index_dir / "recipe_index.npy",
        ]
    )
    if emb_path is None:
        return None

    embeddings = np.load(emb_path)
    ids_path = index_dir / "recipe_index_ids.npy"
    recipe_ids = np.load(ids_path) if ids_path.exists() else np.arange(embeddings.shape[0])

    metadata: dict[str, Any] = {}
    for meta_path in sorted(index_dir.glob("*metadata*.json")):
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        break

    return embeddings, recipe_ids, metadata


@lru_cache(maxsize=1)
def _load_index() -> tuple[np.ndarray, np.ndarray | None, Any]:
    full = _load_full_index(_resolve_index_dir())
    if full is not None:
        return full

    recipes = json.loads(SEED_RECIPES.read_text(encoding="utf-8"))
    if SEED_CACHE.exists() and SEED_CACHE.stat().st_mtime >= SEED_RECIPES.stat().st_mtime:
        return np.load(SEED_CACHE), None, recipes

    device, model, _, _, text_adapter, ctx = _load_model()
    texts = [
        build_full_text(
            r["title"],
            r["ingredients"],
            r.get("instructions", ""),
            max_tokens=ctx,
        )
        for r in recipes
    ]
    with torch.no_grad():
        tokens = tokenize_texts(texts, model_name=MODEL_NAME, context_length=ctx).to(device)
        feats = model.encode_text(tokens).float()
        embeddings = F.normalize(text_adapter(feats), dim=-1).cpu().numpy().astype("float32")

    SEED_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(SEED_CACHE, embeddings)
    return embeddings, None, recipes


def retrieve(image_bytes: bytes, k: int = 3) -> list[dict[str, Any]]:
    """Return the top-k matching recipes for raw image bytes."""
    device, model, preprocess, image_adapter, _, _ = _load_model()
    embeddings, recipe_ids, metadata = _load_index()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    with torch.no_grad():
        feats = model.encode_image(preprocess(image).unsqueeze(0).to(device)).float()
        query = F.normalize(image_adapter(feats), dim=-1).cpu().numpy()

    # Cast only the query vector to match fp16/fp32 index storage without upcasting RAM.
    scores = (embeddings @ query.astype(embeddings.dtype).T).squeeze(-1).astype("float32")
    top_indices = np.argsort(scores)[::-1][:k]

    results: list[dict[str, Any]] = []
    for idx in top_indices:
        if recipe_ids is None:
            record = metadata[int(idx)]
        else:
            recipe_id = int(recipe_ids[int(idx)])
            record = metadata.get(str(recipe_id), {})

        results.append(
            {
                "recipe_name": record.get("title") or record.get("name") or "Unknown Recipe",
                "ingredients": normalize_ingredient_list(record.get("ingredients", [])),
                "instructions": record.get("instructions") or record.get("directions") or "",
                "score": float(scores[int(idx)]),
            }
        )
    return results
