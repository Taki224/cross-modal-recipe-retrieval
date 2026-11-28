"""Quantitative evaluation benchmark across zero-shot baselines and trained adapters.

Computes Recall@1, Recall@5, Recall@10, and a Custom Weighted Ranking Score
(3 pts for rank 1, 2 pts for rank 2, 1 pt for rank 3; max = 3 * N) on a
leakage-free held-out test set.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_retrieval.models import (
    load_adapter_checkpoint,
    load_clip_backbone,
    tokenize_texts,
)
from recipe_retrieval.paths import find_first_existing, get_project_root, resolve_image_path
from recipe_retrieval.text import build_full_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelEvalConfig:
    key: str
    name: str
    model_name: str
    pretrained: str
    context_length: int
    checkpoint_rel: str | None = None
    use_cropped: bool = False


DEFAULT_EVAL_CONFIGS: tuple[ModelEvalConfig, ...] = (
    ModelEvalConfig("zs_clip", "Zero-Shot CLIP", "ViT-L-14", "openai", 77),
    ModelEvalConfig("zs_longclip", "Zero-Shot LongCLIP", "ViT-L-14", "longclip", 248),
    ModelEvalConfig(
        "phase1",
        "Phase 1 Baseline (5k)",
        "ViT-L-14",
        "openai",
        77,
        checkpoint_rel="models/checkpoints/phase1/best_model.pt",
    ),
    ModelEvalConfig(
        "phase2_8k",
        "Phase 2 Precision (8k)",
        "ViT-L-14",
        "longclip",
        248,
        checkpoint_rel="models/checkpoints/phase2_8k/best_model.pt",
    ),
    ModelEvalConfig(
        "phase2_74k",
        "Phase 2 Scale (74k)",
        "ViT-L-14",
        "longclip",
        248,
        checkpoint_rel="models/checkpoints/phase2_74k/best_model.pt",
    ),
    ModelEvalConfig(
        "phase3_dar",
        "Phase 3 DAR (74k)",
        "ViT-L-14",
        "longclip",
        248,
        checkpoint_rel="models/checkpoints/dar_74k/best_model.pt",
    ),
)


def compute_retrieval_metrics(
    sim_matrix: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, Any]:
    """Compute Recall@K and Custom Weighted Score from an ``N x N`` similarity matrix.

    Row ``i`` contains similarities between query image ``i`` and all ``N`` candidate
    recipes, where index ``i`` is the ground-truth match.
    """
    if sim_matrix.ndim != 2 or sim_matrix.shape[0] != sim_matrix.shape[1]:
        raise ValueError(f"Expected square similarity matrix, got shape {sim_matrix.shape}.")

    total = sim_matrix.shape[0]
    if total == 0:
        raise ValueError("Cannot compute metrics on an empty similarity matrix.")

    recalls = {k: 0 for k in ks}
    custom_points = 0

    for idx in range(total):
        scores = sim_matrix[idx]
        rank = int((scores >= scores[idx]).sum())
        for k in ks:
            if rank <= k:
                recalls[k] += 1
        if rank == 1:
            custom_points += 3
        elif rank == 2:
            custom_points += 2
        elif rank == 3:
            custom_points += 1

    metrics: dict[str, Any] = {f"Recall@{k}": count / total for k, count in recalls.items()}
    metrics["Custom Score"] = custom_points
    metrics["Max Possible Score"] = total * 3
    return metrics


def evaluate_model(
    cfg: ModelEvalConfig,
    test_data_path: Path,
    metadata: dict[str, dict[str, Any]],
    project_root: Path,
    device: str,
) -> dict[str, Any] | None:
    """Embed test pairs for one model configuration and compute retrieval metrics."""
    checkpoint_path = (project_root / cfg.checkpoint_rel) if cfg.checkpoint_rel else None
    if checkpoint_path is not None and not checkpoint_path.exists():
        logger.warning("Skipping %s: checkpoint not found at %s", cfg.name, checkpoint_path)
        return None

    logger.info("Evaluating %s (%s, ctx=%d)...", cfg.name, cfg.pretrained, cfg.context_length)
    model, preprocess, _ = load_clip_backbone(
        model_name=cfg.model_name,
        pretrained=cfg.pretrained,
        context_length=cfg.context_length,
        device=device,
    )
    model.eval()

    image_adapter = text_adapter = None
    if checkpoint_path is not None:
        image_adapter, text_adapter, _ = load_adapter_checkpoint(checkpoint_path, device=device)

    data_path = (
        test_data_path.with_name("test_dataset_cropped.json")
        if cfg.use_cropped
        else test_data_path
    )
    with open(data_path, "r", encoding="utf-8") as handle:
        test_data = json.load(handle)

    img_embeds: list[np.ndarray] = []
    txt_embeds: list[np.ndarray] = []

    with torch.no_grad():
        for item in tqdm(test_data, desc=f"Embedding ({cfg.name})"):
            img_path = resolve_image_path(item["image_path"], project_root)
            img = Image.open(img_path).convert("RGB")
            img_tensor = preprocess(img).unsqueeze(0).to(device)
            img_feat = model.encode_image(img_tensor).float()
            if image_adapter is not None:
                img_feat = image_adapter(img_feat)
            img_embeds.append(F.normalize(img_feat, dim=-1).cpu().numpy())

            rid = str(item.get("recipe_id", ""))
            title = item.get("recipe_title") or item.get("recipe_name") or ""
            ingredients = item.get("ingredients", "")
            meta = metadata.get(rid, {})
            instructions = meta.get("instructions") or meta.get("directions", "")

            text = build_full_text(title, ingredients, instructions, max_tokens=cfg.context_length)
            txt_tensor = tokenize_texts([text], context_length=cfg.context_length).to(device)
            txt_feat = model.encode_text(txt_tensor).float()
            if text_adapter is not None:
                txt_feat = text_adapter(txt_feat)
            txt_embeds.append(F.normalize(txt_feat, dim=-1).cpu().numpy())

    sim_matrix = np.vstack(img_embeds) @ np.vstack(txt_embeds).T
    metrics = compute_retrieval_metrics(sim_matrix)
    logger.info(
        "%s -> R@1: %.1f%% | R@5: %.1f%% | R@10: %.1f%% | Score: %d/%d",
        cfg.name,
        metrics["Recall@1"] * 100,
        metrics["Recall@5"] * 100,
        metrics["Recall@10"] * 100,
        metrics["Custom Score"],
        metrics["Max Possible Score"],
    )
    return metrics


def write_reports(results: dict[str, dict[str, Any]], output_dir: Path) -> None:
    """Save evaluation metrics as both a Markdown summary table and JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "evaluation_report.md"
    json_path = output_dir / "evaluation_results.json"

    max_score = next((r["Max Possible Score"] for r in results.values()), 1500)
    lines = [
        "# Quantitative Evaluation Results\n",
        f"| Model | Recall@1 | Recall@5 | Recall@10 | Custom Score (Max {max_score}) |",
        "|-------|----------|----------|-----------|------------------------|",
    ]
    for name, res in results.items():
        lines.append(
            f"| {name} | {res['Recall@1']*100:.1f}% | {res['Recall@5']*100:.1f}% "
            f"| {res['Recall@10']*100:.1f}% | {res['Custom Score']} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved evaluation reports to %s and %s", md_path, json_path)


def parse_args() -> argparse.Namespace:
    root = get_project_root()
    all_keys = [cfg.key for cfg in DEFAULT_EVAL_CONFIGS]
    parser = argparse.ArgumentParser(description="Evaluate zero-shot and adapter recipe retrieval models.")
    parser.add_argument("--test-data", type=Path, default=root / "data/datasets/test_dataset.json")
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=root / "reports")
    parser.add_argument("--models", nargs="+", choices=all_keys, default=all_keys)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = get_project_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.test_data.exists():
        raise FileNotFoundError(
            f"Test dataset not found at {args.test_data}. Run training/split_data.py first."
        )

    metadata_path = args.metadata or find_first_existing(
        [
            root / "data/indexes/recipe_metadata.json",
            root / "data/indexes/recipe_index_metadata_full.json",
            root / "data/indexes/recipe_index_metadata_newdata3.json",
        ]
    )
    metadata: dict[str, dict[str, Any]] = {}
    if metadata_path and metadata_path.exists():
        logger.info("Loading recipe metadata from %s", metadata_path)
        with open(metadata_path, "r", encoding="utf-8") as handle:
            raw_meta = json.load(handle)
        metadata = {str(k): v for k, v in raw_meta.items()}

    selected_keys = set(args.models)
    results: dict[str, dict[str, Any]] = {}
    for cfg in DEFAULT_EVAL_CONFIGS:
        if cfg.key not in selected_keys:
            continue
        metrics = evaluate_model(
            cfg=cfg,
            test_data_path=args.test_data,
            metadata=metadata,
            project_root=root,
            device=device,
        )
        if metrics is not None:
            results[cfg.name] = metrics

    if results:
        write_reports(results, args.output_dir)


if __name__ == "__main__":
    main()
