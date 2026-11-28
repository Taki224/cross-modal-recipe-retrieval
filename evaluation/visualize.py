"""t-SNE visualization of aligned image and recipe embeddings."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_retrieval.models import (
    load_adapter_checkpoint,
    load_clip_backbone,
    tokenize_texts,
)
from recipe_retrieval.paths import get_project_root, resolve_image_path
from recipe_retrieval.text import normalize_ingredients

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def extract_pair_embeddings(
    model_name: str,
    pretrained: str,
    context_length: int,
    checkpoint_path: Path,
    test_data: list[dict],
    project_root: Path,
    device: str,
    subset_size: int = 60,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a random subset of paired test images and recipes."""
    model, preprocess, _ = load_clip_backbone(
        model_name=model_name,
        pretrained=pretrained,
        context_length=context_length,
        device=device,
    )
    model.eval()

    image_adapter = text_adapter = None
    if checkpoint_path.exists():
        logger.info("Loading adapter checkpoint from %s", checkpoint_path)
        image_adapter, text_adapter, _ = load_adapter_checkpoint(checkpoint_path, device=device)
    else:
        logger.warning("Checkpoint %s not found; plotting zero-shot backbone embeddings.", checkpoint_path)

    rng = np.random.default_rng(seed)
    count = min(subset_size, len(test_data))
    indices = rng.choice(len(test_data), size=count, replace=False)
    subset = [test_data[int(i)] for i in indices]

    img_embeds: list[np.ndarray] = []
    txt_embeds: list[np.ndarray] = []

    with torch.no_grad():
        for item in tqdm(subset, desc="Extracting embeddings"):
            img_path = resolve_image_path(item["image_path"], project_root)
            img = Image.open(img_path).convert("RGB")
            img_feat = model.encode_image(preprocess(img).unsqueeze(0).to(device)).float()
            if image_adapter is not None:
                img_feat = image_adapter(img_feat)
            img_embeds.append(F.normalize(img_feat, dim=-1).cpu().numpy())

            title = item.get("recipe_title") or item.get("recipe_name") or ""
            ingredients = normalize_ingredients(item.get("ingredients", ""), max_ingredients=15)
            text = f"Title: {title}\nIngredients: {ingredients}"
            txt_tokens = tokenize_texts([text], context_length=context_length).to(device)
            txt_feat = model.encode_text(txt_tokens).float()
            if text_adapter is not None:
                txt_feat = text_adapter(txt_feat)
            txt_embeds.append(F.normalize(txt_feat, dim=-1).cpu().numpy())

    return np.vstack(img_embeds), np.vstack(txt_embeds)


def plot_tsne_alignment(
    img_embeds: np.ndarray,
    txt_embeds: np.ndarray,
    output_path: Path,
    perplexity: int = 15,
    seed: int = 42,
) -> Path:
    """Project paired embeddings with t-SNE and draw connecting lines between matched pairs."""
    n = len(img_embeds)
    effective_perplexity = min(perplexity, max(2, n - 1))
    combined = np.vstack([img_embeds, txt_embeds])
    projected = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    ).fit_transform(combined)

    img_proj = projected[:n]
    txt_proj = projected[n:]

    fig, ax = plt.subplots(figsize=(11, 9))
    ax.scatter(img_proj[:, 0], img_proj[:, 1], c="#2563eb", alpha=0.7, label="Dish Images", s=55)
    ax.scatter(txt_proj[:, 0], txt_proj[:, 1], c="#ea580c", alpha=0.7, label="Recipes", s=55, marker="^")

    for i in range(n):
        ax.plot(
            [img_proj[i, 0], txt_proj[i, 0]],
            [img_proj[i, 1], txt_proj[i, 1]],
            color="black",
            alpha=0.18,
            linewidth=0.9,
        )

    ax.set_title("t-SNE Joint Image–Recipe Embedding Space (DAR Framework)", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved t-SNE visualization to %s", output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Generate t-SNE visualization of image-recipe alignment.")
    parser.add_argument("--test-data", type=Path, default=root / "data/datasets/test_dataset.json")
    parser.add_argument("--checkpoint", type=Path, default=root / "models/checkpoints/dar_74k/best_model.pt")
    parser.add_argument("--output", type=Path, default=root / "reports/figures/tsne_alignment.png")
    parser.add_argument("--model-name", default="ViT-L-14")
    parser.add_argument("--pretrained", default="longclip")
    parser.add_argument("--context-length", type=int, default=248)
    parser.add_argument("--subset-size", type=int, default=60)
    parser.add_argument("--perplexity", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = get_project_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not args.test_data.exists():
        raise FileNotFoundError(
            f"Test dataset not found at {args.test_data}. Run training/split_data.py first."
        )

    with open(args.test_data, "r", encoding="utf-8") as handle:
        test_data = json.load(handle)

    img_embeds, txt_embeds = extract_pair_embeddings(
        model_name=args.model_name,
        pretrained=args.pretrained,
        context_length=args.context_length,
        checkpoint_path=args.checkpoint,
        test_data=test_data,
        project_root=root,
        device=device,
        subset_size=args.subset_size,
        seed=args.seed,
    )
    plot_tsne_alignment(
        img_embeds=img_embeds,
        txt_embeds=txt_embeds,
        output_path=args.output,
        perplexity=args.perplexity,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
