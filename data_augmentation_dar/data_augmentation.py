"""DAR (Data Augmentation for Recipe retrieval) dataset preparation pipeline.

Generates two complementary augmented views for every image-recipe training pair:
  1. Visual augmentation: Meta's Segment Anything Model (SAM ViT-H) segments the
     central food item and replaces background distractions with white pixels.
  2. Textual augmentation: A local LLM (Llama 3 via Ollama) translates structured
     recipe ingredients and steps into a concise ~30-word visual plate description.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import sys
import urllib.request
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
import requests
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_retrieval.paths import get_project_root, resolve_image_path
from recipe_retrieval.text import normalize_ingredients

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SAM_VIT_H_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"


def ensure_sam_weights(checkpoint_path: Path) -> Path:
    """Download official SAM ViT-H weights if not already present locally."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint_path.exists():
        logger.info("Downloading SAM ViT-H checkpoint to %s...", checkpoint_path)
        urllib.request.urlretrieve(SAM_VIT_H_URL, str(checkpoint_path))
        logger.info("SAM checkpoint download complete.")
    return checkpoint_path


def augment_text_with_ollama(
    title: str,
    ingredients: Any,
    instructions: str = "",
    ollama_url: str = "http://localhost:11434/api/generate",
    ollama_model: str = "llama3",
    timeout: int = 30,
) -> str:
    """Generate a ~30-word visual description of the finished dish using Ollama."""
    ing_text = normalize_ingredients(ingredients)
    prompt = (
        f"Recipe Name: {title}\n"
        f"Ingredients: {ing_text}\n"
        f"Instructions: {instructions[:500]}\n\n"
        "Based on the recipe above, write a brief, highly visual description (around 30 words) "
        "of what the final prepared dish looks like on a plate. "
        "Focus only on its visual appearance, colors, textures, and plating. "
        "Do not include the recipe instructions or greeting.\n"
        "Description:"
    )

    payload = {"model": ollama_model, "prompt": prompt, "stream": False}
    try:
        response = requests.post(ollama_url, json=payload, timeout=timeout)
        response.raise_for_status()
        generated = response.json().get("response", "").strip()
        if generated:
            return generated
    except Exception as exc:
        logger.warning("Ollama request failed for '%s' (%s); using fallback text.", title, exc)

    return f"{title} with {ing_text[:100]}".strip()


def extract_food_with_sam(
    predictor: Any,
    image_path: Path,
    output_path: Path,
) -> bool:
    """Segment the central food object with SAM and save on a clean white background."""
    if not image_path.exists():
        return False

    image = cv2.imread(str(image_path))
    if image is None:
        return False
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    predictor.set_image(image_rgb)
    height, width = image.shape[:2]
    masks, scores, _ = predictor.predict(
        point_coords=np.array([[width // 2, height // 2]]),
        point_labels=np.array([1]),
        multimask_output=True,
    )

    best_mask = masks[int(np.argmax(scores))]
    result_img = image_rgb.copy()
    result_img[~best_mask] = [255, 255, 255]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))
    return True


def _atomic_write_json(path: Path, data: list[dict[str, Any]]) -> None:
    """Atomically write JSON via a temporary sibling file so crashes never corrupt checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.replace(tmp_path, path)


def run_augmentation(args: argparse.Namespace) -> Path:
    """Execute resumable parallel DAR augmentation over the training dataset."""
    from segment_anything import SamPredictor, sam_model_registry

    root = get_project_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    sam_checkpoint = ensure_sam_weights(args.sam_checkpoint)
    sam = sam_model_registry["vit_h"](checkpoint=str(sam_checkpoint))
    sam.to(device=device)
    predictor = SamPredictor(sam)

    with open(args.input, "r", encoding="utf-8") as handle:
        dataset: list[dict[str, Any]] = json.load(handle)

    if args.limit is not None:
        dataset = dataset[: args.limit]
        logger.info("Debug limit active: processing %d pairs.", len(dataset))

    augmented_dataset: list[dict[str, Any]] = []
    processed_keys: set[str] = set()
    if args.output.exists() and not args.overwrite:
        try:
            with open(args.output, "r", encoding="utf-8") as handle:
                augmented_dataset = json.load(handle)
            processed_keys = {
                f"{item.get('image_path', '')}||{item.get('recipe_id', '')}"
                for item in augmented_dataset
            }
            logger.info("Resuming from %d previously augmented pairs.", len(processed_keys))
        except Exception as exc:
            logger.warning("Could not load existing progress (%s); starting fresh.", exc)

    remaining = [
        item
        for item in dataset
        if f"{item.get('image_path', '')}||{item.get('recipe_id', '')}" not in processed_keys
    ]
    logger.info("Total pairs: %d | Remaining: %d", len(dataset), len(remaining))

    args.cropped_dir.mkdir(parents=True, exist_ok=True)
    sam_lock = Lock()

    def process_item(item: dict[str, Any]) -> dict[str, Any] | None:
        orig_img_rel = item["image_path"]
        orig_img_path = resolve_image_path(orig_img_rel, root)
        recipe_id = str(item.get("recipe_id", ""))
        title = item.get("recipe_title") or item.get("recipe_name") or ""
        ingredients = item.get("ingredients", "")
        instructions = str(item.get("directions") or item.get("instructions") or "")

        aug_img_path = args.cropped_dir / f"sam_{orig_img_path.name}"
        if not aug_img_path.exists():
            with sam_lock:
                ok = extract_food_with_sam(predictor, orig_img_path, aug_img_path)
            if not ok:
                return None

        aug_text = augment_text_with_ollama(
            title=title,
            ingredients=ingredients,
            instructions=instructions,
            ollama_url=args.ollama_url,
            ollama_model=args.ollama_model,
        )

        try:
            stored_aug_path = str(aug_img_path.resolve().relative_to(root))
        except ValueError:
            stored_aug_path = str(aug_img_path.resolve())

        return {
            "recipe_id": recipe_id,
            "image_path": orig_img_rel,
            "aug_image_path": stored_aug_path,
            "recipe_title": title,
            "ingredients": ingredients,
            "aug_visual_text": aug_text,
        }

    if remaining:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_item, item) for item in remaining]
            saved_since_ckpt = 0
            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="DAR Augmentation",
            ):
                result = future.result()
                if result is not None:
                    augmented_dataset.append(result)
                    saved_since_ckpt += 1
                    if saved_since_ckpt % args.checkpoint_every == 0:
                        _atomic_write_json(args.output, augmented_dataset)

    _atomic_write_json(args.output, augmented_dataset)
    logger.info("Saved %d DAR-augmented pairs to %s", len(augmented_dataset), args.output)
    return args.output


def parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Generate DAR SAM-cropped images and LLM visual descriptions.")
    parser.add_argument("--input", type=Path, default=root / "data/datasets/paired_dataset_70k_train.json")
    parser.add_argument("--output", type=Path, default=root / "data/datasets/paired_dataset_dar_70k_train.json")
    parser.add_argument("--cropped-dir", type=Path, default=root / "data/images/sam_cropped")
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
        default=root / "sam_weights/sam_vit_h_4b8939.pth",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--ollama-model", default="llama3")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N pairs (debug mode).")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_augmentation(args)


if __name__ == "__main__":
    main()
