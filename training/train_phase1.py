"""Phase 1 Baseline training: 5k paired dishes with 256-dim residual MLP adapters.

Trains lightweight image and text residual adapters on top of a frozen CLIP/LongCLIP
ViT-L/14 backbone using symmetric InfoNCE contrastive loss, then optionally builds
the pre-computed recipe embedding index.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_retrieval.indexing import build_recipe_index, save_loss_curve
from recipe_retrieval.losses import infonce_loss
from recipe_retrieval.models import (
    ResidualAdapter,
    export_app_checkpoint,
    freeze_module,
    load_clip_backbone,
    tokenize_texts,
)
from recipe_retrieval.paths import get_project_root, resolve_image_path
from recipe_retrieval.text import build_short_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


class Phase1RecipeDataset(Dataset):
    """Dataset yielding preprocessed dish images and compact title+ingredient tokens."""

    def __init__(
        self,
        json_path: Path,
        preprocess,
        project_root: Path,
        context_length: int = 248,
        max_ingredients: int = 10,
    ) -> None:
        with open(json_path, "r", encoding="utf-8") as handle:
            self.data = json.load(handle)
        self.preprocess = preprocess
        self.project_root = project_root
        self.context_length = context_length
        self.max_ingredients = max_ingredients

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.data[idx]
        img_path = resolve_image_path(item["image_path"], self.project_root)
        img = Image.open(img_path).convert("RGB")
        img_tensor = self.preprocess(img)

        title = item.get("recipe_title") or item.get("recipe_name") or ""
        text = build_short_text(title, item.get("ingredients", []), max_ingredients=self.max_ingredients)
        text_tensor = tokenize_texts([text], context_length=self.context_length)[0]
        return img_tensor, text_tensor


def train_phase1(args: argparse.Namespace) -> Path:
    """Run Phase 1 baseline adapter training and optional recipe indexing."""
    root = get_project_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, preprocess, source = load_clip_backbone(
        model_name=args.model_name,
        pretrained=args.pretrained,
        context_length=args.context_length,
        device=device,
    )
    freeze_module(model)
    model.eval()
    logger.info("Loaded frozen %s (%s, ctx=%d)", args.model_name, source, args.context_length)

    embed_dim = model.text_projection.shape[1] if getattr(model, "text_projection", None) is not None else 768
    image_adapter = ResidualAdapter(dim=embed_dim, bottleneck=args.bottleneck).to(device)
    text_adapter = ResidualAdapter(dim=embed_dim, bottleneck=args.bottleneck).to(device)
    log_temperature = nn.Parameter(torch.tensor(0.07, device=device).log())

    trainable_params = [
        *image_adapter.parameters(),
        *text_adapter.parameters(),
        log_temperature,
    ]
    logger.info("Trainable parameters: %s", f"{sum(p.numel() for p in trainable_params):,}")

    dataset = Phase1RecipeDataset(
        json_path=args.dataset,
        preprocess=preprocess,
        project_root=root,
        context_length=args.context_length,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    checkpoint_path: Path = args.checkpoint
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    if checkpoint_path.exists() and not args.overwrite:
        try:
            ckpt = torch.load(checkpoint_path, map_location=device)
            image_adapter.load_state_dict(ckpt["image_adapter"])
            text_adapter.load_state_dict(ckpt["text_adapter"])
            if "log_temperature" in ckpt:
                log_temperature.data = ckpt["log_temperature"].to(device)
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            logger.info("Resuming from epoch %d (%s)", start_epoch, checkpoint_path)
        except Exception as exc:
            logger.warning("Could not resume from %s (%s); starting fresh.", checkpoint_path, exc)

    best_loss = float("inf")
    no_improve_count = 0
    loss_history: list[float] = []

    image_adapter.train()
    text_adapter.train()

    for epoch in range(start_epoch, args.epochs):
        epoch_losses: list[float] = []
        for images, texts in tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            images = images.to(device)
            texts = texts.to(device)

            with torch.no_grad():
                image_feats = model.encode_image(images).float()
                text_feats = model.encode_text(texts).float()

            image_embeds = image_adapter(image_feats)
            text_embeds = text_adapter(text_feats)
            loss = infonce_loss(image_embeds, text_embeds, log_temperature)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        scheduler.step()
        avg_loss = float(np.mean(epoch_losses))
        loss_history.append(avg_loss)
        logger.info(
            "Epoch %d/%d — avg loss: %.4f | temp: %.4f",
            epoch + 1,
            args.epochs,
            avg_loss,
            log_temperature.exp().item(),
        )

        if avg_loss < best_loss - args.min_delta:
            best_loss = avg_loss
            no_improve_count = 0
            export_app_checkpoint(
                image_adapter=image_adapter,
                text_adapter=text_adapter,
                output_path=checkpoint_path,
                log_temperature=log_temperature,
                epoch=epoch,
            )
            logger.info("Saved new best checkpoint to %s", checkpoint_path)
        else:
            no_improve_count += 1
            if no_improve_count >= args.patience:
                logger.info("Early stopping triggered at epoch %d.", epoch + 1)
                break

    save_loss_curve(
        loss_history,
        output_path=args.figures_dir / "training_loss_phase1.png",
        title="Phase 1 Baseline Training Loss (5k, Bottleneck 256)",
        ylabel="InfoNCE Loss",
    )

    if args.build_index and args.recipe_csv.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        image_adapter.load_state_dict(ckpt["image_adapter"])
        text_adapter.load_state_dict(ckpt["text_adapter"])
        build_recipe_index(
            model=model,
            text_adapter=text_adapter,
            recipe_csv_path=args.recipe_csv,
            index_path=root / "data/indexes/recipe_index_phase1.npy",
            index_ids_path=root / "data/indexes/recipe_index_ids_phase1.npy",
            metadata_path=root / "data/indexes/recipe_metadata.json",
            device=device,
            context_length=args.context_length,
            short_format=True,
        )

    return checkpoint_path


def parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Train Phase 1 Baseline (5k) recipe retrieval adapters.")
    parser.add_argument("--dataset", type=Path, default=root / "data/datasets/paired_dataset_train.json")
    parser.add_argument("--checkpoint", type=Path, default=root / "models/checkpoints/phase1/best_model.pt")
    parser.add_argument("--recipe-csv", type=Path, default=root / "data/datasets/recipe_dataset_2m.csv")
    parser.add_argument("--figures-dir", type=Path, default=root / "reports/figures")
    parser.add_argument("--model-name", default="ViT-L-14")
    parser.add_argument("--pretrained", default="longclip")
    parser.add_argument("--context-length", type=int, default=248)
    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--build-index", action="store_true", help="Pre-compute the 2M recipe embedding index after training.")
    parser.add_argument("--overwrite", action="store_true", help="Train from scratch even if a checkpoint exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_phase1(args)


if __name__ == "__main__":
    main()
