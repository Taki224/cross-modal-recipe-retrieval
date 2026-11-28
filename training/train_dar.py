"""Phase 3 DAR training: Multi-Level Circle Loss on SAM + LLM augmented 74k pairs.

Trains LongCLIP MLP adapters across four alignment levels:
  1. Original Image <-> Original Recipe Text
  2. SAM-Cropped Image <-> LLM Visual Imagination
  3. Original Image <-> LLM Visual Imagination
  4. SAM-Cropped Image <-> Original Recipe Text
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from lightning import Trainer, seed_everything
from lightning.pytorch import LightningModule
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from PIL import Image
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_retrieval.indexing import save_loss_curve
from recipe_retrieval.losses import multi_level_circle_loss
from recipe_retrieval.models import (
    ResidualAdapter,
    export_app_checkpoint,
    freeze_module,
    load_clip_backbone,
    tokenize_texts,
)
from recipe_retrieval.paths import get_project_root, resolve_image_path
from recipe_retrieval.text import normalize_ingredients

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


class DARDataset(Dataset):
    """Dataset returning original and augmented (SAM crop, LLM imagination) pairs."""

    def __init__(
        self,
        json_path: Path,
        preprocess,
        project_root: Path,
        context_length: int = 248,
    ) -> None:
        with open(json_path, "r", encoding="utf-8") as handle:
            self.data = json.load(handle)
        self.preprocess = preprocess
        self.project_root = project_root
        self.context_length = context_length

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        item = self.data[idx]

        orig_img_path = resolve_image_path(item["image_path"], self.project_root)
        aug_img_path = resolve_image_path(item["aug_image_path"], self.project_root)

        orig_img = self.preprocess(Image.open(orig_img_path).convert("RGB"))
        aug_img = self.preprocess(Image.open(aug_img_path).convert("RGB"))

        title = item.get("recipe_title") or item.get("recipe_name") or ""
        ingredients = normalize_ingredients(item.get("ingredients", ""))
        orig_text = f"Title: {title}\nIngredients: {ingredients}"
        aug_text = str(item.get("aug_visual_text", "") or orig_text)

        orig_tokens = tokenize_texts([orig_text], context_length=self.context_length)[0]
        aug_tokens = tokenize_texts([aug_text], context_length=self.context_length)[0]
        return orig_img, orig_tokens, aug_img, aug_tokens


class LitDAR(LightningModule):
    """LightningModule optimizing DAR Multi-Level Circle Loss on frozen LongCLIP."""

    def __init__(
        self,
        model: nn.Module,
        image_adapter: nn.Module,
        text_adapter: nn.Module,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        margin: float = 0.25,
        gamma: float = 80.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.image_adapter = image_adapter
        self.text_adapter = text_adapter
        self.lr = lr
        self.weight_decay = weight_decay
        self.margin = margin
        self.gamma = gamma

    def on_train_start(self) -> None:
        self.model.eval()

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        orig_img, orig_txt, aug_img, aug_txt = batch

        with torch.no_grad():
            orig_img_feats = self.model.encode_image(orig_img).float()
            aug_img_feats = self.model.encode_image(aug_img).float()
            orig_txt_feats = self.model.encode_text(orig_txt).float()
            aug_txt_feats = self.model.encode_text(aug_txt).float()

        loss = multi_level_circle_loss(
            self.image_adapter(orig_img_feats),
            self.text_adapter(orig_txt_feats),
            self.image_adapter(aug_img_feats),
            self.text_adapter(aug_txt_feats),
            margin=self.margin,
            gamma=self.gamma,
        )
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = [*self.image_adapter.parameters(), *self.text_adapter.parameters()]
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        scheduler = OneCycleLR(
            optimizer,
            max_lr=self.lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.1,
            anneal_strategy="cos",
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def train_dar(args: argparse.Namespace) -> Path:
    """Train the DAR adapter model and export ``best_model.pt``."""
    root = get_project_root()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed, workers=True)

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"DAR dataset not found at {args.dataset}. Run data_augmentation_dar/data_augmentation.py first."
        )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model, preprocess, source = load_clip_backbone(
        model_name=args.model_name,
        pretrained=args.pretrained,
        context_length=args.context_length,
        device=device,
    )
    freeze_module(model)
    logger.info("Loaded frozen %s (%s, ctx=%d)", args.model_name, source, args.context_length)

    embed_dim = model.text_projection.shape[1] if getattr(model, "text_projection", None) is not None else 768
    image_adapter = ResidualAdapter(dim=embed_dim, bottleneck=args.bottleneck).to(device)
    text_adapter = ResidualAdapter(dim=embed_dim, bottleneck=args.bottleneck).to(device)

    dataset = DARDataset(
        json_path=args.dataset,
        preprocess=preprocess,
        project_root=root,
        context_length=args.context_length,
    )
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    logger.info("DAR dataset size: %d pairs | Batch size: %d", len(dataset), args.batch_size)

    lit_model = LitDAR(
        model=model,
        image_adapter=image_adapter,
        text_adapter=text_adapter,
        lr=args.lr,
        weight_decay=args.weight_decay,
        margin=args.margin,
        gamma=args.gamma,
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=str(args.checkpoint_dir),
        filename="dar_best_model",
        monitor="train_loss_epoch",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stopping = EarlyStopping(monitor="train_loss_epoch", patience=args.patience, mode="min")
    csv_logger = CSVLogger(save_dir=str(root / "reports"), name="dar_lightning_logs")

    trainer = Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else 32,
        callbacks=[checkpoint_cb, early_stopping],
        logger=csv_logger,
        default_root_dir=str(args.checkpoint_dir),
    )

    last_ckpt = args.checkpoint_dir / "last.ckpt"
    resume_path = str(last_ckpt) if last_ckpt.exists() and not args.overwrite else None
    trainer.fit(lit_model, train_dataloaders=train_loader, ckpt_path=resume_path)

    app_ckpt_path = args.checkpoint_dir / "best_model.pt"
    if checkpoint_cb.best_model_path:
        ckpt = torch.load(checkpoint_cb.best_model_path, map_location=device)
        state_dict = ckpt.get("state_dict", ckpt)
        image_adapter.load_state_dict(
            {k.removeprefix("image_adapter."): v for k, v in state_dict.items() if k.startswith("image_adapter.")}
        )
        text_adapter.load_state_dict(
            {k.removeprefix("text_adapter."): v for k, v in state_dict.items() if k.startswith("text_adapter.")}
        )
        export_app_checkpoint(image_adapter, text_adapter, app_ckpt_path)
        logger.info("Exported DAR app checkpoint to %s", app_ckpt_path)

    metrics_path = Path(csv_logger.log_dir) / "metrics.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        if "train_loss_epoch" in metrics.columns:
            losses = metrics.dropna(subset=["train_loss_epoch"]).groupby("epoch")["train_loss_epoch"].last().tolist()
            save_loss_curve(
                losses,
                output_path=root / "reports/figures/training_loss_dar_74k.png",
                title="DAR Training Loss (Multi-Level Circle Loss)",
                ylabel="Multi-Level Circle Loss",
                color="purple",
            )

    return app_ckpt_path


def parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Train Phase 3 DAR adapters with Multi-Level Circle Loss.")
    parser.add_argument("--dataset", type=Path, default=root / "data/datasets/paired_dataset_dar_70k_train.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=root / "models/checkpoints/dar_74k")
    parser.add_argument("--model-name", default="ViT-L-14")
    parser.add_argument("--pretrained", default="longclip")
    parser.add_argument("--context-length", type=int, default=248)
    parser.add_argument("--bottleneck", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=80.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dar(args)


if __name__ == "__main__":
    main()
