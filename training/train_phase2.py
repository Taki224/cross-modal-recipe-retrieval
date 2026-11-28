"""Phase 2 training: LongCLIP full-recipe adapters (Precision 8k & Scale 74k).

Consolidates the Phase 2 Precision (8k) and Phase 2 Scale (74k) PyTorch Lightning
training pipelines into a single configurable CLI script. Uses 248-token LongCLIP
with full structured recipes (title + ingredients + instructions), symmetric InfoNCE
loss, OneCycleLR scheduling, and optional 2M recipe index generation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightning import Trainer, seed_everything
from lightning.pytorch import LightningModule
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from PIL import Image
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset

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
    unfreeze_last_layers,
)
from recipe_retrieval.paths import find_first_existing, get_project_root, resolve_image_path
from recipe_retrieval.text import build_full_text, normalize_ingredients

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Phase2Preset:
    name: str
    dataset_rel: str
    checkpoint_dir_rel: str
    index_rel: str
    index_ids_rel: str
    loss_plot_name: str
    batch_size: int
    min_delta: float


PRESETS: dict[str, Phase2Preset] = {
    "precision_8k": Phase2Preset(
        name="Phase 2 Precision (8k)",
        dataset_rel="data/datasets/paired_dataset_8k_train.json",
        checkpoint_dir_rel="models/checkpoints/phase2_8k",
        index_rel="data/indexes/recipe_index_phase2_8k.npy",
        index_ids_rel="data/indexes/recipe_index_ids_phase2_8k.npy",
        loss_plot_name="training_loss_phase2_8k.png",
        batch_size=512,
        min_delta=0.01,
    ),
    "scale_74k": Phase2Preset(
        name="Phase 2 Scale (74k)",
        dataset_rel="data/datasets/paired_dataset_70k_train.json",
        checkpoint_dir_rel="models/checkpoints/phase2_74k",
        index_rel="data/indexes/recipe_index_phase2_74k.npy",
        index_ids_rel="data/indexes/recipe_index_ids_phase2_74k.npy",
        loss_plot_name="training_loss_phase2_74k.png",
        batch_size=2048,
        min_delta=0.05,
    ),
}


class FullRecipeDataset(Dataset):
    """Dataset returning dish images paired with 248-token formatted full recipes."""

    def __init__(
        self,
        json_path: Path,
        preprocess,
        project_root: Path,
        metadata_path: Path | None = None,
        max_tokens: int = 248,
        max_ingredients: int = 20,
        return_short_text: bool = False,
    ) -> None:
        with open(json_path, "r", encoding="utf-8") as handle:
            self.data = json.load(handle)
        self.preprocess = preprocess
        self.project_root = project_root
        self.max_tokens = max_tokens
        self.max_ingredients = max_ingredients
        self.return_short_text = return_short_text

        self.metadata: dict[str, dict] = {}
        if metadata_path and metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as handle:
                raw = json.load(handle)
            self.metadata = {str(k): v for k, v in raw.items()}

        self.recipe_texts = self._build_text_cache()

    def _build_text_cache(self) -> dict[str, str]:
        cache: dict[str, str] = {}
        for item in self.data:
            rid = str(item.get("recipe_id", ""))
            if not rid or rid in cache:
                continue
            meta = self.metadata.get(rid, {})
            title = meta.get("title") or item.get("recipe_title") or item.get("recipe_name") or ""
            ingredients = meta.get("ingredients") or item.get("ingredients", "")
            instructions = meta.get("instructions") or meta.get("directions", "")
            cache[rid] = build_full_text(
                title,
                ingredients,
                instructions,
                max_tokens=self.max_tokens,
                max_ingredients=self.max_ingredients,
            )
        return cache

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        img_path = resolve_image_path(item["image_path"], self.project_root)
        img_tensor = self.preprocess(Image.open(img_path).convert("RGB"))

        rid = str(item.get("recipe_id", ""))
        text = self.recipe_texts.get(rid)
        if text is None:
            title = item.get("recipe_title") or item.get("recipe_name") or ""
            text = build_full_text(
                title,
                item.get("ingredients", ""),
                "",
                max_tokens=self.max_tokens,
                max_ingredients=self.max_ingredients,
            )

        text_tensor = tokenize_texts([text], context_length=self.max_tokens)[0]
        if not self.return_short_text:
            return img_tensor, text_tensor

        title = item.get("recipe_title") or item.get("recipe_name") or ""
        short_text = (
            f"Title: {title}\n"
            f"Ingredients: {normalize_ingredients(item.get('ingredients', ''), self.max_ingredients)}"
        )
        short_tensor = tokenize_texts([short_text], context_length=self.max_tokens)[0]
        return img_tensor, text_tensor, short_tensor


class LitRecipeRetrieval(LightningModule):
    """LightningModule for contrastive alignment of CLIP/LongCLIP adapters."""

    def __init__(
        self,
        model: nn.Module,
        image_adapter: nn.Module,
        text_adapter: nn.Module,
        log_temperature: nn.Parameter,
        train_base: bool,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        use_hard_positive_aug: bool = False,
        hard_positive_weight: float = 0.5,
        use_hard_negative_loss: bool = False,
        hard_negative_k: int = 3,
        hard_negative_margin: float = 0.2,
        hard_negative_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.model = model
        self.image_adapter = image_adapter
        self.text_adapter = text_adapter
        self.log_temperature = log_temperature
        self.train_base = train_base
        self.lr = lr
        self.weight_decay = weight_decay
        self.use_hard_positive_aug = use_hard_positive_aug
        self.hard_positive_weight = hard_positive_weight
        self.use_hard_negative_loss = use_hard_negative_loss
        self.hard_negative_k = hard_negative_k
        self.hard_negative_margin = hard_negative_margin
        self.hard_negative_weight = hard_negative_weight

    def on_train_start(self) -> None:
        self.model.train(self.train_base)

    def _encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.train_base:
            return self.model.encode_text(tokens).float()
        with torch.no_grad():
            return self.model.encode_text(tokens).float()

    def _encode_image(self, images: torch.Tensor) -> torch.Tensor:
        if self.train_base:
            return self.model.encode_image(images).float()
        with torch.no_grad():
            return self.model.encode_image(images).float()

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        if self.use_hard_positive_aug:
            images, texts, texts_short = batch
        else:
            images, texts = batch
            texts_short = None

        image_embeds = self.image_adapter(self._encode_image(images))
        text_embeds = self.text_adapter(self._encode_text(texts))
        loss = infonce_loss(image_embeds, text_embeds, self.log_temperature)

        if self.use_hard_positive_aug and texts_short is not None:
            short_embeds = self.text_adapter(self._encode_text(texts_short))
            pos_loss = infonce_loss(image_embeds, short_embeds, self.log_temperature)
            loss = loss + self.hard_positive_weight * pos_loss

        if self.use_hard_negative_loss:
            image_norm = F.normalize(image_embeds, dim=-1)
            text_norm = F.normalize(text_embeds, dim=-1)
            logits = image_norm @ text_norm.T
            mask = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
            logits = logits.masked_fill(mask, -1e9)
            hard_k = min(self.hard_negative_k, max(1, logits.size(1) - 1))
            hard_neg_vals, _ = logits.topk(hard_k, dim=1)
            hard_neg_loss = F.relu(hard_neg_vals - self.hard_negative_margin).mean()
            loss = loss + self.hard_negative_weight * hard_neg_loss

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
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


def _extract_epoch_losses(metrics_path: Path) -> list[float]:
    if not metrics_path.exists():
        return []
    metrics = pd.read_csv(metrics_path)
    if "train_loss_epoch" in metrics.columns:
        return metrics.dropna(subset=["train_loss_epoch"]).groupby("epoch")["train_loss_epoch"].last().tolist()
    if "train_loss_step" in metrics.columns:
        return metrics.dropna(subset=["train_loss_step"])["train_loss_step"].tolist()
    return []


def train_phase2(args: argparse.Namespace) -> Path:
    """Run Phase 2 adapter training, export ``best_model.pt``, and optionally index recipes."""
    root = get_project_root()
    preset = PRESETS[args.variant]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(args.seed, workers=True)

    dataset_path = args.dataset or (root / preset.dataset_rel)
    checkpoint_dir = args.checkpoint_dir or (root / preset.checkpoint_dir_rel)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    app_checkpoint_path = checkpoint_dir / "best_model.pt"

    metadata_path = args.metadata or find_first_existing(
        [
            root / "data/indexes/recipe_metadata.json",
            root / "data/indexes/recipe_index_metadata_full.json",
            root / "data/indexes/recipe_index_metadata_newdata3.json",
        ]
    )

    model, preprocess, source = load_clip_backbone(
        model_name=args.model_name,
        pretrained=args.pretrained,
        context_length=args.context_length,
        device=device,
    )
    freeze_module(model)
    unfrozen = unfreeze_last_layers(model, args.unfreeze_last_layers)
    train_base = len(unfrozen) > 0
    logger.info("Loaded %s (%s, ctx=%d, unfrozen_blocks=%d)", args.model_name, source, args.context_length, args.unfreeze_last_layers)

    embed_dim = model.text_projection.shape[1] if getattr(model, "text_projection", None) is not None else 768
    image_adapter = ResidualAdapter(dim=embed_dim, bottleneck=args.bottleneck).to(device)
    text_adapter = ResidualAdapter(dim=embed_dim, bottleneck=args.bottleneck).to(device)
    log_temperature = nn.Parameter(torch.tensor(0.07).log())

    dataset = FullRecipeDataset(
        json_path=dataset_path,
        preprocess=preprocess,
        project_root=root,
        metadata_path=metadata_path,
        max_tokens=args.context_length,
        return_short_text=args.hard_positive_aug,
    )
    batch_size = args.batch_size or preset.batch_size
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    logger.info("Dataset: %d pairs | Batch size: %d | Batches/epoch: %d", len(dataset), batch_size, len(train_loader))

    lit_model = LitRecipeRetrieval(
        model=model,
        image_adapter=image_adapter,
        text_adapter=text_adapter,
        log_temperature=log_temperature,
        train_base=train_base,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_hard_positive_aug=args.hard_positive_aug,
        use_hard_negative_loss=args.hard_negative_loss,
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best_model",
        monitor="train_loss_epoch",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    early_stopping = EarlyStopping(
        monitor="train_loss_epoch",
        mode="min",
        patience=args.patience,
        min_delta=args.min_delta if args.min_delta is not None else preset.min_delta,
    )
    csv_logger = CSVLogger(save_dir=str(root / "reports"), name=f"lightning_logs_{args.variant}")

    trainer = Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else 32,
        gradient_clip_val=1.0,
        log_every_n_steps=args.log_every,
        callbacks=[checkpoint_cb, early_stopping, LearningRateMonitor(logging_interval="step")],
        logger=csv_logger,
        default_root_dir=str(checkpoint_dir),
    )

    best_ckpt_path = checkpoint_dir / "best_model.ckpt"
    if app_checkpoint_path.exists() and not args.overwrite:
        logger.info("Found existing %s; skipping training.", app_checkpoint_path)
        ckpt_files = list(checkpoint_dir.glob("best_model*.ckpt"))
        if ckpt_files:
            best_ckpt_path = max(ckpt_files, key=os.path.getmtime)
    else:
        last_ckpt = checkpoint_dir / "last.ckpt"
        resume_path = str(last_ckpt) if last_ckpt.exists() and not args.overwrite else None
        trainer.fit(lit_model, train_dataloaders=train_loader, ckpt_path=resume_path)
        if checkpoint_cb.best_model_path:
            best_ckpt_path = Path(checkpoint_cb.best_model_path)

        save_loss_curve(
            _extract_epoch_losses(Path(csv_logger.log_dir) / "metrics.csv"),
            output_path=root / "reports/figures" / preset.loss_plot_name,
            title=f"{preset.name} Training Loss",
            ylabel="InfoNCE Loss",
        )

    if best_ckpt_path.exists():
        checkpoint = torch.load(best_ckpt_path, map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)
        image_adapter.load_state_dict(
            {k.removeprefix("image_adapter."): v for k, v in state_dict.items() if k.startswith("image_adapter.")}
        )
        text_adapter.load_state_dict(
            {k.removeprefix("text_adapter."): v for k, v in state_dict.items() if k.startswith("text_adapter.")}
        )
        if "log_temperature" in state_dict:
            log_temperature.data = state_dict["log_temperature"]

        export_app_checkpoint(
            image_adapter=image_adapter,
            text_adapter=text_adapter,
            output_path=app_checkpoint_path,
            log_temperature=log_temperature,
        )
        logger.info("Exported app checkpoint to %s", app_checkpoint_path)

    if args.build_index and args.recipe_csv.exists():
        build_recipe_index(
            model=model,
            text_adapter=text_adapter,
            recipe_csv_path=args.recipe_csv,
            index_path=root / preset.index_rel,
            index_ids_path=root / preset.index_ids_rel,
            metadata_path=root / "data/indexes/recipe_metadata.json",
            device=device,
            context_length=args.context_length,
        )

    return app_checkpoint_path


def parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Train Phase 2 LongCLIP recipe adapters.")
    parser.add_argument(
        "--variant",
        choices=tuple(PRESETS.keys()),
        default="scale_74k",
        help="Training preset: precision_8k (8k pairs) or scale_74k (74k pairs).",
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Override training dataset JSON.")
    parser.add_argument("--metadata", type=Path, default=None, help="Override recipe metadata JSON.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Override checkpoint output dir.")
    parser.add_argument("--recipe-csv", type=Path, default=root / "data/datasets/recipe_dataset_2m.csv")
    parser.add_argument("--model-name", default="ViT-L-14")
    parser.add_argument("--pretrained", default="longclip")
    parser.add_argument("--context-length", type=int, default=248)
    parser.add_argument("--bottleneck", type=int, default=64)
    parser.add_argument("--unfreeze-last-layers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hard-positive-aug", action="store_true")
    parser.add_argument("--hard-negative-loss", action="store_true")
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_phase2(args)


if __name__ == "__main__":
    main()
