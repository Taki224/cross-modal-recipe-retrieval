"""Shared recipe index generation and headless plotting utilities."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from recipe_retrieval.models import tokenize_texts
from recipe_retrieval.text import build_full_text, build_short_text

logger = logging.getLogger(__name__)


def save_loss_curve(
    loss_values: list[float],
    output_path: Path,
    title: str = "Training Loss",
    ylabel: str = "Loss",
    color: str | None = None,
) -> Path | None:
    """Plot and save a training loss curve headlessly."""
    if not loss_values:
        logger.info("Skipping loss curve generation (no epochs recorded).")
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    plot_kwargs = {"marker": "o"}
    if color:
        plot_kwargs["color"] = color
    ax.plot(range(1, len(loss_values) + 1), loss_values, **plot_kwargs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved loss curve to %s", output_path)
    return output_path


def load_recipes_dataframe(recipe_csv_path: Path) -> pd.DataFrame:
    """Load the Food.com 2M CSV and standardize columns (``recipe_id``, ``title``, ``ingredients``, ``directions``)."""
    recipes_df = pd.read_csv(recipe_csv_path)
    if "ingredients" in recipes_df.columns and len(recipes_df) > 0 and isinstance(recipes_df["ingredients"].iloc[0], str):
        try:
            recipes_df["ingredients"] = recipes_df["ingredients"].apply(ast.literal_eval)
        except (ValueError, SyntaxError):
            pass

    if "title" not in recipes_df.columns and "name" in recipes_df.columns:
        recipes_df = recipes_df.rename(columns={"name": "title"})
    if "directions" not in recipes_df.columns:
        recipes_df["directions"] = ""

    recipes_df = (
        recipes_df.dropna(subset=["title", "ingredients", "directions"])
        .reset_index(names=["recipe_id"])
    )
    recipes_df["title"] = recipes_df["title"].astype(str)
    return recipes_df


def build_recipe_index(
    model: nn.Module,
    text_adapter: nn.Module,
    recipe_csv_path: Path,
    index_path: Path,
    index_ids_path: Path,
    metadata_path: Path | None = None,
    device: str = "cpu",
    context_length: int = 248,
    batch_size: int = 2048,
    short_format: bool = False,
    overwrite: bool = False,
    text_formatter: Callable[[pd.Series], str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-compute L2-normalized text embeddings for all recipes in the corpus."""
    recipes_df = load_recipes_dataframe(recipe_csv_path)
    recipe_ids = recipes_df["recipe_id"].astype(int).to_numpy()

    if index_path.exists() and not overwrite:
        logger.info("Index already exists at %s; skipping embedding.", index_path)
        recipe_index = np.load(index_path)
    else:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_ids_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(index_ids_path, recipe_ids)

        logger.info("Indexing %d recipes into %s...", len(recipes_df), index_path)
        all_embeddings: list[np.ndarray] = []

        model.eval()
        text_adapter.eval()
        with torch.no_grad():
            for start in tqdm(range(0, len(recipes_df), batch_size), desc="Indexing recipes"):
                batch = recipes_df.iloc[start : start + batch_size]
                if text_formatter is not None:
                    texts = [text_formatter(row) for _, row in batch.iterrows()]
                elif short_format:
                    texts = [
                        build_short_text(row["title"], row["ingredients"], max_ingredients=10)
                        for _, row in batch.iterrows()
                    ]
                else:
                    texts = [
                        build_full_text(
                            row["title"],
                            row["ingredients"],
                            row.get("directions", ""),
                            max_tokens=context_length,
                        )
                        for _, row in batch.iterrows()
                    ]

                tokens = tokenize_texts(texts, context_length=context_length).to(device)
                feats = model.encode_text(tokens).float()
                embeds = F.normalize(text_adapter(feats), dim=-1)
                all_embeddings.append(embeds.cpu().numpy())

        recipe_index = np.vstack(all_embeddings)
        np.save(index_path, recipe_index)
        logger.info("Saved recipe index %s with shape %s", index_path, recipe_index.shape)

    if metadata_path is not None and (overwrite or not metadata_path.exists()):
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            str(row["recipe_id"]): {
                "title": row["title"],
                "ingredients": row["ingredients"],
                "instructions": str(row.get("directions", "")),
            }
            for _, row in recipes_df.iterrows()
        }
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle)
        logger.info("Saved recipe metadata to %s", metadata_path)

    return recipe_index, recipe_ids
