"""Unit tests for core models, contrastive losses, text formatting, and evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation.evaluate import compute_retrieval_metrics
from recipe_retrieval.losses import circle_loss_sim, infonce_loss, multi_level_circle_loss
from recipe_retrieval.models import (
    ResidualAdapter,
    export_app_checkpoint,
    load_adapter_checkpoint,
)
from recipe_retrieval.paths import get_project_root, resolve_image_path
from recipe_retrieval.text import (
    build_full_text,
    build_short_text,
    normalize_ingredient_list,
    normalize_ingredients,
)
from training.split_data import split_datasets


def test_residual_adapter_starts_as_identity() -> None:
    adapter = ResidualAdapter(dim=768, bottleneck=64)
    x = torch.randn(4, 768)
    out = adapter(x)
    assert out.shape == x.shape
    assert torch.allclose(out, x, atol=1e-6)


def test_residual_adapter_checkpoint_roundtrip(tmp_path: Path) -> None:
    img_ad = ResidualAdapter(dim=128, bottleneck=32)
    txt_ad = ResidualAdapter(dim=128, bottleneck=32)
    with torch.no_grad():
        img_ad.net[2].weight.fill_(0.05)
        txt_ad.net[2].weight.fill_(-0.03)

    ckpt_path = export_app_checkpoint(img_ad, txt_ad, tmp_path / "best_model.pt", epoch=5)
    loaded_img, loaded_txt, meta = load_adapter_checkpoint(ckpt_path, device="cpu")

    assert meta["epoch"] == 5
    assert loaded_img.dim == 128 and loaded_img.bottleneck == 32
    x = torch.randn(2, 128)
    assert torch.allclose(loaded_img(x), img_ad(x))
    assert torch.allclose(loaded_txt(x), txt_ad(x))


def test_infonce_loss_lower_for_aligned_pairs() -> None:
    torch.manual_seed(0)
    base = torch.randn(16, 64)
    shuffled = base[torch.randperm(16)]
    log_temp = torch.tensor(0.07).log()

    loss_aligned = infonce_loss(base, base, log_temp)
    loss_random = infonce_loss(base, shuffled, log_temp)
    assert torch.isfinite(loss_aligned)
    assert loss_aligned.item() < loss_random.item()


def test_multi_level_circle_loss_gradients_and_alignment() -> None:
    torch.manual_seed(0)
    a = torch.randn(8, 32, requires_grad=True)
    b = a.detach() + 0.05 * torch.randn(8, 32)
    c = a.detach() + 0.05 * torch.randn(8, 32)
    d = a.detach() + 0.05 * torch.randn(8, 32)

    loss_aligned = multi_level_circle_loss(a, b, c, d, margin=0.25, gamma=80.0)
    loss_aligned.backward()
    assert torch.isfinite(loss_aligned)
    assert a.grad is not None and torch.isfinite(a.grad).all()

    loss_misaligned = multi_level_circle_loss(
        a.detach(),
        b.flip(0),
        c.detach(),
        d.flip(0),
        margin=0.25,
        gamma=80.0,
    )
    assert loss_aligned.item() < loss_misaligned.item()


def test_circle_loss_sim_diagonal_optimum() -> None:
    perfect = torch.eye(6)
    inverted = 1.0 - torch.eye(6)
    assert circle_loss_sim(perfect).item() < circle_loss_sim(inverted).item()


def test_text_normalization_and_formatting() -> None:
    assert normalize_ingredients(["egg", "bacon", "cheese"], max_ingredients=2) == "egg, bacon"
    assert normalize_ingredient_list("pasta, eggs, pepper") == ["pasta", "eggs", "pepper"]
    assert build_short_text("Carbonara", ["pasta", "eggs"]) == "Carbonara: pasta, eggs"

    long_instructions = " ".join(["stir"] * 400)
    formatted = build_full_text("Pasta", ["flour", "water"], long_instructions, max_tokens=40)
    assert formatted.startswith("Title: Pasta\nIngredients: flour, water\nInstructions:")
    assert len(formatted.split()) < 40


def test_compute_retrieval_metrics_exact() -> None:
    # 3 queries: query 0 -> rank 1 (+3), query 1 -> rank 2 (+2), query 2 -> rank 3 (+1)
    sim = np.array(
        [
            [0.9, 0.2, 0.1],
            [0.8, 0.7, 0.1],
            [0.9, 0.8, 0.3],
        ],
        dtype=np.float32,
    )
    metrics = compute_retrieval_metrics(sim, ks=(1, 2, 3))
    assert metrics["Recall@1"] == pytest.approx(1 / 3)
    assert metrics["Recall@2"] == pytest.approx(2 / 3)
    assert metrics["Recall@3"] == pytest.approx(1.0)
    assert metrics["Custom Score"] == 6
    assert metrics["Max Possible Score"] == 9


def test_split_datasets_prevents_image_and_recipe_leakage(tmp_path: Path) -> None:
    pairs = [
        {"image_path": f"data/img_{i}.jpg", "recipe_id": i, "recipe_title": f"dish {i}"}
        for i in range(20)
    ]
    (tmp_path / "paired_dataset_8k.json").write_text(json.dumps(pairs), encoding="utf-8")
    (tmp_path / "paired_dataset_70k.json").write_text(json.dumps(pairs), encoding="utf-8")

    test_path = split_datasets(tmp_path, test_size=5, seed=42)
    test_items = json.loads(test_path.read_text(encoding="utf-8"))
    train_items = json.loads((tmp_path / "paired_dataset_70k_train.json").read_text(encoding="utf-8"))

    assert len(test_items) == 5
    assert len(train_items) == 15
    assert not ({i["image_path"] for i in test_items} & {i["image_path"] for i in train_items})
    assert not ({i["recipe_id"] for i in test_items} & {i["recipe_id"] for i in train_items})


def test_project_root_and_image_path_resolution() -> None:
    root = get_project_root()
    assert (root / "pyproject.toml").exists()
    resolved = resolve_image_path("../../data/images/pizza.jpg", project_root=root)
    assert resolved == (root / "data/images/pizza.jpg").resolve()
