"""Core models, losses, text formatting, and path utilities for Cross-Modal Recipe Retrieval."""

from recipe_retrieval.losses import (
    circle_loss_sim,
    infonce_loss,
    multi_level_circle_loss,
)
from recipe_retrieval.models import (
    ResidualAdapter,
    export_app_checkpoint,
    freeze_module,
    load_adapter_checkpoint,
    load_clip_backbone,
    tokenize_texts,
    unfreeze_last_layers,
)
from recipe_retrieval.paths import (
    find_first_existing,
    get_project_root,
    resolve_image_path,
)
from recipe_retrieval.text import (
    build_full_text,
    build_short_text,
    normalize_ingredient_list,
    normalize_ingredients,
    token_count,
)

__all__ = [
    "ResidualAdapter",
    "build_full_text",
    "build_short_text",
    "circle_loss_sim",
    "export_app_checkpoint",
    "find_first_existing",
    "freeze_module",
    "get_project_root",
    "infonce_loss",
    "load_adapter_checkpoint",
    "load_clip_backbone",
    "multi_level_circle_loss",
    "normalize_ingredient_list",
    "normalize_ingredients",
    "resolve_image_path",
    "token_count",
    "tokenize_texts",
    "unfreeze_last_layers",
]
