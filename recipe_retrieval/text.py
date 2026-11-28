"""Recipe text normalization and token-budget truncation utilities."""

from __future__ import annotations

from typing import Any

import open_clip

DEFAULT_MAX_TOKENS = 248
DEFAULT_MAX_INGREDIENTS = 20
TOKEN_COUNT_CONTEXT = 512


def normalize_ingredients(
    ingredients: Any,
    max_ingredients: int = DEFAULT_MAX_INGREDIENTS,
) -> str:
    """Convert an ingredients list or string into a clean comma-separated string."""
    if isinstance(ingredients, list):
        return ", ".join(str(item).strip() for item in ingredients[:max_ingredients] if str(item).strip())
    if isinstance(ingredients, str):
        return ingredients.strip()
    if ingredients is None:
        return ""
    return str(ingredients)


def normalize_ingredient_list(ingredients: Any) -> list[str]:
    """Return ingredients as a list of non-empty strings."""
    if isinstance(ingredients, list):
        return [str(item).strip() for item in ingredients if str(item).strip()]
    if isinstance(ingredients, str):
        return [item.strip() for item in ingredients.split(",") if item.strip()]
    return [str(ingredients)] if ingredients else []


def token_count(text: str, context_length: int = TOKEN_COUNT_CONTEXT) -> int:
    """Count non-padding CLIP tokens in ``text``."""
    try:
        tokens = open_clip.tokenize([text], context_length=context_length)
    except TypeError:
        tokens = open_clip.tokenize([text])
    return int((tokens[0] != 0).sum().item())


def build_short_text(
    title: Any,
    ingredients: Any,
    max_ingredients: int = 10,
) -> str:
    """Build the compact Phase 1 prompt: ``<title>: <ingredients>``."""
    title_str = str(title or "").strip()
    ing_str = normalize_ingredients(ingredients, max_ingredients=max_ingredients)
    return f"{title_str}: {ing_str}" if ing_str else title_str


def build_full_text(
    title: Any,
    ingredients: Any,
    instructions: Any = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_ingredients: int = DEFAULT_MAX_INGREDIENTS,
) -> str:
    """Format a full recipe and binary-search truncate instructions to fit ``max_tokens``.

    Preserves the recipe title and ingredients list before trimming instructions.
    """
    title_str = str(title or "").strip()
    ing_str = normalize_ingredients(ingredients, max_ingredients=max_ingredients)
    inst_str = str(instructions or "").strip()

    base = f"Title: {title_str}\nIngredients: {ing_str}\nInstructions: "
    if not inst_str:
        return base.strip()

    full = base + inst_str
    if token_count(full) <= max_tokens:
        return full

    words = inst_str.split()
    if not words:
        return base.strip()

    low, high = 0, len(words)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = base + " ".join(words[:mid])
        if token_count(candidate) <= max_tokens:
            low = mid
        else:
            high = mid - 1

    return (base + " ".join(words[:low])).strip()
