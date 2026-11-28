"""CLIP / LongCLIP backbone loading and residual bottleneck MLP adapters."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import open_clip
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

LONGCLIP_HF_REPO = "BeichenZhang/LongCLIP-L"
LONGCLIP_HF_FILENAME = "longclip-L.pt"


class ResidualAdapter(nn.Module):
    """Parameter-efficient bottleneck MLP adapter with residual connection.

    Initialized as an identity mapping (zero-initialized output projection) so
    fine-tuning starts smoothly from the pretrained CLIP/LongCLIP manifold.
    """

    def __init__(self, dim: int = 768, bottleneck: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.bottleneck = bottleneck
        self.net = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, dim),
        )
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def _expand_context_length(model: nn.Module, context_length: int) -> None:
    """Expand a CLIP model's text positional embeddings and causal mask."""
    current_ctx = getattr(model, "context_length", 77)
    if current_ctx == context_length:
        return

    model.context_length = context_length
    pe = model.positional_embedding
    new_pe = torch.zeros(context_length, pe.shape[1], device=pe.device, dtype=pe.dtype)
    copy_len = min(pe.shape[0], context_length)
    new_pe[:copy_len] = pe[:copy_len]
    if context_length > copy_len:
        new_pe[copy_len:] = pe[-1]
    model.positional_embedding = nn.Parameter(new_pe)

    if hasattr(model, "attn_mask") and model.attn_mask is not None:
        mask = torch.full(
            (context_length, context_length),
            float("-inf"),
            device=model.attn_mask.device,
            dtype=model.attn_mask.dtype,
        )
        mask.triu_(1)
        model.attn_mask = mask


def load_clip_backbone(
    model_name: str = "ViT-L-14",
    pretrained: str = "longclip",
    context_length: int = 248,
    device: str | torch.device | None = None,
) -> tuple[nn.Module, Any, str]:
    """Load either LongCLIP (248-token) or stock OpenCLIP weights.

    Args:
        model_name: OpenCLIP vision-language architecture name.
        pretrained: ``"longclip"`` to load official LongCLIP-L weights from
            Hugging Face (with graceful fallback to padded OpenAI weights), or
            any OpenCLIP pretrained tag such as ``"openai"``.
        context_length: Text sequence length (248 for LongCLIP, 77 for CLIP).
        device: Optional target device.

    Returns:
        Tuple of ``(model, preprocess_transform, source_tag)``.
    """
    if pretrained.lower() == "longclip":
        try:
            logger.info("Loading official LongCLIP weights for %s...", model_name)
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=None
            )
            _expand_context_length(model, context_length)

            weights_path = hf_hub_download(
                repo_id=LONGCLIP_HF_REPO,
                filename=LONGCLIP_HF_FILENAME,
            )
            state_dict = torch.load(weights_path, map_location="cpu")
            missing, _ = model.load_state_dict(state_dict, strict=False)
            logger.info("Loaded LongCLIP weights (missing keys: %d).", len(missing))
            source = "longclip_official"
        except Exception as exc:
            logger.warning(
                "Could not load official LongCLIP weights (%s). "
                "Falling back to OpenAI CLIP with expanded context length %d.",
                exc,
                context_length,
            )
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained="openai"
            )
            _expand_context_length(model, context_length)
            source = "openai_padded"
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        _expand_context_length(model, context_length)
        source = pretrained

    if device is not None:
        model = model.to(device)
        if hasattr(model, "attn_mask") and model.attn_mask is not None:
            model.attn_mask = model.attn_mask.to(device)

    return model, preprocess, source


def tokenize_texts(
    texts: list[str],
    model_name: str = "ViT-L-14",
    context_length: int = 248,
) -> torch.Tensor:
    """Tokenize a list of recipe strings for CLIP or LongCLIP."""
    try:
        return open_clip.tokenize(texts, context_length=context_length)
    except TypeError:
        tokenizer = open_clip.get_tokenizer(model_name)
        return tokenizer(texts)


def freeze_module(module: nn.Module) -> None:
    """Freeze all parameters of a PyTorch module."""
    for param in module.parameters():
        param.requires_grad = False


def unfreeze_last_layers(model: nn.Module, num_layers: int) -> list[nn.Parameter]:
    """Unfreeze the final ``num_layers`` transformer blocks in text & vision encoders."""
    trainable: list[nn.Parameter] = []
    if num_layers <= 0:
        return trainable

    text_transformer = getattr(model, "transformer", None)
    if text_transformer is not None and hasattr(text_transformer, "resblocks"):
        for block in text_transformer.resblocks[-num_layers:]:
            for param in block.parameters():
                param.requires_grad = True
                trainable.append(param)

    visual = getattr(model, "visual", None)
    if visual is not None and hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        for block in visual.transformer.resblocks[-num_layers:]:
            for param in block.parameters():
                param.requires_grad = True
                trainable.append(param)

    return trainable


def _extract_adapter_states(checkpoint: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Extract image and text adapter state dicts from flat ``.pt`` or Lightning ``.ckpt`` files."""
    if "image_adapter" in checkpoint and "text_adapter" in checkpoint:
        return checkpoint["image_adapter"], checkpoint["text_adapter"]

    state_dict = checkpoint.get("state_dict", checkpoint)
    image_state = {
        k.removeprefix("image_adapter."): v
        for k, v in state_dict.items()
        if k.startswith("image_adapter.")
    }
    text_state = {
        k.removeprefix("text_adapter."): v
        for k, v in state_dict.items()
        if k.startswith("text_adapter.")
    }
    if not image_state or not text_state:
        raise KeyError("Checkpoint does not contain image_adapter and text_adapter weights.")
    return image_state, text_state


def load_adapter_checkpoint(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ResidualAdapter, ResidualAdapter, dict[str, Any]]:
    """Load trained image and text adapters, inferring embedding and bottleneck dimensions."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    image_state, text_state = _extract_adapter_states(checkpoint)

    weight = image_state["net.0.weight"]
    bottleneck, dim = int(weight.shape[0]), int(weight.shape[1])

    image_adapter = ResidualAdapter(dim=dim, bottleneck=bottleneck).to(device)
    text_adapter = ResidualAdapter(dim=dim, bottleneck=bottleneck).to(device)
    image_adapter.load_state_dict(image_state)
    text_adapter.load_state_dict(text_state)
    image_adapter.eval()
    text_adapter.eval()
    return image_adapter, text_adapter, checkpoint


def export_app_checkpoint(
    image_adapter: nn.Module,
    text_adapter: nn.Module,
    output_path: str | Path,
    log_temperature: torch.Tensor | None = None,
    epoch: int = -1,
) -> Path:
    """Save adapter weights in the lightweight ``.pt`` format consumed by evaluation & UI."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "image_adapter": image_adapter.state_dict(),
        "text_adapter": text_adapter.state_dict(),
        "epoch": epoch,
    }
    if log_temperature is not None:
        payload["log_temperature"] = log_temperature.detach().cpu()
    torch.save(payload, out)
    return out
