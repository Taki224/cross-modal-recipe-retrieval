"""Contrastive and multi-level metric learning losses for cross-modal retrieval."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def infonce_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    log_temp: torch.Tensor,
) -> torch.Tensor:
    """Symmetric CLIP-style InfoNCE contrastive loss (image->text and text->image)."""
    image_embeds = F.normalize(image_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)

    temperature = log_temp.exp().clamp(min=0.01, max=100.0)
    logits = (image_embeds @ text_embeds.T) / temperature
    labels = torch.arange(len(logits), device=logits.device)

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i2t + loss_t2i)


def circle_loss_sim(
    sim: torch.Tensor,
    margin: float = 0.25,
    gamma: float = 80.0,
) -> torch.Tensor:
    """Circle Loss computed directly on an ``N x N`` cosine similarity matrix.

    Diagonal entries are positive pairs; off-diagonal entries are in-batch negatives.
    """
    alpha_p = torch.clamp_min(-sim.diag() + 1.0 + margin, min=0.0).detach()
    alpha_n = torch.clamp_min(sim + margin, min=0.0).detach()

    eye_mask = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
    alpha_n = alpha_n.masked_fill(eye_mask, 0.0)

    logit_n = alpha_n * sim * gamma
    logit_n = logit_n.masked_fill(eye_mask, -1e4)
    logsumexp_n = torch.logsumexp(logit_n, dim=1)

    logit_p = -alpha_p * (sim.diag() - 1.0) * gamma
    return F.softplus(logsumexp_n + logit_p).mean()


def multi_level_circle_loss(
    img_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    aug_img_emb: torch.Tensor,
    aug_txt_emb: torch.Tensor,
    margin: float = 0.25,
    gamma: float = 80.0,
) -> torch.Tensor:
    """Four-level DAR Multi-Level Circle Loss across original and augmented modalities.

    Optimizes:
      1. Original Image <-> Original Text
      2. SAM-Cropped Image <-> LLM Visual Imagination
      3. Original Image <-> LLM Visual Imagination
      4. SAM-Cropped Image <-> Original Text
    """
    img_emb = F.normalize(img_emb, dim=-1)
    txt_emb = F.normalize(txt_emb, dim=-1)
    aug_img_emb = F.normalize(aug_img_emb, dim=-1)
    aug_txt_emb = F.normalize(aug_txt_emb, dim=-1)

    loss_1 = circle_loss_sim(img_emb @ txt_emb.T, margin=margin, gamma=gamma)
    loss_2 = circle_loss_sim(aug_img_emb @ aug_txt_emb.T, margin=margin, gamma=gamma)
    loss_3 = circle_loss_sim(img_emb @ aug_txt_emb.T, margin=margin, gamma=gamma)
    loss_4 = circle_loss_sim(aug_img_emb @ txt_emb.T, margin=margin, gamma=gamma)

    return 0.25 * (loss_1 + loss_2 + loss_3 + loss_4)
