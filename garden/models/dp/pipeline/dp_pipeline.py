from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from garden.models.da3.pipeline.network.layers.block import Block


class DPPipeline(nn.Module):
    """
    Delete Point pipeline for point classification.

    Inputs:
        - points: (B, N, 3) padded scene points
        - condition_points: (B, M, 3) fixed-size mesh-sampled points
        - points_pad_mask: (B, N) True=padding
        - condition_pad_mask: (B, M) True=padding (all False when fixed-size)
        - attn_pad_mask: (B, N+M) True=padding (optional)
        - labels: (B, N) with -1 for padding, 1 for main objects, 0 for background
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        depth: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        self.point_embed = nn.Linear(3, embed_dim)
        self.type_embed = nn.Embedding(2, embed_dim)
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    drop=dropout,
                    attn_drop=dropout,
                    qk_norm=False,
                    rope=None,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, 1)

    def _build_attn_pad_mask(self, batch: Dict[str, torch.Tensor], n_points: int, n_cond: int) -> torch.Tensor:
        if "attn_pad_mask" in batch:
            return batch["attn_pad_mask"].to(torch.bool)
        if "points_pad_mask" in batch:
            points_pad_mask = batch["points_pad_mask"].to(torch.bool)
        else:
            points_pad_mask = torch.zeros((batch["points"].shape[0], n_points), dtype=torch.bool, device=batch["points"].device)
        if "condition_pad_mask" in batch:
            cond_pad_mask = batch["condition_pad_mask"].to(torch.bool)
        else:
            cond_pad_mask = torch.zeros((batch["points"].shape[0], n_cond), dtype=torch.bool, device=batch["points"].device)
        return torch.cat([points_pad_mask, cond_pad_mask], dim=1)

    def forward(self, batch: Dict[str, torch.Tensor], is_training: bool = False) -> Tuple[torch.Tensor, Dict, Dict]:
        points = batch["points"]
        condition_points = batch["condition_points"]

        B, N, _ = points.shape
        M = condition_points.shape[1]

        all_points = torch.cat([points, condition_points], dim=1)
        type_ids = torch.cat(
            [
                torch.zeros((B, N), dtype=torch.long, device=points.device),
                torch.ones((B, M), dtype=torch.long, device=points.device),
            ],
            dim=1,
        )

        tokens = self.point_embed(all_points) + self.type_embed(type_ids)

        attn_pad_mask = self._build_attn_pad_mask(batch, N, M)
        # scaled_dot_product_attention: True means keep (attend), False means mask out
        attn_keep_mask = ~attn_pad_mask
        attn_mask = attn_keep_mask[:, None, None, :]
        x = tokens
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        x = self.norm(x)
        logits = self.classifier(x[:, :N, :]).squeeze(-1)

        predictions = {
            "points_logits": logits,
        }

        loss = None
        loss_dict = None
        predictions["probs"] = torch.sigmoid(logits)
        predictions["pred_labels"] = (predictions["probs"] > 0.5).long()

        if is_training:
            raise ValueError("GARDEN exports inference only")
        return None, None, predictions
