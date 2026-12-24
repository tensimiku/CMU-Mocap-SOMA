#!/usr/bin/env python3
"""SOMA-Native DAMO (SIGGRAPH 2025) + LocalMoCap-style Dual-Head Neural Marker Solver.

Faithfully implements DAMO's Center-Aligned Multi-Head Attention Transformer over arbitrary
unordered 3D marker clouds (<= 64 markers, seq_len=7 frames), extended with:
  1. An explicit outlier/corrupted marker class (23 SOMA body joints + 1 outlier = 24 classes).
  2. An auxiliary joint-query cross-attention SOMA pose head predicting T-pose-relative 6D
     local rotations for all 23 SOMA body joints and Hips offset from median marker center.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SomaDamoConfig:
    n_joints: int = 23
    n_max_markers: int = 64
    seq_len: int = 7
    d_model: int = 160
    d_hidden: int = 192
    n_layers: int = 4
    n_heads: int = 8
    pose_dec_layers: int = 2
    dropout: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChannelLayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class ResConv2DBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int, d_hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(d_in, d_hidden, 1, 1),
            ChannelLayerNorm(d_hidden),
            nn.GELU(),
            nn.Conv2d(d_hidden, d_out, 1, 1),
            ChannelLayerNorm(d_out),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(d_in, d_out, 1, 1), ChannelLayerNorm(d_out))
            if d_in != d_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class ResConv1DBlock(nn.Module):
    def __init__(self, d_in: int, d_out: int, d_hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d_in, d_hidden, 1, 1),
            ChannelLayerNorm(d_hidden),
            nn.GELU(),
            nn.Conv1d(d_hidden, d_out, 1, 1),
            ChannelLayerNorm(d_out),
        )
        self.skip = (
            nn.Sequential(nn.Conv1d(d_in, d_out, 1, 1), ChannelLayerNorm(d_out))
            if d_in != d_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class MultiHeadMarkerAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.q_proj = nn.Conv1d(d_model, d_model, 1)
        self.k_proj = nn.Conv1d(d_model, d_model, 1)
        self.v_proj = nn.Conv1d(d_model, d_model, 1)
        self.merge = nn.Conv1d(d_model, d_model, 1)
        self.post = nn.Sequential(
            nn.Conv1d(2 * d_model, 2 * d_model, 1),
            ChannelLayerNorm(2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(2 * d_model, d_model, 1),
        )
        nn.init.zeros_(self.post[-1].bias)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        score_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        # Inputs: (B, D, M)
        B, _, Mq = q_in.shape
        Mk = k_in.shape[-1]
        q = self.q_proj(q_in).view(B, self.n_heads, self.d_k, Mq).transpose(-2, -1)  # (B, H, Mq, dk)
        k = self.k_proj(k_in).view(B, self.n_heads, self.d_k, Mk).transpose(-2, -1)  # (B, H, Mk, dk)
        v = self.v_proj(v_in).view(B, self.n_heads, self.d_k, Mk).transpose(-2, -1)  # (B, H, Mk, dk)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)  # (B, H, Mq, Mk)
        if score_mask is not None:
            # score_mask: (B, 1, Mq, Mk) bool True=allowed
            scores = scores.masked_fill(~score_mask, -1e4)
        attn = torch.softmax(scores, dim=-1)
        if score_mask is not None:
            attn = attn.masked_fill(~score_mask, 0.0)
        out = torch.matmul(attn, v)  # (B, H, Mq, dk)
        out = out.transpose(-2, -1).contiguous().view(B, -1, Mq)
        out = self.merge(out)
        return self.post(torch.cat([out, q_in], dim=1))


class CenterAlignedAttention(nn.Module):
    """DAMO (SIGGRAPH 2025) center-aligned spatio-temporal attention over marker point clouds."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int, seq_len: int, dropout: float = 0.0):
        super().__init__()
        self.seq_len = seq_len
        self.center_idx = seq_len // 2
        self.layers = nn.ModuleList([
            nn.ModuleList([MultiHeadMarkerAttention(d_model, n_heads, dropout) for _ in range(seq_len)])
            for _ in range(n_layers)
        ])
        self.fusions = nn.ModuleList([nn.Conv2d(seq_len, 1, 1) for _ in range(n_layers - 1)])

    def forward(self, features: torch.Tensor, points_mask: torch.Tensor) -> torch.Tensor:
        # features: (B, D, M, S), points_mask: (B, S, M) bool/float
        mask_b = points_mask.bool()
        center_mask = mask_b[:, self.center_idx]  # (B, M)
        query = features[..., self.center_idx]    # (B, D, M)
        allowed_masks = [
            (center_mask.unsqueeze(2) & mask_b[:, f].unsqueeze(1)).unsqueeze(1)
            for f in range(self.seq_len)
        ]

        aligned = None
        for li, branches in enumerate(self.layers):
            outs = []
            for f, attn in enumerate(branches):
                val = attn(query, features[..., f], features[..., f], allowed_masks[f])
                val = val * center_mask.unsqueeze(1).to(val.dtype)
                outs.append(val)
            aligned = torch.stack(outs, dim=-1)  # (B, D, M, S)
            if li < len(self.fusions):
                # Conv2d expects (B, S, D, M)
                upd = self.fusions[li](aligned.permute(0, 3, 1, 2)).squeeze(1)
                query = (query + F.gelu(upd)) * center_mask.unsqueeze(1).to(query.dtype)
        return aligned  # (B, D, M, S)


class SomaDamo(nn.Module):
    def __init__(self, cfg: SomaDamoConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.seq_len >= 3 and cfg.seq_len % 2 == 1, "seq_len must be odd and >= 3"
        self.center_idx = cfg.seq_len // 2
        self.n_joints = cfg.n_joints

        # Input embedding: (B, 3, M, S) -> (B, d_model, M, S)
        # Also feeds temporal finite-diff velocity (3 + 3 = 6 channels!) for crisp outlier detection!
        self.embedding = nn.Sequential(
            ResConv2DBlock(6, cfg.d_model, cfg.d_hidden),
            nn.GELU(),
        )
        self.attn = CenterAlignedAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            seq_len=cfg.seq_len,
            dropout=cfg.dropout,
        )
        self.post_attn = nn.Sequential(
            nn.Conv2d(cfg.seq_len, 1, 1),
            nn.GELU(),
        )

        # DAMO marker configuration head (+1 outlier class)
        self.joint_feats = nn.Sequential(
            ResConv1DBlock(cfg.d_model, cfg.d_model, cfg.d_hidden),
            nn.GELU(),
            nn.Conv1d(cfg.d_model, cfg.n_joints * 4, 1),
        )
        self.joint_cls_head = nn.Sequential(
            nn.GELU(),
            ResConv1DBlock(cfg.n_joints * 4, cfg.n_joints + 1, cfg.d_hidden * 2),
        )
        self.weight_head = nn.Sequential(
            nn.GELU(),
            ResConv1DBlock(cfg.n_joints + (cfg.n_joints + 1), 3, cfg.d_hidden),
        )
        self.offset_head = nn.Sequential(
            nn.GELU(),
            ResConv1DBlock(cfg.n_joints * 3 + (cfg.n_joints + 1), 9, cfg.d_hidden * 2),
        )

        # Auxiliary LocalMoCap/Holden-style SOMA Pose Head (joint queries cross-attending to center markers)
        self.joint_queries = nn.Parameter(torch.randn(1, cfg.n_joints, cfg.d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_hidden * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pose_decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.pose_dec_layers)
        self.pose_6d_head = nn.Linear(cfg.d_model, 6)
        self.root_rel_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, 3),
        )

    @staticmethod
    def compute_center(points_seq: torch.Tensor, points_mask: torch.Tensor) -> torch.Tensor:
        """Compute per-frame median marker centroid (B, S, 1, 3), robust to outliers."""
        mask_b = points_mask.bool()
        # Use float32 for nanmedian stability under AMP
        pts = points_seq.float().masked_fill(~mask_b.unsqueeze(-1), float("nan"))
        # Compute median per frame across markers
        med = torch.nanmedian(pts, dim=2, keepdim=True).values
        med = torch.nan_to_num(med, nan=0.0)
        return med.to(points_seq.dtype)

    def forward(self, points_seq: torch.Tensor, points_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            points_seq:  (B, S, M, 3) meters, Y-up
            points_mask: (B, S, M) bool or float (1=observed)
        Returns dict with:
            joint_logits: (B, M, 24)  [0..22: SOMA body joints, 23: outlier]
            joint_probs:  (B, M, 23)  softmax over body joints only
            outlier_prob: (B, M)      probability of class 23
            lbs_weights:  (B, M, 3)   top-3 weights (sum to 1)
            offsets:      (B, M, 3, 3) local offsets in top-3 joint frames (meters)
            poses_6d:     (B, 23, 6)  T-pose-relative local rotations
            root_rel_pos: (B, 3)      Hips offset from center-frame median centroid
            center_xyz:   (B, 3)      center-frame median centroid
        """
        mask_b = points_mask.bool()
        pts = points_seq.masked_fill(~mask_b.unsqueeze(-1), 0.0)

        # Translation-invariant per-frame median centering (computed per window center for velocity fidelity)
        frame_meds = self.compute_center(pts, mask_b)  # (B, S, 1, 3)
        center_med = frame_meds[:, self.center_idx : self.center_idx + 1]  # (B, 1, 1, 3)
        centered = (pts - center_med).masked_fill(~mask_b.unsqueeze(-1), 0.0)

        # Compute temporal marker velocity relative to prev frame (masked when either frame missing)
        vel = torch.zeros_like(centered)
        valid_vel = mask_b[:, 1:] & mask_b[:, :-1]
        dv = (centered[:, 1:] - centered[:, :-1]) * 60.0  # m/s at 60 fps (clamped to avoid outlier blowup)
        dv = torch.clamp(dv, -8.0, 8.0) * 0.2
        vel[:, 1:] = dv * valid_vel.unsqueeze(-1).to(centered.dtype)
        vel[:, 0] = vel[:, 1] * mask_b[:, 0].unsqueeze(-1).to(centered.dtype)

        feats_in = torch.cat([centered, vel], dim=-1)  # (B, S, M, 6)
        feats_in = feats_in.permute(0, 3, 2, 1)        # (B, 6, M, S)
        emb = self.embedding(feats_in)                 # (B, D, M, S)

        aligned = self.attn(emb, mask_b)               # (B, D, M, S)
        center_feats = self.post_attn(aligned.permute(0, 3, 1, 2)).squeeze(1)  # (B, D, M)
        cmask = mask_b[:, self.center_idx]             # (B, M)
        cmask_f = cmask.unsqueeze(1).to(center_feats.dtype)
        center_feats = center_feats * cmask_f

        # Marker configuration head (DAMO)
        mf = self.joint_feats(center_feats)            # (B, 23*4, M)
        j_logits = self.joint_cls_head(mf)             # (B, 24, M)
        j_probs_all = torch.softmax(j_logits, dim=1)   # (B, 24, M)
        j_probs_body = torch.softmax(j_logits[:, : self.n_joints], dim=1)

        w_in = torch.cat([mf[:, : self.n_joints], j_probs_all], dim=1)
        lbs_w = torch.softmax(self.weight_head(w_in), dim=1)  # (B, 3, M)

        o_in = torch.cat([mf[:, self.n_joints :], j_probs_all], dim=1)
        offsets = self.offset_head(o_in)               # (B, 9, M)

        j_logits_out = j_logits.permute(0, 2, 1) * cmask.unsqueeze(-1).to(j_logits.dtype)
        j_probs_out = j_probs_body.permute(0, 2, 1) * cmask.unsqueeze(-1).to(j_probs_body.dtype)
        outlier_prob = j_probs_all[:, self.n_joints] * cmask.to(j_probs_all.dtype)
        lbs_w_out = lbs_w.permute(0, 2, 1) * cmask.unsqueeze(-1).to(lbs_w.dtype)
        offsets_out = offsets.permute(0, 2, 1).view(pts.shape[0], pts.shape[2], 3, 3)
        offsets_out = offsets_out * cmask.unsqueeze(-1).unsqueeze(-1).to(offsets.dtype)

        # Auxiliary SOMA Pose Head (joint queries cross-attend to center-frame marker tokens)
        mem = center_feats.transpose(1, 2)             # (B, M, D)
        # Ensure at least one unmasked key per batch row so softmax doesn't NaN
        key_pad = ~cmask
        all_pad = key_pad.all(dim=1)
        if all_pad.any():
            key_pad = key_pad.clone()
            key_pad[all_pad, 0] = False
        q = self.joint_queries.expand(pts.shape[0], -1, -1).to(mem.dtype)
        dec = self.pose_decoder(q, mem, memory_key_padding_mask=key_pad)  # (B, 23, D)
        poses_6d = self.pose_6d_head(dec)              # (B, 23, 6)
        root_rel_pos = self.root_rel_head(dec[:, 0])   # (B, 3) Hips offset from median center

        return {
            "joint_logits": j_logits_out,
            "joint_probs": j_probs_out,
            "outlier_prob": outlier_prob,
            "lbs_weights": lbs_w_out,
            "offsets": offsets_out,
            "poses_6d": poses_6d,
            "root_rel_pos": root_rel_pos,
            "center_xyz": center_med[:, 0, 0],
        }
