#!/usr/bin/env python3
"""Train SOMA-Native DAMO (SIGGRAPH 2025) + LocalMoCap Dual-Head Neural Marker Solver.

Mixes:
  - Real paired CMU C3D + SOMA windows (60%) with random permutation, occlusion, noise, yaw, & outlier spikes.
  - On-GPU arbitrary synthetic SOMA surface marker windows (40%) with randomized scale_params [0.80, 1.25].

Zero AMASS / SMPL-X dependencies (100% open CMU + NVlabs/SOMA-X Apache-2.0).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from soma_damo_model import SomaDamo, SomaDamoConfig  # noqa: E402
from soma_fk import (  # noqa: E402
    SOMARestSpec,
    axis_angle_to_mat,
    body23_fk_torch,
    build_soma_rest_spec,
    mat_geodesic_angle_torch,
    mat_to_rot6d,
    rot6d_to_mat,
)


class RealPairedWindowDataset(Dataset):
    """In-memory window dataset over real paired CMU C3D + SOMA clips."""

    def __init__(
        self,
        clip_records: list[dict[str, Any]],
        seq_len: int = 7,
        max_markers: int = 64,
        samples_per_epoch: int = 160000,
        augment: bool = True,
        bronze_aug: bool = False,
        stress_bronze: bool = False,
        seed: int = 2026,
    ):
        self.seq_len = seq_len
        self.half = seq_len // 2
        self.max_markers = max_markers
        self.augment = augment
        self.bronze_aug = bronze_aug
        self.stress_bronze = stress_bronze
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.clips: list[dict[str, np.ndarray]] = []
        self.lengths: list[int] = []
        for rec in clip_records:
            with np.load(rec["path"], allow_pickle=False) as d:
                T = int(d["points"].shape[0])
                if T < seq_len:
                    continue
                self.clips.append({
                    "points": d["points"].astype(np.float32),
                    "mask": d["mask"].astype(bool),
                    "gt_inlier_mask": d["gt_inlier_mask"].astype(bool),
                    "top3_joints": d["top3_joints"].astype(np.int64),
                    "lbs_weights": d["lbs_weights"].astype(np.float32),
                    "local_offsets": d["local_offsets"].astype(np.float32),
                    "marker_ok": d["marker_ok"].astype(bool),
                    "poses_b23_aa": d["poses_b23_aa"].astype(np.float32),
                    "transl": d["transl"].astype(np.float32),
                    "scale_params": d["scale_params"].astype(np.float32),
                })
            self.lengths.append(T)

        total_frames = sum(self.lengths)
        self.probs = np.array(self.lengths, dtype=np.float64) / max(total_frames, 1)
        if augment:
            self.n_samples = samples_per_epoch
        else:
            # Deterministic evenly spaced validation windows
            self.val_index: list[tuple[int, int]] = []
            for ci, L in enumerate(self.lengths):
                stride = max(1, L // 32)
                for f in range(0, L, stride):
                    self.val_index.append((ci, f))
            self.n_samples = len(self.val_index)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        if self.augment:
            ci = int(self.rng.choice(len(self.clips), p=self.probs))
            c = self.clips[ci]
            T = self.lengths[ci]
            center = int(self.rng.integers(0, T))
        else:
            ci, center = self.val_index[idx]
            c = self.clips[ci]
            T = self.lengths[ci]

        f_ids = np.clip(np.arange(center - self.half, center + self.half + 1), 0, T - 1)
        pts_raw = c["points"][f_ids].copy()       # (S, M, 3)
        msk_raw = c["mask"][f_ids].copy()         # (S, M)
        inl_c = c["gt_inlier_mask"][center].copy()
        M = pts_raw.shape[1]

        j3_raw = c["top3_joints"].copy()          # (M, 3)
        w3_raw = c["lbs_weights"].copy()          # (M, 3)
        z3_raw = c["local_offsets"].copy()        # (M, 3, 3)
        mok_raw = c["marker_ok"].copy()           # (M,)
        pose_aa = c["poses_b23_aa"][center].copy()  # (23, 3)
        transl = c["transl"][center].copy()       # (3,)
        scale_p = c["scale_params"].copy()        # (60,)

        # Pad to max_markers
        Mp = self.max_markers
        pts = np.zeros((self.seq_len, Mp, 3), dtype=np.float32)
        msk = np.zeros((self.seq_len, Mp), dtype=bool)
        j_cls = np.full((Mp,), 23, dtype=np.int64)  # default unused=23
        j_top3 = np.zeros((Mp, 3), dtype=np.int64)
        w_top3 = np.zeros((Mp, 3), dtype=np.float32)
        z_top3 = np.zeros((Mp, 3, 3), dtype=np.float32)
        lbl_valid = np.zeros((Mp,), dtype=bool)     # True if marker has valid GT label (clean or synthetic outlier)
        is_clean_lbl = np.zeros((Mp,), dtype=bool)  # True for clean LBS regression targets

        # Marker order permutation (critical for layout-agnostic DAMO!)
        perm = self.rng.permutation(M) if self.augment else np.arange(M)
        pts[:, :M] = pts_raw[:, perm]
        msk[:, :M] = msk_raw[:, perm]
        j3_p = j3_raw[perm]
        w3_p = w3_raw[perm]
        z3_p = z3_raw[perm]
        mok_p = mok_raw[perm]
        inl_p = inl_c[perm]

        j_top3[:M] = j3_p
        w_top3[:M] = w3_p
        z_top3[:M] = z3_p
        j_cls[:M] = j3_p[:, 0]

        # Valid GT markers at center frame
        obs_c = msk[self.half, :M]
        clean_ok = obs_c & mok_p & inl_p
        real_out = obs_c & mok_p & (~inl_p)
        j_cls[:M][real_out] = 23
        lbl_valid[:M] = clean_ok | real_out
        is_clean_lbl[:M] = clean_ok

        # Augmentations (both train & deterministic outlier eval on val!)
        rng = self.rng if self.augment else np.random.default_rng(100000 + idx)
        if self.augment:
            # 1. Random marker dropout (0..30% with bronze_aug, else 0..25%)
            drop_max = 0.30 if self.bronze_aug else 0.25
            drop_rate = float(rng.uniform(0.0, drop_max))
            if drop_rate > 0.01:
                drop_m = rng.random(M) < drop_rate
                # 50% drop whole sequence, 50% drop random sub-window
                if rng.random() < 0.5:
                    msk[:, :M][:, drop_m] = False
                else:
                    s0 = int(rng.integers(0, self.seq_len))
                    s1 = int(rng.integers(s0 + 1, self.seq_len + 1))
                    msk[s0:s1, :M][:, drop_m] = False
            # 2. Random Gaussian jitter (0..10mm with bronze_aug, else 0..6mm)
            sigma_max = 0.010 if self.bronze_aug else 0.006
            sigma = float(rng.uniform(0.0, sigma_max))
            if sigma > 0:
                pts[:, :M] += rng.normal(0.0, sigma, size=(self.seq_len, M, 3)).astype(np.float32)

        # 2b. Bronze-failure simulation (multi-frame swaps, smooth drift, far ghost jumps)
        if (self.augment and self.bronze_aug) or self.stress_bronze:
            clean_c = np.where(msk[self.half, :M] & is_clean_lbl[:M])[0]
            if len(clean_c) >= 6:
                max_corrupt = max(1, int(0.35 * len(clean_c)))
                used_out: set[int] = set()
                p_swap = 0.65 if self.stress_bronze else 0.20
                p_drift = 0.70 if self.stress_bronze else 0.25
                p_ghost = 0.50 if self.stress_bronze else 0.15

                # (a) Sustained multi-frame swaps (body marker or nearby 2nd-actor cloud)
                if rng.random() < p_swap and len(clean_c) >= 4:
                    avail = [int(i) for i in clean_c if int(i) not in used_out]
                    k = int(rng.integers(1, min(5, max(2, max_corrupt - len(used_out) + 1))))
                    sel = rng.choice(avail, size=min(k, len(avail)), replace=False) if avail else []
                    for oi in sel:
                        oi = int(oi)
                        span_len = int(rng.integers(2, self.seq_len + 1))
                        s0 = int(rng.integers(max(0, self.half - span_len + 1), min(self.half + 1, self.seq_len - span_len + 1)))
                        s1 = s0 + span_len
                        if rng.random() < 0.30:
                            # Synthetic nearby second-actor point offset by 0.35..1.0m
                            d_vec = rng.normal(size=3).astype(np.float32)
                            dn = float(np.linalg.norm(d_vec))
                            if dn > 1e-6:
                                off_v = (d_vec / dn) * float(rng.uniform(0.35, 1.0))
                                # Keep small coherent drift across span
                                pts[s0:s1, oi] = pts[s0:s1, oi] + off_v[None] + rng.normal(0.0, 0.015, size=(span_len, 3)).astype(np.float32)
                        else:
                            others = [int(c_i) for c_i in clean_c if int(c_i) != oi]
                            other = int(rng.choice(others))
                            pts[s0:s1, oi] = pts[s0:s1, other] + rng.normal(0.0, 0.015, size=(span_len, 3)).astype(np.float32)
                        j_cls[oi] = 23
                        is_clean_lbl[oi] = False
                        lbl_valid[oi] = True
                        used_out.add(oi)

                # (b) Multi-frame marker drift / sliding (smooth linear ramp + random walk)
                if rng.random() < p_drift and len(used_out) < max_corrupt:
                    avail = [int(i) for i in clean_c if int(i) not in used_out]
                    k = int(rng.integers(1, min(6, max(2, max_corrupt - len(used_out) + 1))))
                    sel = rng.choice(avail, size=min(k, len(avail)), replace=False) if avail else []
                    t_idx = np.arange(self.seq_len, dtype=np.float32)
                    # Ramp peaking at/near center frame
                    for oi in sel:
                        oi = int(oi)
                        d_vec = rng.normal(size=3).astype(np.float32)
                        dn = float(np.linalg.norm(d_vec))
                        if dn > 1e-6:
                            mag = float(rng.uniform(0.06, 0.35))
                            # Linear ramp reaching mag at center (or sustained plateau)
                            ramp = np.clip((t_idx + 1.0) / float(self.half + 1.0), 0.2, 1.5)[:, None]
                            rw = np.cumsum(rng.normal(0.0, 0.008, size=(self.seq_len, 3)).astype(np.float32), axis=0)
                            rw -= rw[self.half : self.half + 1]
                            pts[:, oi] += (d_vec / dn)[None] * mag * ramp + rw
                            j_cls[oi] = 23
                            is_clean_lbl[oi] = False
                            lbl_valid[oi] = True
                            used_out.add(oi)

                # (c) Ghost / far teleport markers (0.40..2.20m for 1..seq_len frames incl. center)
                if rng.random() < p_ghost and len(used_out) < max_corrupt:
                    avail = [int(i) for i in clean_c if int(i) not in used_out]
                    k = int(rng.integers(1, min(4, max(2, max_corrupt - len(used_out) + 1))))
                    sel = rng.choice(avail, size=min(k, len(avail)), replace=False) if avail else []
                    for oi in sel:
                        oi = int(oi)
                        span_len = int(rng.integers(1, self.seq_len + 1))
                        s0 = int(rng.integers(max(0, self.half - span_len + 1), min(self.half + 1, self.seq_len - span_len + 1)))
                        s1 = s0 + span_len
                        d_vec = rng.normal(size=3).astype(np.float32)
                        dn = float(np.linalg.norm(d_vec))
                        if dn > 1e-6:
                            mag = float(rng.uniform(0.40, 2.20))
                            pts[s0:s1, oi] += ((d_vec / dn) * mag)[None]
                            j_cls[oi] = 23
                            is_clean_lbl[oi] = False
                            lbl_valid[oi] = True
                            used_out.add(oi)

        # 3. Synthetic single-frame outlier spikes / swaps (labeled as class 23 = outlier!)
        corrupt_prob = float(rng.uniform(0.0, 0.08 if self.bronze_aug else 0.10)) if self.augment else (0.0 if self.stress_bronze else 0.05)
        obs_c_now = msk[self.half, :M] & is_clean_lbl[:M]
        n_corrupt_cand = np.where(obs_c_now)[0]
        if len(n_corrupt_cand) >= 4 and corrupt_prob > 0.0:
            sel_out = rng.random(len(n_corrupt_cand)) < corrupt_prob
            out_ids = n_corrupt_cand[sel_out]
            if len(out_ids) > 0:
                # 70% random jump 0.08..0.40m, 30% swap with another random marker at center frame
                for oi in out_ids:
                    if rng.random() < 0.7 or len(n_corrupt_cand) < 2:
                        d = rng.normal(size=3).astype(np.float32)
                        dn = float(np.linalg.norm(d))
                        if dn > 1e-6:
                            mag = float(rng.uniform(0.08, 0.40))
                            pts[self.half, oi] += (d / dn) * mag
                    else:
                        other = int(rng.choice(n_corrupt_cand))
                        if other != oi:
                            pts[self.half, oi] = pts[self.half, other] + rng.normal(0.0, 0.02, size=3).astype(np.float32)
                    j_cls[oi] = 23
                    is_clean_lbl[oi] = False
                    lbl_valid[oi] = True

        # Recompute obs_c masking for invalid slots
        lbl_valid[:M] &= msk[self.half, :M]
        is_clean_lbl[:M] &= msk[self.half, :M]
        pts = np.where(msk[..., None], pts, 0.0)

        return {
            "points": pts,                    # (S, Mp, 3)
            "mask": msk.astype(np.float32),   # (S, Mp)
            "j_cls": j_cls,                   # (Mp,)
            "j_top3": j_top3,                 # (Mp, 3)
            "w_top3": w_top3,                 # (Mp, 3)
            "z_top3": z_top3,                 # (Mp, 3, 3)
            "lbl_valid": lbl_valid.astype(np.float32),
            "is_clean_lbl": is_clean_lbl.astype(np.float32),
            "pose_aa": pose_aa,               # (23, 3)
            "transl": transl,                 # (3,)
            "scale_params": scale_p,          # (60,)
        }


def build_soma_surface_template(
    spec: SOMARestSpec,
    device: str,
    lod: str = "low",
) -> dict[str, torch.Tensor]:
    """Extract SOMA mesh triangles (default lod='low': 4,505 verts, 9,006 tris) for barycentric GPU markers.

    Precomputes both:
      - `prob_area`: pure triangle-area-weighted sampling for arbitrary marker cloud generalization.
      - `prob_vicon`: triangle-area sampling reweighted per body region to match CMU Vicon-41 density
        (avoiding head/hand/toe vertex-density clustering).
    """
    from soma import SOMALayer

    layer = SOMALayer(identity_model_type="soma", device="cpu", lod=lod, correctives_model_path=None)
    with torch.no_grad():
        layer.prepare_identity(torch.zeros(1, int(spec.n_id), device="cpu"))
        out0 = layer.pose(
            poses=torch.zeros(1, 77, 3, device="cpu"),
            transl=torch.zeros(1, 3, device="cpu"),
            apply_correctives=False,
        )
    v0 = out0["vertices"][0].detach().cpu().numpy().astype(np.float32)  # (V, 3) meters, Hips at (0,0,0)
    faces_raw = layer.faces
    faces = (
        faces_raw.detach().cpu().numpy().astype(np.int64)
        if isinstance(faces_raw, torch.Tensor)
        else np.asarray(faces_raw, dtype=np.int64)
    )  # (F, 3)

    # Fold internal skinning weights -> public 78 -> Body 23
    pv = layer.public_rig_view()
    sw = pv.skinning_weights
    if isinstance(sw, torch.Tensor):
        sw = sw.detach().cpu().numpy().astype(np.float32)
    else:
        sw = np.asarray(sw, dtype=np.float32)  # (V, 78)
    pub_parents = spec.public_parents
    pub_to_b23 = spec.pub_to_body23
    fold_map = np.zeros(78, dtype=np.int64)
    for pi in range(78):
        cur = pi
        while cur not in pub_to_b23 and cur > 0:
            cur = pub_parents[cur]
        fold_map[pi] = pub_to_b23.get(cur, 0)
    sw_b23 = np.zeros((sw.shape[0], 23), dtype=np.float32)
    for pi in range(78):
        sw_b23[:, fold_map[pi]] += sw[:, pi]
    # Normalize rows just in case
    sw_b23 /= np.maximum(sw_b23.sum(axis=1, keepdims=True), 1e-6)

    # Triangle areas and primary body-23 joint per triangle
    e1 = v0[faces[:, 1]] - v0[faces[:, 0]]
    e2 = v0[faces[:, 2]] - v0[faces[:, 0]]
    tri_area = (0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)).astype(np.float64)
    tri_area = np.maximum(tri_area, 1e-12)
    tri_sw = sw_b23[faces].mean(axis=1)  # (F, 23)
    tri_j0 = np.argmax(tri_sw, axis=1)   # (F,)

    prob_area = (tri_area / tri_area.sum()).astype(np.float32)

    region_targets = [
        ([4, 5, 6], 0.12),              # Head + Neck
        ([0, 1, 2, 3], 0.20),           # Torso (Hips..Chest)
        ([7, 8, 9, 11, 12, 13], 0.20),  # Arms (Shoulder..ForeArm)
        ([10, 14], 0.15),               # Hands
        ([15, 16, 19, 20], 0.14),       # Legs (Leg..Shin)
        ([17, 21], 0.11),               # Feet
        ([18, 22], 0.08),               # Toes
    ]
    prob_vicon = np.zeros(len(faces), dtype=np.float64)
    for jids, target_p in region_targets:
        m = np.isin(tri_j0, jids)
        if np.any(m):
            reg_a = tri_area[m].sum()
            prob_vicon[m] = (tri_area[m] / max(reg_a, 1e-12)) * target_p
    prob_vicon = (prob_vicon / max(prob_vicon.sum(), 1e-12)).astype(np.float32)

    rest_p = spec.body23_rest_world_m.detach().cpu().float()    # (23, 3)
    rest_R = spec.body23_rest_world_rot.detach().cpu().float()  # (23, 3, 3)

    del layer
    return {
        "lod": lod,
        "v0": torch.from_numpy(v0).to(device),                 # (V, 3)
        "faces": torch.from_numpy(faces).to(device),           # (F, 3)
        "sw_b23": torch.from_numpy(sw_b23).to(device),         # (V, 23)
        "prob_area": torch.from_numpy(prob_area).to(device),   # (F,)
        "prob_vicon": torch.from_numpy(prob_vicon).to(device), # (F,)
        "rest_p": rest_p.to(device),                           # (23, 3)
        "rest_R": rest_R.to(device),                           # (23, 3, 3)
    }


def make_synthetic_batch_on_gpu(
    batch_poses_aa: torch.Tensor,
    batch_transl: torch.Tensor,
    synth_tpl: dict[str, torch.Tensor],
    spec: SOMARestSpec,
    seq_len: int = 7,
    max_markers: int = 64,
    bronze_aug: bool = False,
    vicon_region_mix: float = 0.5,
    rng_device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Generate continuous barycentric SOMA surface marker clouds with random scale_params on GPU.

    Mixes triangle-area-weighted sampling (`1 - vicon_region_mix`) with Vicon-41 region-balanced
    sampling (`vicon_region_mix`). Accepts either center-frame poses `(B, 23, 3)` / `(B, 3)`
    OR real consecutive 60 fps trajectories `(B, S, 23, 3)` / `(B, S, 3)` (e.g. Kimodo-SOMA).
    """
    B = batch_poses_aa.shape[0]
    dev = batch_poses_aa.device
    half = seq_len // 2

    # Sample randomized scale_params [0.80, 1.25] for body/foot segments
    sp = torch.ones(B, len(spec.scale_param_names), device=dev)
    for si in spec.body_scale_indices:
        sp[:, si] = torch.empty(B, device=dev).uniform_(0.80, 1.25)

    if batch_poses_aa.ndim == 4:
        aa_seq = batch_poses_aa
        tr_seq = batch_transl
        center_pose_aa = aa_seq[:, half]
        center_transl = tr_seq[:, half]
    else:
        # Small synthetic motion perturbation across the S-frame window (linear angular vel + root vel)
        w_vel = torch.randn(B, 23, 3, device=dev) * 0.025  # ~1.4 deg/frame @60fps
        v_root = torch.randn(B, 3, device=dev) * 0.015     # ~0.9 m/s
        t_rel = (torch.arange(seq_len, device=dev, dtype=torch.float32) - half)  # (S,)
        aa_seq = batch_poses_aa.unsqueeze(1) + t_rel.view(1, seq_len, 1, 1) * w_vel.unsqueeze(1)  # (B, S, 23, 3)
        tr_seq = batch_transl.unsqueeze(1) + t_rel.view(1, seq_len, 1) * v_root.unsqueeze(1)      # (B, S, 3)
        center_pose_aa = batch_poses_aa
        center_transl = batch_transl

    # Pick M_sel=44 continuous barycentric surface markers per batch item
    M_sel = 44
    B_vic = int(round(B * float(np.clip(vicon_region_mix, 0.0, 1.0))))
    B_area = B - B_vic
    tri_parts: list[torch.Tensor] = []
    if B_vic > 0:
        tri_parts.append(torch.multinomial(synth_tpl["prob_vicon"], B_vic * M_sel, replacement=True).view(B_vic, M_sel))
    if B_area > 0:
        tri_parts.append(torch.multinomial(synth_tpl["prob_area"], B_area * M_sel, replacement=True).view(B_area, M_sel))
    tri_ids = torch.cat(tri_parts, dim=0)  # (B, M_sel)

    r1 = torch.rand(B, M_sel, device=dev)
    r2 = torch.rand(B, M_sel, device=dev)
    s1 = torch.sqrt(r1)
    bary = torch.stack([1.0 - s1, s1 * (1.0 - r2), s1 * r2], dim=-1)  # (B, M_sel, 3)

    f_verts = synth_tpl["faces"][tri_ids]  # (B, M_sel, 3)
    p_tri = synth_tpl["v0"][f_verts]       # (B, M_sel, 3, 3)
    sw_tri = synth_tpl["sw_b23"][f_verts]  # (B, M_sel, 3, 23)
    p0 = torch.sum(bary.unsqueeze(-1) * p_tri, dim=2)    # (B, M_sel, 3)
    sw_pt = torch.sum(bary.unsqueeze(-1) * sw_tri, dim=2)  # (B, M_sel, 23)

    top_w, j3 = torch.topk(sw_pt, k=3, dim=-1)  # (B, M_sel, 3)
    w3 = top_w / torch.clamp(top_w.sum(dim=-1, keepdim=True), min=1e-6)
    rest_p_m = synth_tpl["rest_p"][j3]  # (B, M_sel, 3, 3)
    rest_R_m = synth_tpl["rest_R"][j3]  # (B, M_sel, 3, 3, 3)
    # Local offset in rest world pose: rest_R[j]^T @ (p0 - rest_p[j])
    z3 = torch.einsum("bmcji,bmcj->bmci", rest_R_m, p0.unsqueeze(2) - rest_p_m)
    # Random skin offset noise (simulating reflective marker radius 0.5..2.0 cm)
    z3 = z3 + torch.randn_like(z3) * 0.008

    # Compute FK across all S frames (vectorized B*S)
    R_seq = axis_angle_to_mat(aa_seq)  # (B, S, 23, 3, 3)
    sp_seq = sp.unsqueeze(1).expand(B, seq_len, -1)
    world_R, world_p, _ = body23_fk_torch(R_seq, tr_seq, spec, scale_params=sp_seq)  # (B, S, 23, ...)

    # LBS marker positions: (B, S, M_sel, 3)
    j3_exp = j3.unsqueeze(1).expand(B, seq_len, M_sel, 3).reshape(B, seq_len, M_sel * 3)
    idx_R = j3_exp.unsqueeze(-1).unsqueeze(-1).expand(B, seq_len, M_sel * 3, 3, 3)
    idx_p = j3_exp.unsqueeze(-1).expand(B, seq_len, M_sel * 3, 3)
    R_m = torch.gather(world_R, 2, idx_R).view(B, seq_len, M_sel, 3, 3, 3)
    p_m = torch.gather(world_p, 2, idx_p).view(B, seq_len, M_sel, 3, 3)
    z_m = z3.unsqueeze(1).expand(B, seq_len, M_sel, 3, 3)
    pts_sub = torch.sum(w3.unsqueeze(1).unsqueeze(-1) * (torch.einsum("nsmcij,nsmcj->nsmci", R_m, z_m) + p_m), dim=3)
    noise_sigma = 0.006 if bronze_aug else 0.003
    pts_sub = pts_sub + torch.randn_like(pts_sub) * noise_sigma

    # Pad to max_markers
    pts = torch.zeros(B, seq_len, max_markers, 3, device=dev)
    msk = torch.zeros(B, seq_len, max_markers, device=dev)
    j_cls = torch.full((B, max_markers), 23, dtype=torch.long, device=dev)
    j_top3 = torch.zeros(B, max_markers, 3, dtype=torch.long, device=dev)
    w_top3 = torch.zeros(B, max_markers, 3, device=dev)
    z_top3 = torch.zeros(B, max_markers, 3, 3, device=dev)
    lbl_valid = torch.zeros(B, max_markers, device=dev)
    is_clean_lbl = torch.zeros(B, max_markers, device=dev)

    pts[:, :, :M_sel] = pts_sub
    drop_prob = 0.18 if bronze_aug else 0.12
    keep_m = (torch.rand(B, M_sel, device=dev) > drop_prob).float()
    msk[:, :, :M_sel] = keep_m.unsqueeze(1).expand(B, seq_len, M_sel)
    j_top3[:, :M_sel] = j3
    w_top3[:, :M_sel] = w3
    z_top3[:, :M_sel] = z3
    j_cls[:, :M_sel] = j3[:, :, 0]
    lbl_valid[:, :M_sel] = keep_m
    is_clean_lbl[:, :M_sel] = keep_m

    # Bronze-like multi-frame drift / ghost / swap on synthetic stream (10% of markers max)
    if bronze_aug:
        syn_bad = (torch.rand(B, M_sel, device=dev) < 0.06) & (keep_m > 0.5)
        if syn_bad.any():
            rand_dir = F.normalize(torch.randn(B, M_sel, 3, device=dev), dim=-1)
            rand_mag = torch.empty(B, M_sel, 1, device=dev).uniform_(0.12, 1.40)
            off = (rand_dir * rand_mag).unsqueeze(1).expand(B, seq_len, M_sel, 3)
            pts[:, :, :M_sel] = torch.where(syn_bad.unsqueeze(1).unsqueeze(-1), pts[:, :, :M_sel] + off, pts[:, :, :M_sel])
            j_cls[:, :M_sel] = torch.where(syn_bad, torch.full_like(j_cls[:, :M_sel], 23), j_cls[:, :M_sel])
            is_clean_lbl[:, :M_sel] = torch.where(syn_bad, torch.zeros_like(is_clean_lbl[:, :M_sel]), is_clean_lbl[:, :M_sel])

    # Random 6% synthetic outlier spikes on center frame
    out_mask = (torch.rand(B, M_sel, device=dev) < 0.06) & (keep_m > 0.5) & (is_clean_lbl[:, :M_sel] > 0.5)
    if out_mask.any():
        rand_dir = F.normalize(torch.randn(B, M_sel, 3, device=dev), dim=-1)
        rand_mag = torch.empty(B, M_sel, 1, device=dev).uniform_(0.08, 0.40)
        pts[:, half, :M_sel] = torch.where(out_mask.unsqueeze(-1), pts[:, half, :M_sel] + rand_dir * rand_mag, pts[:, half, :M_sel])
        j_cls[:, :M_sel] = torch.where(out_mask, torch.full_like(j_cls[:, :M_sel], 23), j_cls[:, :M_sel])
        is_clean_lbl[:, :M_sel] = torch.where(out_mask, torch.zeros_like(is_clean_lbl[:, :M_sel]), is_clean_lbl[:, :M_sel])

    pts = pts * msk.unsqueeze(-1)
    return {
        "points": pts,
        "mask": msk,
        "j_cls": j_cls,
        "j_top3": j_top3,
        "w_top3": w_top3,
        "z_top3": z_top3,
        "lbl_valid": lbl_valid,
        "is_clean_lbl": is_clean_lbl,
        "pose_aa": center_pose_aa,
        "transl": center_transl,
        "scale_params": sp,
    }


class KimodoPosePool:
    """Fast GPU-ready sampler over 60 fps Kimodo-SOMA (SprongMotion-100K) Body-23 trajectories."""

    def __init__(self, cache_path: str | Path, seq_len: int = 7, device: torch.device | str = "cuda:0"):
        with np.load(str(cache_path), allow_pickle=False) as d:
            poses = d["poses_b23_aa"].astype(np.float32)  # (N_total, 23, 3)
            transl = d["transl"].astype(np.float32)       # (N_total, 3)
            offsets = d["clip_offsets"].astype(np.int64)  # (C+1,)
        self.seq_len = seq_len
        self.device = torch.device(device)

        # Build list of valid clip start/end indices with length >= seq_len
        starts = []
        lengths = []
        for ci in range(len(offsets) - 1):
            s, e = int(offsets[ci]), int(offsets[ci + 1])
            if e - s >= seq_len:
                starts.append(s)
                lengths.append(e - s - seq_len + 1)
        self.starts = torch.tensor(starts, dtype=torch.long, device=self.device)
        self.lengths = torch.tensor(lengths, dtype=torch.long, device=self.device)
        self.probs = self.lengths.float() / self.lengths.float().sum().clamp(min=1.0)
        self.poses = torch.from_numpy(poses).to(self.device)
        self.transl = torch.from_numpy(transl).to(self.device)
        self.t_offs = torch.arange(seq_len, dtype=torch.long, device=self.device)
        print(
            f"Loaded KimodoPosePool: {len(starts):,} clips, {poses.shape[0]:,} 60fps frames on {self.device}",
            flush=True,
        )

    @torch.no_grad()
    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        c_idx = torch.multinomial(self.probs, batch_size, replacement=True)
        lens = self.lengths[c_idx].float()
        rel = (torch.rand(batch_size, device=self.device) * lens).long().clamp(max=self.lengths[c_idx] - 1)
        f0 = self.starts[c_idx] + rel  # (B,)
        idx = f0.unsqueeze(1) + self.t_offs.unsqueeze(0)  # (B, S)
        return self.poses[idx], self.transl[idx]


def _random_so3_batch(B: int, gen: torch.Generator | None, device: torch.device) -> torch.Tensor:
    """Uniform random SO(3) rotation matrices (B, 3, 3) via random unit quaternions."""
    u1 = torch.rand(B, generator=gen, device=device)
    u2 = torch.rand(B, generator=gen, device=device) * (2.0 * math.pi)
    u3 = torch.rand(B, generator=gen, device=device) * (2.0 * math.pi)
    q0 = torch.sqrt(torch.clamp(1.0 - u1, min=0.0)) * torch.sin(u2)
    q1 = torch.sqrt(torch.clamp(1.0 - u1, min=0.0)) * torch.cos(u2)
    q2 = torch.sqrt(torch.clamp(u1, min=0.0)) * torch.sin(u3)
    q3 = torch.sqrt(torch.clamp(u1, min=0.0)) * torch.cos(u3)
    # (w, x, y, z) = (q0, q1, q2, q3)
    xx, yy, zz = q1 * q1, q2 * q2, q3 * q3
    xy, xz, yz = q1 * q2, q1 * q3, q2 * q3
    wx, wy, wz = q0 * q1, q0 * q2, q0 * q3
    return torch.stack([
        torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1),
        torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1),
        torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1),
    ], dim=-2)


def random_orientation_augment_batch(
    batch: dict[str, torch.Tensor],
    spec: SOMARestSpec,
    tilt_prob: float = 0.25,
    so3_prob: float = 0.08,
    deterministic_seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Apply Y-yaw [-pi, pi] plus optional non-upright pitch/roll tilt (±95°) and uniform SO(3)."""
    B = batch["points"].shape[0]
    dev = batch["points"].device
    gen = None
    if deterministic_seed is not None:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(deterministic_seed))

    theta = torch.rand(B, generator=gen, device=dev) * (2.0 * math.pi) - math.pi
    c, s = torch.cos(theta), torch.sin(theta)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    R_aug = torch.stack([
        torch.stack([c, z, s], dim=-1),
        torch.stack([z, o, z], dim=-1),
        torch.stack([-s, z, c], dim=-1),
    ], dim=-2)  # (B, 3, 3)

    if tilt_prob > 0.0:
        do_tilt = torch.rand(B, generator=gen, device=dev) < tilt_prob
        if do_tilt.any():
            rx = torch.rand(B, generator=gen, device=dev) * 3.30 - 1.65  # [-95, +95] deg
            rz = torch.rand(B, generator=gen, device=dev) * 3.30 - 1.65
            cx, sx = torch.cos(rx), torch.sin(rx)
            cz, sz = torch.cos(rz), torch.sin(rz)
            Rx = torch.stack([
                torch.stack([o, z, z], dim=-1),
                torch.stack([z, cx, -sx], dim=-1),
                torch.stack([z, sx, cx], dim=-1),
            ], dim=-2)
            Rz = torch.stack([
                torch.stack([cz, -sz, z], dim=-1),
                torch.stack([sz, cz, z], dim=-1),
                torch.stack([z, z, o], dim=-1),
            ], dim=-2)
            R_tilt = torch.matmul(torch.matmul(Rx, Rz), R_aug)
            R_aug = torch.where(do_tilt.view(B, 1, 1), R_tilt, R_aug)

    if so3_prob > 0.0:
        do_so3 = torch.rand(B, generator=gen, device=dev) < so3_prob
        if do_so3.any():
            R_rand = _random_so3_batch(B, gen, dev)
            R_aug = torch.where(do_so3.view(B, 1, 1), R_rand, R_aug)

    pts = torch.einsum("bij,bsmj->bsmi", R_aug, batch["points"])
    tr = torch.einsum("bij,bj->bi", R_aug, batch["transl"])
    R_gt = axis_angle_to_mat(batch["pose_aa"])
    R_gt_new = R_gt.clone()
    R_gt_new[:, 0] = torch.matmul(R_aug, R_gt[:, 0])

    out = dict(batch)
    out["points"] = pts * batch["mask"].unsqueeze(-1)
    out["transl"] = tr
    out["R_gt"] = R_gt_new
    return out


def random_yaw_augment_batch(batch: dict[str, torch.Tensor], spec: SOMARestSpec) -> dict[str, torch.Tensor]:
    """Apply random Y-axis yaw rotation [-pi, pi] to points, Hips rotation, and root transl."""
    return random_orientation_augment_batch(batch, spec, tilt_prob=0.0, so3_prob=0.0)


def compute_losses(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    spec: SOMARestSpec,
) -> tuple[torch.Tensor, dict[str, float]]:
    lbl_valid = batch["lbl_valid"]        # (B, M)
    is_clean = batch["is_clean_lbl"]      # (B, M)
    denom_v = torch.clamp(lbl_valid.sum(), min=1.0)
    denom_c = torch.clamp(is_clean.sum(), min=1.0)

    # 1. Classification loss (23 joints + 1 outlier class, upweight outlier 2.5x for crisp recall)
    cw = torch.ones(24, device=pred["joint_logits"].device)
    cw[23] = 2.5
    ce = F.cross_entropy(
        pred["joint_logits"].reshape(-1, 24),
        batch["j_cls"].reshape(-1),
        weight=cw,
        reduction="none",
    ).view_as(lbl_valid)
    loss_cls = (ce * lbl_valid).sum() / denom_v

    # 2. LBS weights & local offsets regression (clean observed markers only)
    loss_w = (torch.abs(pred["lbs_weights"] - batch["w_top3"]).sum(dim=-1) * is_clean).sum() / denom_c
    # Match offsets weighted by gt lbs_weights
    w_gt_exp = batch["w_top3"].unsqueeze(-1)  # (B, M, 3, 1)
    off_err = F.smooth_l1_loss(pred["offsets"] * w_gt_exp, batch["z_top3"] * w_gt_exp, beta=0.02, reduction="none").sum(dim=(-1, -2))
    loss_off = (off_err * is_clean).sum() / denom_c

    # 3. Auxiliary SOMA Pose Head loss (6D + geodesic + FK joint positions + root offset)
    R_gt = batch["R_gt"]  # (B, 23, 3, 3)
    gt_6d = mat_to_rot6d(R_gt)
    loss_6d = F.l1_loss(pred["poses_6d"], gt_6d)

    R_pred = rot6d_to_mat(pred["poses_6d"].float())
    geo_err = mat_geodesic_angle_torch(R_pred, R_gt.float())  # (B, 23) rad
    loss_geo = geo_err.mean()

    gt_root_rel = batch["transl"] - pred["center_xyz"]
    loss_root = F.smooth_l1_loss(pred["root_rel_pos"], gt_root_rel, beta=0.05)

    # Differentiable Body-23 FK joint position supervision
    pred_tr = pred["center_xyz"] + pred["root_rel_pos"].float()
    _, jp_pred, _ = body23_fk_torch(R_pred, pred_tr, spec, scale_params=batch["scale_params"].float())
    _, jp_gt, _ = body23_fk_torch(R_gt.float(), batch["transl"].float(), spec, scale_params=batch["scale_params"].float())
    loss_fk = F.smooth_l1_loss(jp_pred, jp_gt, beta=0.03)

    # Total weighted training loss (no LBS marker reprojection term)
    loss = (
        1.5 * loss_cls
        + 2.0 * loss_w
        + 12.0 * loss_off
        + 6.0 * loss_6d
        + 2.0 * loss_geo
        + 8.0 * loss_root
        + 15.0 * loss_fk
    )
    metrics = {
        "loss": float(loss.item()),
        "cls": float(loss_cls.item()),
        "w": float(loss_w.item()),
        "off": float(loss_off.item()),
        "rot_deg": float(torch.rad2deg(geo_err).mean().item()),
        "fk_mm": float((jp_pred - jp_gt).norm(dim=-1).mean().item() * 1000.0),
    }
    return loss, metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    spec: SOMARestSpec,
    device: torch.device,
    stress_tilt: bool = False,
) -> dict[str, float]:
    model.eval()
    cls_ok = 0
    cls_tot = 0
    tp = fp = fn = 0
    rot_sum = 0.0
    fk_sum = 0.0
    n_batches = 0

    for bi, b_cpu in enumerate(val_loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in b_cpu.items()}
        if stress_tilt:
            batch = random_orientation_augment_batch(
                batch, spec, tilt_prob=0.50, so3_prob=0.15, deterministic_seed=77000 + bi,
            )
        else:
            batch["R_gt"] = axis_angle_to_mat(batch["pose_aa"])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred = model(batch["points"], batch["mask"])

        pred_cls = pred["joint_logits"].argmax(dim=-1)
        gt_cls = batch["j_cls"]
        valid = batch["lbl_valid"] > 0.5
        clean = batch["is_clean_lbl"] > 0.5
        cls_ok += int(((pred_cls == gt_cls) & clean).sum().item())
        cls_tot += int(clean.sum().item())

        p_out = (pred_cls == 23) & valid
        g_out = (gt_cls == 23) & valid
        tp += int((p_out & g_out).sum().item())
        fp += int((p_out & ~g_out).sum().item())
        fn += int((~p_out & g_out).sum().item())

        R_pred = rot6d_to_mat(pred["poses_6d"].float())
        geo = mat_geodesic_angle_torch(R_pred, batch["R_gt"].float())
        rot_sum += float(torch.rad2deg(geo).mean().item())

        pred_tr = pred["center_xyz"].float() + pred["root_rel_pos"].float()
        _, jp_pred, _ = body23_fk_torch(R_pred, pred_tr, spec, scale_params=batch["scale_params"].float())
        _, jp_gt, _ = body23_fk_torch(batch["R_gt"].float(), batch["transl"].float(), spec, scale_params=batch["scale_params"].float())
        fk_sum += float(((jp_pred - jp_pred[:, :1]) - (jp_gt - jp_gt[:, :1])).norm(dim=-1).mean().item() * 1000.0)
        n_batches += 1

    joint_acc = cls_ok / max(cls_tot, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return {
        "val_joint_acc": round(joint_acc, 4),
        "val_outlier_f1": round(f1, 4),
        "val_outlier_prec": round(prec, 4),
        "val_outlier_rec": round(rec, 4),
        "val_pose_deg": round(rot_sum / max(n_batches, 1), 3),
        "val_mpjpe_mm": round(fk_sum / max(n_batches, 1), 2),
    }


REPO_ROOT = Path(__file__).resolve().parent.parent


def _seed_dataloader_worker(worker_id: int) -> None:
    wi = torch.utils.data.get_worker_info()
    if wi is not None and hasattr(wi.dataset, "seed"):
        base_seed = int(wi.dataset.seed)
        wi.dataset.rng = np.random.default_rng(base_seed + 1009 * (worker_id + 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(REPO_ROOT / "data/soma_damo_store/manifest.json"))
    ap.add_argument("--gold-manifest", default="")
    ap.add_argument("--val-subjects", default="")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "checkpoints"))
    ap.add_argument("--save-name", default="soma_damo_v5_best.pt")
    ap.add_argument("--synth-lod", default="low", choices=["xlo", "low", "mid"])
    ap.add_argument("--vicon-region-mix", type=float, default=0.5)
    ap.add_argument("--kimodo-cache", default="")
    ap.add_argument("--kimodo-frac", type=float, default=0.80)
    ap.add_argument("--bronze-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--samples-per-epoch", type=int, default=160000)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--synth-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.val_subjects.strip():
        vs_set = {s.strip() for s in args.val_subjects.split(",") if s.strip()}
        val_clusters = {c["cluster"] for c in manifest["clips"] if c["subject"] in vs_set or c["subject"].lstrip("0") in vs_set}
        train_recs = [c for c in manifest["clips"] if c["cluster"] not in val_clusters]
        val_recs = [c for c in manifest["clips"] if c["cluster"] in val_clusters]
        print(f"Override val split via --val-subjects={sorted(vs_set)}: val_clusters={len(val_clusters)}, train={len(train_recs)}, val={len(val_recs)}", flush=True)
    else:
        train_recs = [c for c in manifest["clips"] if c["split"] == "train"]
        val_recs = [c for c in manifest["clips"] if c["split"] == "val"]
    if args.gold_manifest:
        rel_m = json.loads(Path(args.gold_manifest).read_text(encoding="utf-8"))
        rel_map = {r["clip_id"]: r for r in rel_m["clips"]}
        before = len(train_recs)
        filtered = []
        n_existing_gold_c3d = 0
        n_new_56789_gold_c3d = 0
        for c in train_recs:
            r = rel_map.get(c["clip_id"])
            if not r or r.get("quality_tier") != "gold":
                continue
            m_rmse = r.get("marker_rmse_inlier_mm")
            if m_rmse is not None:
                if m_rmse <= 30.0:
                    filtered.append(c)
                    n_existing_gold_c3d += 1
            else:
                # Newly C3D-covered clip (was AMC-only Gold in gold_manifest, e.g., allc3d_56789)
                if c.get("clip_rmse_mm", 999.0) <= 26.0 and c.get("n_ok_markers", 0) >= 32:
                    filtered.append(c)
                    n_new_56789_gold_c3d += 1
        train_recs = filtered
        print(
            f"Filtered train_recs to Gold: {len(train_recs)} / {before} clips "
            f"(existing_gold_c3d={n_existing_gold_c3d}, newly_added_56789_gold_c3d={n_new_56789_gold_c3d})",
            flush=True,
        )
    print(f"Loading SOMA-DAMO store: train={len(train_recs)} clips, val={len(val_recs)} clips (bronze_aug={args.bronze_aug})...", flush=True)

    cfg = SomaDamoConfig()
    spec = build_soma_rest_spec(str(device))
    synth_tpl = build_soma_surface_template(spec, str(device), lod=args.synth_lod)
    print(
        f"Built SOMA surface template: lod={args.synth_lod}, V={synth_tpl['v0'].shape[0]}, "
        f"F={synth_tpl['faces'].shape[0]}, vicon_region_mix={args.vicon_region_mix}",
        flush=True,
    )
    kimodo_pool = KimodoPosePool(args.kimodo_cache, seq_len=cfg.seq_len, device=device) if args.kimodo_cache else None

    train_ds = RealPairedWindowDataset(
        train_recs, seq_len=cfg.seq_len, max_markers=cfg.n_max_markers,
        samples_per_epoch=args.samples_per_epoch, augment=True, bronze_aug=args.bronze_aug, seed=args.seed,
    )
    val_ds = RealPairedWindowDataset(
        val_recs, seq_len=cfg.seq_len, max_markers=cfg.n_max_markers,
        samples_per_epoch=0, augment=False, seed=args.seed + 1,
    )
    val_bronze_ds = RealPairedWindowDataset(
        val_recs, seq_len=cfg.seq_len, max_markers=cfg.n_max_markers,
        samples_per_epoch=0, augment=False, stress_bronze=True, seed=args.seed + 2,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, worker_init_fn=_seed_dataloader_worker,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    val_bronze_loader = DataLoader(val_bronze_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Dataset ready: train_samples/epoch={len(train_ds):,}, val_windows={len(val_ds):,}", flush=True)

    ck_loaded = None
    if args.init_ckpt:
        ck_loaded = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        if "model_config" in ck_loaded:
            cfg = SomaDamoConfig(**ck_loaded["model_config"])
    model = SomaDamo(cfg).to(device)
    if ck_loaded is not None:
        model.load_state_dict(ck_loaded["model_state"])
        print(f"Warm-started model weights from {args.init_ckpt} (ep={ck_loaded.get('epoch')})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SomaDamo params: {n_params:,} on {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=2e-5)

    best_score = float("inf")
    history: list[dict[str, Any]] = []
    t_start = time.time()

    def _eval_score(vm: dict[str, float]) -> float:
        return vm["val_pose_deg"] + 25.0 * (1.0 - vm["val_joint_acc"]) + 10.0 * (1.0 - vm["val_outlier_f1"])

    if args.init_ckpt:
        val_c0 = evaluate(model, val_loader, spec, device, stress_tilt=False)
        val_b0 = evaluate(model, val_bronze_loader, spec, device, stress_tilt=True)
        history.append({"epoch": 0, "lr": args.lr, "val_clean": val_c0, "val_bronze": val_b0})
        print(
            f"[Ep 00 baseline] "
            f"clean: j_acc={val_c0['val_joint_acc']*100:.2f}% out_f1={val_c0['val_outlier_f1']:.3f} pose={val_c0['val_pose_deg']:.2f}° mpjpe={val_c0['val_mpjpe_mm']:.1f}mm | "
            f"bronze: j_acc={val_b0['val_joint_acc']*100:.2f}% out_f1={val_b0['val_outlier_f1']:.3f} pose={val_b0['val_pose_deg']:.2f}° mpjpe={val_b0['val_mpjpe_mm']:.1f}mm",
            flush=True,
        )

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        acc: dict[str, float] = {}
        steps = 0
        for b_cpu in train_loader:
            b_real = {k: v.to(device, non_blocking=True) for k, v in b_cpu.items()}
            # Replace synth_frac of batch with on-GPU arbitrary synthetic SOMA markers
            # (mixing Kimodo-SOMA SprongMotion-100K sequences when --kimodo-cache is set!)
            B = b_real["points"].shape[0]
            n_syn = int(round(B * args.synth_frac))
            if n_syn > 0:
                if kimodo_pool is not None:
                    n_kim = int(round(n_syn * args.kimodo_frac))
                    n_cmu_s = n_syn - n_kim
                    syn_parts = []
                    if n_kim > 0:
                        k_aa, k_tr = kimodo_pool.sample(n_kim)
                        syn_parts.append(make_synthetic_batch_on_gpu(
                            k_aa, k_tr, synth_tpl, spec, seq_len=cfg.seq_len,
                            max_markers=cfg.n_max_markers, bronze_aug=args.bronze_aug,
                            vicon_region_mix=args.vicon_region_mix,
                        ))
                    if n_cmu_s > 0:
                        syn_parts.append(make_synthetic_batch_on_gpu(
                            b_real["pose_aa"][:n_cmu_s], b_real["transl"][:n_cmu_s], synth_tpl, spec,
                            seq_len=cfg.seq_len, max_markers=cfg.n_max_markers, bronze_aug=args.bronze_aug,
                            vicon_region_mix=args.vicon_region_mix,
                        ))
                    b_syn = {k: torch.cat([p[k] for p in syn_parts], dim=0) for k in syn_parts[0]} if len(syn_parts) > 1 else syn_parts[0]
                else:
                    b_syn = make_synthetic_batch_on_gpu(
                        b_real["pose_aa"][:n_syn],
                        b_real["transl"][:n_syn],
                        synth_tpl, spec, seq_len=cfg.seq_len, max_markers=cfg.n_max_markers,
                        bronze_aug=args.bronze_aug,
                        vicon_region_mix=args.vicon_region_mix,
                    )
                batch = {
                    k: torch.cat([b_real[k][n_syn:], b_syn[k]], dim=0)
                    for k in b_real
                }
            else:
                batch = b_real
            if args.bronze_aug:
                batch = random_orientation_augment_batch(batch, spec, tilt_prob=0.25, so3_prob=0.08)
            else:
                batch = random_yaw_augment_batch(batch, spec)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(batch["points"], batch["mask"])
                loss, m = compute_losses(pred, batch, spec)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
            steps += 1

        sched.step()
        tr_avg = {k: round(v / max(steps, 1), 4) for k, v in acc.items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_m = evaluate(model, val_loader, spec, device, stress_tilt=False)
            val_b = evaluate(model, val_bronze_loader, spec, device, stress_tilt=True) if args.bronze_aug else val_m
            sc_c = _eval_score(val_m)
            sc_b = _eval_score(val_b)
            score = (0.5 * sc_c + 0.5 * sc_b) if args.bronze_aug else sc_c
            rec_log = {
                "epoch": epoch,
                "lr": round(sched.get_last_lr()[0], 6),
                "train": tr_avg,
                "val": val_m,
                "val_bronze": val_b,
                "score": round(score, 4),
                "sec": round(time.time() - t_ep, 1),
            }
            history.append(rec_log)
            print(
                f"[Ep {epoch:02d}/{args.epochs}] {rec_log['sec']:4.1f}s lr={rec_log['lr']:.5f} | "
                f"tr: loss={tr_avg['loss']:.3f} rot={tr_avg['rot_deg']:.2f}° fk={tr_avg['fk_mm']:.1f}mm | "
                f"clean: j_acc={val_m['val_joint_acc']*100:.2f}% out_f1={val_m['val_outlier_f1']:.3f} pose={val_m['val_pose_deg']:.2f}° mpjpe={val_m['val_mpjpe_mm']:.1f}mm | "
                f"bronze: j_acc={val_b['val_joint_acc']*100:.2f}% out_f1={val_b['val_outlier_f1']:.3f} pose={val_b['val_pose_deg']:.2f}° mpjpe={val_b['val_mpjpe_mm']:.1f}mm",
                flush=True,
            )
            min_best_ep = 5 if (args.init_ckpt and args.epochs >= 5) else 1
            if epoch >= min_best_ep and score < best_score:
                best_score = score
                torch.save({
                    "epoch": epoch,
                    "model_config": cfg.to_dict(),
                    "model_state": model.state_dict(),
                    "val_metrics": val_m,
                    "val_bronze_metrics": val_b,
                    "score": score,
                }, out_dir / args.save_name)
        else:
            print(
                f"[Ep {epoch:02d}/{args.epochs}] {time.time()-t_ep:4.1f}s | "
                f"tr: loss={tr_avg['loss']:.3f} rot={tr_avg['rot_deg']:.2f}° fk={tr_avg['fk_mm']:.1f}mm",
                flush=True,
            )

    last_name = Path(args.save_name).stem + "_last.pt"
    torch.save({
        "epoch": args.epochs,
        "model_config": cfg.to_dict(),
        "model_state": model.state_dict(),
        "val_metrics": val_m,
        "val_bronze_metrics": val_b,
        "score": score,
    }, out_dir / last_name)
    hist_name = Path(args.save_name).stem + "_history.json"
    (out_dir / hist_name).write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training DONE in {(time.time()-t_start)/60.0:.2f} min! Best score={best_score:.4f} -> {out_dir / args.save_name} (last -> {out_dir / last_name})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
