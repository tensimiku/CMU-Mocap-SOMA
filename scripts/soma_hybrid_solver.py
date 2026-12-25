#!/usr/bin/env python3
"""GPU-batched Differentiable SOMA-X Hybrid Optimizer + Error-State SO(3) RTS Polish.

Supports two modes seamlessly on CUDA (RTX 4090):
  1. `c3d_neural_hybrid`: Uses trained SOMA-DAMO (SIGGRAPH 2025) over real C3D marker clouds
     for label-agnostic LBS marker correspondence, outlier rejection, and pose initialization,
     followed by GPU-batched differentiable FK + Huber marker reprojection + temporal jerk +
     anatomical swing-twist barriers + foot-contact optimization.
  2. `asf_amc_temporal`: Uses Stage-1 dual-branch-unwrapped & despiked ASF/AMC bootstrap with
     GPU-batched differentiable FK + limb direction + glitch-masked rotation + temporal jerk +
     anatomical swing-twist barriers + foot-contact optimization.

Both modes finish with SOMA's built-in SO(3) error-state RTS smoother and a single constant
per-clip floor shift using SOMALayer(lod='xlo') mesh vertices. Callers save outputs via
`soma_fk.save_soma_clip_npz` (wrapping `soma.io.save_soma_npz`).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from soma_damo_model import SomaDamo, SomaDamoConfig  # noqa: E402
from soma_fk import (  # noqa: E402
    SOMA_BODY_23,
    SOMA_BODY_23_PARENTS,
    SOMARestSpec,
    axis_angle_to_mat,
    body23_fk_torch,
    body23_to_full77_aa,
    build_soma_rest_spec,
    mat_geodesic_angle_torch,
    mat_to_axis_angle_np,
    mat_to_rot6d,
    rot6d_to_mat,
    swing_twist_angles_torch,
)

B23_IDX = {n: i for i, n in enumerate(SOMA_BODY_23)}
EE_JOINTS_B23 = [B23_IDX["Head"], B23_IDX["LeftHand"], B23_IDX["RightHand"], B23_IDX["LeftFoot"], B23_IDX["RightFoot"]]
LIMB_BONE_PAIRS_B23: list[tuple[int, int]] = [
    (B23_IDX["LeftArm"], B23_IDX["LeftForeArm"]),
    (B23_IDX["LeftForeArm"], B23_IDX["LeftHand"]),
    (B23_IDX["RightArm"], B23_IDX["RightForeArm"]),
    (B23_IDX["RightForeArm"], B23_IDX["RightHand"]),
    (B23_IDX["LeftLeg"], B23_IDX["LeftShin"]),
    (B23_IDX["LeftShin"], B23_IDX["LeftFoot"]),
    (B23_IDX["LeftFoot"], B23_IDX["LeftToeBase"]),
    (B23_IDX["RightLeg"], B23_IDX["RightShin"]),
    (B23_IDX["RightShin"], B23_IDX["RightFoot"]),
    (B23_IDX["RightFoot"], B23_IDX["RightToeBase"]),
]

# Standard CMU / Vicon-41 bare marker names -> primary SOMA Body-23 joint index (used for pure-C3D prior)
VICON41_TO_B23_PRIMARY: dict[str, int] = {
    "LFHD": B23_IDX["Head"], "RFHD": B23_IDX["Head"], "LBHD": B23_IDX["Head"],
    "RBHD": B23_IDX["Head"], "NOSE": B23_IDX["Head"], "ANT": B23_IDX["Head"],
    "C7": B23_IDX["Neck1"],
    "T10": B23_IDX["Chest"], "CLAV": B23_IDX["Chest"], "STRN": B23_IDX["Chest"], "RBAC": B23_IDX["Chest"],
    "LSHO": B23_IDX["LeftShoulder"], "LUPA": B23_IDX["LeftArm"],
    "RSHO": B23_IDX["RightShoulder"], "RUPA": B23_IDX["RightArm"],
    "LELB": B23_IDX["LeftForeArm"], "LFRM": B23_IDX["LeftForeArm"],
    "RELB": B23_IDX["RightForeArm"], "RFRM": B23_IDX["RightForeArm"],
    "LWRA": B23_IDX["LeftHand"], "LWRB": B23_IDX["LeftHand"], "LFIN": B23_IDX["LeftHand"],
    "RWRA": B23_IDX["RightHand"], "RWRB": B23_IDX["RightHand"], "RFIN": B23_IDX["RightHand"],
    "LFWT": B23_IDX["Hips"], "RFWT": B23_IDX["Hips"], "LBWT": B23_IDX["Hips"], "RBWT": B23_IDX["Hips"],
    "LASI": B23_IDX["Hips"], "RASI": B23_IDX["Hips"], "LPSI": B23_IDX["Hips"], "RPSI": B23_IDX["Hips"],
    "LTHI": B23_IDX["LeftLeg"], "RTHI": B23_IDX["RightLeg"],
    "LKNE": B23_IDX["LeftShin"], "LSHN": B23_IDX["LeftShin"],
    "RKNE": B23_IDX["RightShin"], "RSHN": B23_IDX["RightShin"],
    "LANK": B23_IDX["LeftFoot"], "LHEE": B23_IDX["LeftFoot"],
    "RANK": B23_IDX["RightFoot"], "RHEE": B23_IDX["RightFoot"],
    "LTOE": B23_IDX["LeftToeBase"], "LMT5": B23_IDX["LeftToeBase"],
    "RTOE": B23_IDX["RightToeBase"], "RMT5": B23_IDX["RightToeBase"],
}


def estimate_hips_from_vicon_pelvis(
    pts: np.ndarray,
    mask: np.ndarray,
    marker_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate per-frame right-handed Hips orientation (+X left, +Y up, +Z front) from Vicon pelvis/chest markers."""
    T = pts.shape[0]
    R_hips = np.repeat(np.eye(3, dtype=np.float32)[None], T, axis=0)
    p_pelvis = np.zeros((T, 3), dtype=np.float32)
    ok = np.zeros((T,), dtype=bool)

    name_to_idx: dict[str, list[int]] = {}
    for mi, mn in enumerate(marker_names):
        name_to_idx.setdefault(mn, []).append(mi)

    def _ids(names: tuple[str, ...]) -> list[int]:
        out: list[int] = []
        for n in names:
            out.extend(name_to_idx.get(n, []))
        return out

    l_ids = _ids(("LFWT", "LBWT", "LASI", "LPSI"))
    r_ids = _ids(("RFWT", "RBWT", "RASI", "RPSI"))
    f_ids = _ids(("LFWT", "RFWT", "LASI", "RASI"))
    b_ids = _ids(("LBWT", "RBWT", "LPSI", "RPSI"))
    all_pel_ids = sorted(set(l_ids + r_ids + f_ids + b_ids))
    chest_ids = _ids(("C7", "T10", "CLAV", "STRN"))

    if not (l_ids and r_ids and f_ids and b_ids):
        return R_hips, p_pelvis, ok

    def _unit(v: np.ndarray) -> np.ndarray | None:
        n = float(np.linalg.norm(v))
        if n < 1e-4:
            return None
        return v / n

    for t in range(T):
        lv = [i for i in l_ids if mask[t, i]]
        rv = [i for i in r_ids if mask[t, i]]
        fv = [i for i in f_ids if mask[t, i]]
        bv = [i for i in b_ids if mask[t, i]]
        if not (lv and rv and fv and bv):
            continue
        pv = [i for i in all_pel_ids if mask[t, i]]
        pp = pts[t, pv].astype(np.float64).mean(axis=0)
        x_raw = pts[t, lv].astype(np.float64).mean(axis=0) - pts[t, rv].astype(np.float64).mean(axis=0)
        z_raw = pts[t, fv].astype(np.float64).mean(axis=0) - pts[t, bv].astype(np.float64).mean(axis=0)
        if np.linalg.norm(x_raw) < 1e-4 or np.linalg.norm(z_raw) < 1e-4:
            continue

        cv = [i for i in chest_ids if mask[t, i]]
        use_chest = False
        if cv:
            pc = pts[t, cv].astype(np.float64).mean(axis=0)
            spine_v = pc - pp
            if np.linalg.norm(spine_v) > 0.15:
                y_hat = spine_v / np.linalg.norm(spine_v)
                z_proj = z_raw - float(np.dot(z_raw, y_hat)) * y_hat
                z_hat = _unit(z_proj)
                if z_hat is None:
                    z_hat = _unit(np.cross(x_raw, y_hat))
                if z_hat is not None:
                    x_hat = _unit(np.cross(y_hat, z_hat))
                    if x_hat is not None:
                        if float(np.dot(x_hat, x_raw)) < 0.0:
                            x_hat = -x_hat
                        z_hat = np.cross(x_hat, y_hat)
                        z_hat = _unit(z_hat)
                        if z_hat is not None:
                            use_chest = True

        if not use_chest:
            x_hat = _unit(x_raw)
            if x_hat is None:
                continue
            y_hat = _unit(np.cross(z_raw, x_hat))
            if y_hat is None:
                continue
            z_hat = _unit(np.cross(x_hat, y_hat))
            if z_hat is None:
                continue

        R_hips[t] = np.stack([x_hat, y_hat, z_hat], axis=-1).astype(np.float32)
        p_pelvis[t] = pp.astype(np.float32)
        ok[t] = True

    return R_hips, p_pelvis, ok


# ---------------------------------------------------------------------------
# Checkpoint Loader
# ---------------------------------------------------------------------------

def load_soma_damo(ckpt_path: str | Path, device: str = "cuda:0") -> tuple[SomaDamo, SomaDamoConfig]:
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = SomaDamoConfig(**payload["model_config"])
    model = SomaDamo(cfg).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, cfg


# ---------------------------------------------------------------------------
# Shared Losses: Temporal Smoothness (vel/acc/jerk) + Anatomical Barriers + Foot Contact
# ---------------------------------------------------------------------------

def temporal_smoothness_loss(
    R_rel: torch.Tensor,
    jp: torch.Tensor,
    ee_mult: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 1st/2nd/3rd-order temporal smoothness on rotations and 3D joint positions."""
    T = R_rel.shape[0]
    device = R_rel.device
    j_w = torch.ones(1, 23, device=device)
    j_w[0, EE_JOINTS_B23] = ee_mult

    loss_rot_t = torch.tensor(0.0, device=device)
    loss_pos_t = torch.tensor(0.0, device=device)

    if T >= 2:
        dv_r = (R_rel[1:] - R_rel[:-1]).pow(2).sum(dim=(-1, -2)) * j_w
        dv_p = (jp[1:] - jp[:-1]).pow(2).sum(dim=-1) * j_w
        loss_rot_t = loss_rot_t + 0.3 * dv_r.mean()
        loss_pos_t = loss_pos_t + 1.0 * dv_p.mean()
    if T >= 3:
        da_r = (R_rel[2:] - 2.0 * R_rel[1:-1] + R_rel[:-2]).pow(2).sum(dim=(-1, -2)) * j_w
        da_p = (jp[2:] - 2.0 * jp[1:-1] + jp[:-2]).pow(2).sum(dim=-1) * j_w
        loss_rot_t = loss_rot_t + 1.2 * da_r.mean()
        loss_pos_t = loss_pos_t + 4.0 * da_p.mean()
    if T >= 4:
        dj_r = (R_rel[3:] - 3.0 * R_rel[2:-1] + 3.0 * R_rel[1:-2] - R_rel[:-3]).pow(2).sum(dim=(-1, -2)) * j_w
        dj_p = (jp[3:] - 3.0 * jp[2:-1] + 3.0 * jp[1:-2] - jp[:-3]).pow(2).sum(dim=-1) * j_w
        loss_rot_t = loss_rot_t + 2.5 * dj_r.mean()
        loss_pos_t = loss_pos_t + 8.0 * dj_p.mean()
    return loss_rot_t, loss_pos_t


# Empirically verified SOMA T-pose elbow hinge orthonormal bases: det([a, u, f]) = +1
# Rotating forearm axis `a` around `u` by +theta moves toward `f` (natural forward flexion)
_ELBOW_BASIS_NP: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
    B23_IDX["LeftForeArm"]: (
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, -0.8660254037844386, 0.5], dtype=np.float64),
        np.array([0.0, 0.5, 0.8660254037844386], dtype=np.float64),
    ),
    B23_IDX["RightForeArm"]: (
        np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.8660254037844386, -0.5], dtype=np.float64),
        np.array([0.0, 0.5, 0.8660254037844386], dtype=np.float64),
    ),
}


def filter_c3d_outliers_kinematic(
    pts: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Universal physical C3D outlier pre-filter (body-radius, 1-frame spikes, extreme teleports)."""
    T, M, _ = pts.shape
    phys_out = np.zeros_like(mask, dtype=bool)
    if T == 0 or M == 0:
        return mask.copy(), phys_out

    # 1. Per-frame body-radius gate (> 1.75 m from frame median centroid; avoids clipping real extended limbs)
    valid_cnt = mask.sum(axis=1)
    good_f = valid_cnt >= 5
    if good_f.any():
        p_nan = np.where(mask[..., None], pts.astype(np.float64), np.nan)
        med = np.nanmedian(p_nan[good_f], axis=1, keepdims=True)  # (K, 1, 3)
        dist = np.linalg.norm(pts[good_f].astype(np.float64) - med, axis=-1)
        phys_out[good_f] |= mask[good_f] & (dist > 1.75)

    # 2. Isolated 1-frame spike gate
    if T >= 3:
        m1 = mask & (~phys_out)
        both3 = m1[:-2] & m1[1:-1] & m1[2:]
        p64 = pts.astype(np.float64)
        mid_err = np.linalg.norm(p64[1:-1] - 0.5 * (p64[:-2] + p64[2:]), axis=-1)
        span_err = np.linalg.norm(p64[2:] - p64[:-2], axis=-1)
        phys_out[1:-1] |= both3 & (mid_err > 0.12) & (span_err < 0.14)

    # 3. Extreme teleport gate (> 0.25 m/frame = > 15 m/s at 60 fps)
    if T >= 2:
        m2 = mask & (~phys_out)
        both = m2[1:] & m2[:-1]
        p64 = pts.astype(np.float64)
        dp = np.linalg.norm(p64[1:] - p64[:-1], axis=-1)
        ts, ms = np.where(both & (dp > 0.25))
        for t, m in zip(ts.tolist(), ms.tolist()):
            # Pick the endpoint deviating more from its outer neighbor if available
            d_prev = float(np.linalg.norm(p64[t, m] - p64[t - 1, m])) if (t > 0 and m2[t - 1, m]) else 9.9
            d_next = float(np.linalg.norm(p64[t + 2, m] - p64[t + 1, m])) if (t + 2 < T and m2[t + 2, m]) else 9.9
            if d_prev > 0.20 and d_next < 0.12:
                phys_out[t, m] = True
            elif d_next > 0.20 and d_prev < 0.12:
                phys_out[t + 1, m] = True
            else:
                phys_out[t, m] = True
                phys_out[t + 1, m] = True

    return mask & (~phys_out), phys_out


def disambiguate_limbs_from_vicon(
    R_init: np.ndarray,
    tr_init: np.ndarray,
    pts_work: np.ndarray,
    mask_c3d: np.ndarray,
    marker_names: list[str],
    ovr_mask: np.ndarray,
    spec: SOMARestSpec,
    scale_params: np.ndarray,
) -> int:
    """Fix inverted/twisted knee & elbow initializations on pure Vicon-41 C3D clips using marker geometry."""
    T = R_init.shape[0]
    name_to_idx: dict[str, list[int]] = {}
    for mi, mn in enumerate(marker_names):
        name_to_idx.setdefault(mn, []).append(mi)

    def _mean_pt(t: int, names: tuple[str, ...]) -> np.ndarray | None:
        ids = [i for n in names for i in name_to_idx.get(n, []) if mask_c3d[t, i]]
        if not ids:
            return None
        return pts_work[t, ids].astype(np.float64).mean(axis=0)

    def _unit(v: np.ndarray) -> np.ndarray | None:
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-4 else None

    # Compute current FK joint world positions in canonical coordinates
    with torch.no_grad():
        _, wp0, rg0 = body23_fk_torch(
            torch.from_numpy(R_init),
            torch.from_numpy(tr_init),
            spec,
            scale_params=torch.from_numpy(scale_params),
        )
    wp0_np = wp0.numpy().astype(np.float64)
    rg0_np = rg0.numpy().astype(np.float64)
    n_fixed = 0

    # Legs (Left=15/16, Right=19/20)
    leg_specs = [
        (15, 16, ("LKNE", "LSHN"), ("LANK", "LHEE")),
        (19, 20, ("RKNE", "RSHN"), ("RANK", "RHEE")),
    ]
    for leg_i, shin_i, knee_names, ank_names in leg_specs:
        R_sh = R_init[:, shin_i]
        v = -R_sh[:, :, 1]
        flex = np.degrees(np.arctan2(-v[:, 2], -v[:, 1]))
        side = np.degrees(np.arcsin(np.clip(v[:, 0], -1.0, 1.0)))
        need = ovr_mask | (flex < -5.0) | (np.abs(side) > 15.0) | (flex > 165.0)
        for t in range(T):
            if not need[t]:
                p_ank_chk = _mean_pt(t, ank_names)
                if p_ank_chk is not None and float(np.linalg.norm(p_ank_chk - wp0_np[t, shin_i + 1])) > 0.25:
                    need[t] = True
        for t in np.where(need)[0]:
            p_knee = _mean_pt(t, knee_names)
            p_ank = _mean_pt(t, ank_names)
            if p_ank is None:
                continue
            if p_knee is not None:
                u_thigh = _unit(p_knee - wp0_np[t, leg_i])
                u_shin = _unit(p_ank - p_knee)
                if u_thigh is None or u_shin is None:
                    continue
                bend = math.acos(float(np.clip(np.dot(u_thigh, u_shin), -1.0, 1.0)))
            else:
                u_thigh = _unit(p_ank - wp0_np[t, leg_i])
                if u_thigh is None:
                    continue
                u_shin = u_thigh
                bend = 0.0
            x_col = None
            if bend > math.radians(25.0):
                x_cand = _unit(np.cross(u_thigh, u_shin))
                if x_cand is not None and float(np.dot(x_cand, rg0_np[t, 0, :, 0])) > 0.35:
                    x_col = x_cand
            if x_col is None:
                x_raw = rg0_np[t, 0, :, 0]
                x_col = _unit(x_raw - float(np.dot(x_raw, u_thigh)) * u_thigh)
            if x_col is None:
                continue
            y_col = -u_thigh
            z_col = _unit(np.cross(x_col, y_col))
            if z_col is None:
                continue
            x_col = np.cross(y_col, z_col)
            R_th_w = np.stack([x_col, y_col, z_col], axis=-1)
            R_init[t, leg_i] = (rg0_np[t, 0].T @ R_th_w).astype(np.float32)
            b_c = float(np.clip(bend, 0.0, math.radians(155.0)))
            R_init[t, shin_i] = Rotation.from_rotvec(np.array([b_c, 0.0, 0.0])).as_matrix().astype(np.float32)
            n_fixed += 1

    # Arms (Left=8/9, Right=12/13)
    arm_specs = [
        (8, 9, ("LSHO",), ("LELB", "LFRM"), ("LWRA", "LWRB")),
        (12, 13, ("RSHO",), ("RELB", "RFRM"), ("RWRA", "RWRB")),
    ]
    for arm_i, fa_i, sho_names, elb_names, wri_names in arm_specs:
        a_s, u_s, f_s = _ELBOW_BASIS_NP[fa_i]
        B_arm = np.stack([a_s, u_s, f_s], axis=-1)  # det = +1
        R_fa = R_init[:, fa_i]
        v = np.einsum("tij,j->ti", R_fa, a_s)
        flex = np.degrees(np.arctan2(v @ f_s, v @ a_s))
        oop = np.degrees(np.arcsin(np.clip(v @ u_s, -1.0, 1.0)))
        need = ovr_mask | (flex < -5.0) | (np.abs(oop) > 20.0)
        for t in range(T):
            if not need[t]:
                p_wri_chk = _mean_pt(t, wri_names)
                if p_wri_chk is not None and float(np.linalg.norm(p_wri_chk - wp0_np[t, fa_i + 1])) > 0.25:
                    need[t] = True
        for t in np.where(need)[0]:
            p_sho = _mean_pt(t, sho_names)
            p_elb = _mean_pt(t, (elb_names[0],))
            if p_elb is None and len(elb_names) > 1:
                p_elb = _mean_pt(t, elb_names[1:])
            p_wri = _mean_pt(t, wri_names)
            if p_wri is None:
                continue
            if p_sho is None:
                p_src = wp0_np[t, arm_i]
            elif ovr_mask[t]:
                p_src = p_sho
            else:
                p_src = 0.5 * (wp0_np[t, arm_i] + p_sho)
            if p_elb is not None:
                u_up = _unit(p_elb - p_src)
                u_fo = _unit(p_wri - p_elb)
                if u_up is None or u_fo is None:
                    continue
                bend = math.acos(float(np.clip(np.dot(u_up, u_fo), -1.0, 1.0)))
            else:
                u_up = _unit(p_wri - p_src)
                if u_up is None:
                    continue
                u_fo = u_up
                bend = 0.0
            if bend > math.radians(14.0):
                u_hinge_w = _unit(np.cross(u_up, u_fo))
            else:
                up_ref = rg0_np[t, 3, :, 1] * (-1.0 if fa_i == 9 else 1.0)
                u_hinge_w = _unit(up_ref - float(np.dot(up_ref, u_up)) * u_up)
            if u_hinge_w is None:
                continue
            u_fwd_w = _unit(np.cross(u_hinge_w, u_up))
            if u_fwd_w is None:
                continue
            W_arm = np.stack([u_up, u_hinge_w, u_fwd_w], axis=-1)
            R_up_w = W_arm @ B_arm.T
            # Parent of LeftArm(8)/RightArm(12) is LeftShoulder(7)/RightShoulder(11)
            p_joint = SOMA_BODY_23_PARENTS[arm_i]
            R_init[t, arm_i] = (rg0_np[t, p_joint].T @ R_up_w).astype(np.float32)
            b_c = float(np.clip(bend, 0.0, math.radians(150.0)))
            R_init[t, fa_i] = Rotation.from_rotvec(b_c * u_s).as_matrix().astype(np.float32)
            n_fixed += 1

    return n_fixed


def repair_paired_vicon_knee_pole_flips(
    R_init: np.ndarray,
    tr_init: np.ndarray,
    pts_work: np.ndarray,
    mask_c3d: np.ndarray,
    marker_names: list[str],
    spec: SOMARestSpec,
    scale_params: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Repair paired-Vicon 180-deg knee-pole-vector flips around the hip->ankle chord (e.g., 111_21/111_12)."""
    T = R_init.shape[0]
    pole_mask = np.zeros((T, 2), dtype=bool)
    if T == 0:
        return pole_mask, 0

    def _unit(v: np.ndarray) -> np.ndarray | None:
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-4 else None

    with torch.no_grad():
        _, wp0, rg0 = body23_fk_torch(
            torch.from_numpy(R_init),
            torch.from_numpy(tr_init),
            spec,
            scale_params=torch.from_numpy(scale_params),
        )
    wp0_np = wp0.numpy().astype(np.float64)
    rg0_np = rg0.numpy().astype(np.float64)
    im = {mn: mi for mi, mn in enumerate(marker_names)}
    y_down = torch.tensor([0.0, -1.0, 0.0])
    n_fixed = 0

    for side_i, leg_i, shin_i, k_mn, a_mn in (
        (0, 15, 16, "LKNE", "LANK"),
        (1, 19, 20, "RKNE", "RANK"),
    ):
        if k_mn not in im or a_mn not in im:
            continue
        ik, ia = im[k_mn], im[a_mn]
        with torch.no_grad():
            tw_b, _ = swing_twist_angles_torch(torch.from_numpy(R_init[:, leg_i]), y_down)
        tw_deg = torch.rad2deg(tw_b).numpy()
        d_k = np.linalg.norm(pts_work[:, ik] - wp0_np[:, shin_i], axis=-1)

        step_k = np.zeros(T, dtype=np.float64)
        if T >= 2:
            dk_step = np.linalg.norm(np.diff(pts_work[:, ik], axis=0), axis=-1)
            vb = mask_c3d[:-1, ik] & mask_c3d[1:, ik]
            dk_step = np.where(vb, dk_step, 0.0)
            step_k[:-1] = np.maximum(step_k[:-1], dk_step)
            step_k[1:] = np.maximum(step_k[1:], dk_step)

        for t in range(T):
            if not (mask_c3d[t, ik] and mask_c3d[t, ia]):
                continue
            if step_k[t] > 0.12:
                continue
            if not (d_k[t] > 0.22 and (abs(tw_deg[t]) > 75.0 or d_k[t] > 0.28)):
                continue
            p_hip = wp0_np[t, leg_i]
            p_k = pts_work[t, ik].astype(np.float64)
            p_a = pts_work[t, ia].astype(np.float64)
            l_th = float(np.linalg.norm(p_k - p_hip))
            l_sh = float(np.linalg.norm(p_a - p_k))
            if not (0.20 <= l_th <= 0.65 and 0.20 <= l_sh <= 0.65):
                continue
            u_th = _unit(p_k - p_hip)
            u_sh = _unit(p_a - p_k)
            if u_th is None or u_sh is None:
                continue
            bend = math.acos(float(np.clip(np.dot(u_th, u_sh), -1.0, 1.0)))
            if bend <= math.radians(15.0):
                continue
            x_col = _unit(np.cross(u_th, u_sh))
            if x_col is None:
                continue
            y_col = -u_th
            z_col = _unit(np.cross(x_col, y_col))
            if z_col is None:
                continue
            x_col = np.cross(y_col, z_col)
            R_th_w = np.stack([x_col, y_col, z_col], axis=-1)
            R_leg_new = (rg0_np[t, 0].T @ R_th_w).astype(np.float32)
            with torch.no_grad():
                tw_n, _ = swing_twist_angles_torch(torch.from_numpy(R_leg_new[None]), y_down)
            tw_nd = abs(float(torch.rad2deg(tw_n[0])))
            th_len_soma = float(np.linalg.norm(wp0_np[t, shin_i] - wp0_np[t, leg_i]))
            dk_new = float(np.linalg.norm((p_hip + th_len_soma * u_th) - p_k))
            if dk_new < d_k[t] - 0.10 and tw_nd < 95.0:
                b_c = float(np.clip(bend, 0.0, math.radians(155.0)))
                R_shin_new = Rotation.from_rotvec(np.array([b_c, 0.0, 0.0])).as_matrix().astype(np.float32)
                R_sh_w = R_th_w @ R_shin_new.astype(np.float64)
                R_foot_new = (R_sh_w.T @ rg0_np[t, shin_i + 1]).astype(np.float32)
                R_init[t, leg_i] = R_leg_new
                R_init[t, shin_i] = R_shin_new
                R_init[t, shin_i + 1] = R_foot_new
                pole_mask[t, side_i] = True
                n_fixed += 1

    return pole_mask, n_fixed


def _rot_x_np(ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([o, z, z], axis=-1),
        np.stack([z, c, -s], axis=-1),
        np.stack([z, s, c], axis=-1),
    ], axis=-2)


def _rot_y_np(ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([c, z, s], axis=-1),
        np.stack([z, o, z], axis=-1),
        np.stack([-s, z, c], axis=-1),
    ], axis=-2)


def _rot_z_np(ang: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([
        np.stack([c, -s, z], axis=-1),
        np.stack([s, c, z], axis=-1),
        np.stack([z, z, o], axis=-1),
    ], axis=-2)


def apply_hips_tilt_compensation_np(R_b23: np.ndarray, comp_deg: float) -> np.ndarray:
    """Apply exact rigid sagittal pitch compensation (deg around +X) to Hips and counter-rotate children.

    Preserves world orientations and positions of Spine1 (1), LeftLeg (15), RightLeg (19), and all
    descendants identically while removing ASF pelvis-frame tilt bias.
    """
    if abs(comp_deg) < 1e-4:
        return R_b23
    R_fix = _rot_x_np(np.array(math.radians(comp_deg), dtype=np.float64)).astype(np.float32)
    R_fix_T = R_fix.T
    out = R_b23.copy()
    out[:, 0] = np.einsum("tij,jk->tik", out[:, 0], R_fix)
    for child_i in (1, 15, 19):
        out[:, child_i] = np.einsum("ij,tjk->tik", R_fix_T, out[:, child_i])
    return out


# ---------------------------------------------------------------------------
# Kimodo-SOMA (SprongMotion-100K) Scapulohumeral Rhythm Prior
# ---------------------------------------------------------------------------

_KIMODO_PRIOR_CACHE: dict[str, Any] | None = None
_DEFAULT_W_SH_L_RAD = np.array([
    [ 0.201180, -0.161631,  0.133499],
    [-0.058904,  0.006778,  0.313305],
    [-0.059969, -0.252570,  0.180159],
    [-0.097129, -0.093795, -0.405722],
], dtype=np.float32)


def _load_kimodo_prior() -> dict[str, Any]:
    global _KIMODO_PRIOR_CACHE
    if _KIMODO_PRIOR_CACHE is not None:
        return _KIMODO_PRIOR_CACHE
    cfg_path = SCRIPT_DIR.parent / "configs" / "kimodo_soma_prior.json"
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        W_L = np.asarray(data["W_shoulder_left_rad"], dtype=np.float32)
        W_R = np.asarray(data["W_shoulder_right_rad"], dtype=np.float32)
        tw_rest_l = float(data.get("shoulder_left_rest_twist_deg", 14.2))
    else:
        W_L = _DEFAULT_W_SH_L_RAD.copy()
        W_R = W_L * np.array([[1.0, -1.0, -1.0]], dtype=np.float32)
        tw_rest_l = 14.2
    _KIMODO_PRIOR_CACHE = {
        "W_L": W_L,
        "W_R": W_R,
        "tw_rest_l_rad": math.radians(tw_rest_l),
        "tw_rest_r_rad": math.radians(-tw_rest_l),
    }
    return _KIMODO_PRIOR_CACHE


def clavicle_scapulohumeral_loss(R_rel: torch.Tensor) -> torch.Tensor:
    """Gentle Kimodo-SOMA scapulohumeral rhythm prior driving Left/RightShoulder clavicles."""
    pr = _load_kimodo_prior()
    dev = R_rel.device
    loss = torch.tensor(0.0, device=dev)
    for sh_i, arm_i, ax_list, W_np in (
        (7, 8, [1.0, 0.0, 0.0], pr["W_L"]),
        (11, 12, [-1.0, 0.0, 0.0], pr["W_R"]),
    ):
        R_sh = R_rel[:, sh_i]
        R_arm = R_rel[:, arm_i]
        R_arm_chest = torch.matmul(R_sh, R_arm)
        ax = torch.tensor(ax_list, dtype=torch.float32, device=dev)
        arm_dir = torch.einsum("tij,j->ti", R_arm_chest, ax)
        ones = torch.ones_like(arm_dir[:, 0])
        feats = torch.stack([ones, arm_dir[:, 1], arm_dir[:, 2], F.relu(arm_dir[:, 1])], dim=-1)  # (T, 4)
        W_t = torch.from_numpy(W_np).to(device=dev, dtype=torch.float32)
        rv_tgt = feats @ W_t
        R_sh_tgt = axis_angle_to_mat(rv_tgt)
        loss = loss + (R_sh - R_sh_tgt).pow(2).sum(dim=(-1, -2)).mean()
    return 0.5 * loss


# ---------------------------------------------------------------------------
# SOMA-Native Lossless ForeArm -> Hand Twist Transfer & Upper-Body Projections
# ---------------------------------------------------------------------------

def _swing_twist_np(R_mats: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose R = R_swing @ R_twist(phi) around unit axis. Returns (R_swing, phi_rad, sw_angle_rad)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    Ra = R_mats @ a
    sw = np.arccos(np.clip((Ra * a).sum(-1), -1.0, 1.0))
    cr = np.cross(np.broadcast_to(a, Ra.shape), Ra)
    cn = np.linalg.norm(cr, axis=-1, keepdims=True)
    rv_sw = np.where(cn > 1e-8, cr / np.maximum(cn, 1e-8) * sw[:, None], 0.0)
    R_sw = Rotation.from_rotvec(rv_sw).as_matrix()
    R_tw = np.einsum("nij,njk->nik", np.swapaxes(R_sw, -1, -2), R_mats)
    phi = (Rotation.from_matrix(R_tw).as_rotvec() * a).sum(-1)
    return R_sw, phi, sw


def redistribute_forearm_to_hand_twist_np(aa_b23: np.ndarray) -> np.ndarray:
    """Losslessly transfer any axial twist from Left/RightForeArm onto Left/RightHand.

    CRITICAL for NVlabs/SOMA-X:
      - `Left/RightForeArmTwist1..4` procedural helpers are driven 100% by `Left/RightHand` twist.
      - `Left/RightForeArm` twist drives `Left/RightArmTwist1..4` (bicep/elbow crease).
    Because `Hand` local offset `[±0.249, 0, 0]` is strictly collinear with `a=[±1,0,0]`:
      `R_fa_new = R_fa @ R_a(-tw_fa)`, `R_hd_new = R_a(+tw_fa) @ R_hd`
    preserves elbow hinge direction, wrist 3D position, and hand world orientation to `<1e-6`.
    """
    out = aa_b23.copy().astype(np.float32)
    if out.shape[0] == 0:
        return out
    for fa_i, hd_i, ax_list in ((9, 10, [1.0, 0.0, 0.0]), (13, 14, [-1.0, 0.0, 0.0])):
        a = np.asarray(ax_list, dtype=np.float64)
        R_fa = Rotation.from_rotvec(out[:, fa_i].astype(np.float64)).as_matrix()
        R_hd = Rotation.from_rotvec(out[:, hd_i].astype(np.float64)).as_matrix()
        _, phi_fa, _ = _swing_twist_np(R_fa, a)
        need = np.abs(phi_fa) > 1e-4
        if np.any(need):
            R_neg = Rotation.from_rotvec((-phi_fa[need, None]) * a[None, :]).as_matrix()
            R_pos = Rotation.from_rotvec((phi_fa[need, None]) * a[None, :]).as_matrix()
            R_fa_new = np.einsum("tij,tjk->tik", R_fa[need], R_neg)
            R_hd_new = np.einsum("tij,tjk->tik", R_pos, R_hd[need])
            out[need, fa_i] = Rotation.from_matrix(R_fa_new).as_rotvec().astype(np.float32)
            out[need, hd_i] = Rotation.from_matrix(R_hd_new).as_rotvec().astype(np.float32)
    return out


def project_anatomical_hinges_np(aa_b23: np.ndarray) -> np.ndarray:
    """Hard post-RTS anatomical safety projection onto knee, elbow, clavicle & hand ROM limits."""
    out = aa_b23.copy().astype(np.float32)
    T = out.shape[0]
    if T == 0:
        return out

    # Step 1: Knees (LeftShin=16, RightShin=20): flex in [-3, 160], side in [-5, 5], twist in [-8, 8]
    for ki in (16, 20):
        R = Rotation.from_rotvec(out[:, ki].astype(np.float64)).as_matrix()
        v = -R[:, :, 1]
        flex = np.arctan2(-v[:, 2], -v[:, 1])
        flex = np.where(flex < -0.5 * math.pi, flex + 2.0 * math.pi, flex)
        side = np.arcsin(np.clip(v[:, 0], -0.999999, 0.999999))
        R_fs = np.einsum("tij,tjk->tik", _rot_x_np(flex), _rot_z_np(side))
        R_tw = np.einsum("tji,tjk->tik", R_fs, R)
        twist = np.arctan2(R_tw[:, 0, 2], R_tw[:, 0, 0])

        flex_c = np.clip(flex, math.radians(-3.0), math.radians(160.0))
        side_c = np.clip(side, math.radians(-5.0), math.radians(5.0))
        twist_c = np.clip(twist, math.radians(-8.0), math.radians(8.0))
        need = (flex != flex_c) | (side != side_c) | (twist != twist_c)
        if np.any(need):
            R_new = np.einsum(
                "tij,tjk->tik",
                np.einsum("tij,tjk->tik", _rot_x_np(flex_c[need]), _rot_z_np(side_c[need])),
                _rot_y_np(twist_c[need]),
            )
            out[need, ki] = Rotation.from_matrix(R_new).as_rotvec().astype(np.float32)

    # Step 2: Elbows (LeftForeArm=9, RightForeArm=13): flex [-3, 158], oop [-18, 18], twist [-5, 5]
    for ei in (9, 13):
        a_s, u_s, f_s = _ELBOW_BASIS_NP[ei]
        B = np.stack([a_s, u_s, f_s], axis=-1)
        R = Rotation.from_rotvec(out[:, ei].astype(np.float64)).as_matrix()
        R_loc = np.einsum("ji,tjk,kl->til", B, R, B)  # B^T @ R @ B
        v = R_loc[:, :, 0]
        flex = np.arctan2(v[:, 2], v[:, 0])
        oop = np.arcsin(np.clip(v[:, 1], -0.999999, 0.999999))
        R_fo = np.einsum("tij,tjk->tik", _rot_y_np(-flex), _rot_z_np(oop))
        R_tw = np.einsum("tji,tjk->tik", R_fo, R_loc)
        twist = np.arctan2(-R_tw[:, 1, 2], R_tw[:, 1, 1])

        flex_c = np.clip(flex, math.radians(-3.0), math.radians(158.0))
        oop_c = np.clip(oop, math.radians(-18.0), math.radians(18.0))
        twist_c = np.clip(twist, math.radians(-5.0), math.radians(5.0))
        need = (flex != flex_c) | (oop != oop_c) | (twist != twist_c)
        if np.any(need):
            R_loc_new = np.einsum(
                "tij,tjk->tik",
                np.einsum("tij,tjk->tik", _rot_y_np(-flex_c[need]), _rot_z_np(oop_c[need])),
                _rot_x_np(twist_c[need]),
            )
            R_new = np.einsum("ij,tjk,lk->til", B, R_loc_new, B)  # B @ R_loc_new @ B^T
            out[need, ei] = Rotation.from_matrix(R_new).as_rotvec().astype(np.float32)

    # Step 3: Lossless SOMA-native ForeArm -> Hand twist transfer AFTER elbow hinge projection
    # so final max_forearm_twist_deg is strictly ~0.0° on 100% of clips!
    out = redistribute_forearm_to_hand_twist_np(out)

    # Step 4: Clavicles (LeftShoulder=7, RightShoulder=11): continuous unwrap then clamp tw/sw
    for sh_i, ax_list, lo_d, hi_d in (
        (7, [1.0, 0.0, 0.0], -10.0, 35.0),
        (11, [-1.0, 0.0, 0.0], -35.0, 10.0),
    ):
        a = np.asarray(ax_list, dtype=np.float64)
        R = Rotation.from_rotvec(out[:, sh_i].astype(np.float64)).as_matrix()
        R_sw, phi, sw = _swing_twist_np(R, a)
        phi_u = np.unwrap(phi)
        phi_c = np.clip(phi_u, math.radians(lo_d), math.radians(hi_d))
        sw_c = np.minimum(sw, math.radians(40.0))
        need = (phi != phi_c) | (sw != sw_c)
        if np.any(need):
            rv_sw = Rotation.from_matrix(R_sw[need]).as_rotvec()
            ang = np.linalg.norm(rv_sw, axis=-1, keepdims=True)
            rv_sw_c = np.where(ang > 1e-8, rv_sw * (sw_c[need, None] / np.maximum(ang, 1e-8)), rv_sw)
            R_new = np.einsum(
                "tij,tjk->tik",
                Rotation.from_rotvec(rv_sw_c).as_matrix(),
                Rotation.from_rotvec(phi_c[need, None] * a[None, :]).as_matrix(),
            )
            out[need, sh_i] = Rotation.from_matrix(R_new).as_rotvec().astype(np.float32)

    # Step 5: Upper Arms — NO hard post-RTS clip (avoids ±180° swing-twist branch teleport on 126_07!)

    # Step 6: Hands (LeftHand=10, RightHand=14): continuous unwrap, median-shift if inverted, clamp |tw|<=95°, sw<=75°
    for hd_i, ax_list in ((10, [1.0, 0.0, 0.0]), (14, [-1.0, 0.0, 0.0])):
        a = np.asarray(ax_list, dtype=np.float64)
        R = Rotation.from_rotvec(out[:, hd_i].astype(np.float64)).as_matrix()
        R_sw, phi, sw = _swing_twist_np(R, a)
        phi_u = np.unwrap(phi)
        med_phi = float(np.median(phi_u))
        if abs(med_phi) > math.radians(115.0):
            phi_u = phi_u - round(med_phi / math.pi) * math.pi
        phi_c = np.clip(phi_u, math.radians(-95.0), math.radians(95.0))
        sw_c = np.minimum(sw, math.radians(75.0))
        need = (np.abs(phi - phi_c) > 1e-7) | (sw != sw_c)
        if np.any(need):
            rv_sw = Rotation.from_matrix(R_sw[need]).as_rotvec()
            ang = np.linalg.norm(rv_sw, axis=-1, keepdims=True)
            rv_sw_c = np.where(ang > 1e-8, rv_sw * (sw_c[need, None] / np.maximum(ang, 1e-8)), rv_sw)
            R_new = np.einsum(
                "tij,tjk->tik",
                Rotation.from_rotvec(rv_sw_c).as_matrix(),
                Rotation.from_rotvec(phi_c[need, None] * a[None, :]).as_matrix(),
            )
            out[need, hd_i] = Rotation.from_matrix(R_new).as_rotvec().astype(np.float32)

    # Step 7: Toes (LeftToeBase=18, RightToeBase=22): exact 1-DOF X-pitch hinge
    # pitch < 0 = toes UP (dorsiflexion), pitch > 0 = toes DOWN (plantarflexion)
    for ti in (18, 22):
        R = Rotation.from_rotvec(out[:, ti].astype(np.float64)).as_matrix()
        v_fwd = R[:, :, 2]
        pitch = np.arctan2(-v_fwd[:, 1], v_fwd[:, 2])
        yaw = np.arcsin(np.clip(v_fwd[:, 0], -0.999999, 0.999999))
        R_py = np.einsum("tij,tjk->tik", _rot_x_np(pitch), _rot_y_np(yaw))
        R_tw = np.einsum("tji,tjk->tik", R_py, R)
        roll = np.arctan2(R_tw[:, 1, 0], R_tw[:, 0, 0])

        pitch_c = np.clip(pitch, math.radians(-48.0), math.radians(15.0))
        yaw_c = np.clip(yaw, math.radians(-5.0), math.radians(5.0))
        roll_c = np.clip(roll, math.radians(-5.0), math.radians(5.0))
        need = (pitch != pitch_c) | (yaw != yaw_c) | (roll != roll_c)
        if np.any(need):
            R_new = np.einsum(
                "tij,tjk->tik",
                np.einsum("tij,tjk->tik", _rot_x_np(pitch_c[need]), _rot_y_np(yaw_c[need])),
                _rot_z_np(roll_c[need]),
            )
            out[need, ti] = Rotation.from_matrix(R_new).as_rotvec().astype(np.float32)

    return out


def compute_upper_body_metrics_np(aa_b23: np.ndarray) -> dict[str, float]:
    """Audit metrics for ForeArm twist, Clavicle twist/swing, Arm twist, and Hand twist/swing."""
    fa_tw, cl_tw, cl_sw, arm_tw, hd_tw, hd_sw = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if aa_b23.shape[0] == 0:
        return {
            "max_forearm_twist_deg": 0.0,
            "max_clavicle_twist_deg": 0.0,
            "max_clavicle_swing_deg": 0.0,
            "max_arm_twist_deg": 0.0,
            "max_hand_twist_deg": 0.0,
            "max_hand_swing_deg": 0.0,
        }
    for fa_i, sh_i, arm_i, hd_i, ax in (
        (9, 7, 8, 10, [1.0, 0.0, 0.0]),
        (13, 11, 12, 14, [-1.0, 0.0, 0.0]),
    ):
        _, p_fa, _ = _swing_twist_np(Rotation.from_rotvec(aa_b23[:, fa_i].astype(np.float64)).as_matrix(), ax)
        _, p_cl, s_cl = _swing_twist_np(Rotation.from_rotvec(aa_b23[:, sh_i].astype(np.float64)).as_matrix(), ax)
        _, p_am, _ = _swing_twist_np(Rotation.from_rotvec(aa_b23[:, arm_i].astype(np.float64)).as_matrix(), ax)
        _, p_hd, s_hd = _swing_twist_np(Rotation.from_rotvec(aa_b23[:, hd_i].astype(np.float64)).as_matrix(), ax)
        fa_tw = max(fa_tw, float(np.degrees(np.abs(p_fa)).max()))
        cl_tw = max(cl_tw, float(np.degrees(np.abs(p_cl)).max()))
        cl_sw = max(cl_sw, float(np.degrees(s_cl).max()))
        arm_tw = max(arm_tw, float(np.degrees(np.abs(p_am)).max()))
        hd_tw = max(hd_tw, float(np.degrees(np.abs(p_hd)).max()))
        hd_sw = max(hd_sw, float(np.degrees(s_hd).max()))
    return {
        "max_forearm_twist_deg": round(fa_tw, 2),
        "max_clavicle_twist_deg": round(cl_tw, 2),
        "max_clavicle_swing_deg": round(cl_sw, 2),
        "max_arm_twist_deg": round(arm_tw, 2),
        "max_hand_twist_deg": round(hd_tw, 2),
        "max_hand_swing_deg": round(hd_sw, 2),
    }


def compute_hinge_metrics_np(aa_b23: np.ndarray, spec: SOMARestSpec | None = None) -> dict[str, float]:
    """Gimbal-free knee/elbow/ankle/toe ROM audit metrics."""
    if aa_b23.shape[0] == 0:
        return {
            "min_knee_flex_deg": 0.0,
            "max_knee_side_deg": 0.0,
            "min_elbow_flex_deg": 0.0,
            "max_toe_offaxis_deg": 0.0,
            "min_toe_pitch_deg": 0.0,
            "max_toe_pitch_deg": 0.0,
            "max_foot_roll_deg": 0.0,
        }
    k_fmin = 999.0
    k_smax = 0.0
    for ki in (16, 20):
        R = Rotation.from_rotvec(aa_b23[:, ki].astype(np.float64)).as_matrix()
        v = -R[:, :, 1]
        flex = np.degrees(np.arctan2(-v[:, 2], -v[:, 1]))
        side = np.degrees(np.arcsin(np.clip(v[:, 0], -1.0, 1.0)))
        k_fmin = min(k_fmin, float(flex.min()))
        k_smax = max(k_smax, float(np.abs(side).max()))
    e_fmin = 999.0
    for ei in (9, 13):
        a_s, _, f_s = _ELBOW_BASIS_NP[ei]
        R = Rotation.from_rotvec(aa_b23[:, ei].astype(np.float64)).as_matrix()
        v = np.einsum("tij,j->ti", R, a_s)
        flex = np.degrees(np.arctan2(v @ f_s, v @ a_s))
        e_fmin = min(e_fmin, float(flex.min()))
    t_offmax = 0.0
    t_pmin = 999.0
    t_pmax = -999.0
    for ti in (18, 22):
        R = Rotation.from_rotvec(aa_b23[:, ti].astype(np.float64)).as_matrix()
        v_fwd = R[:, :, 2]
        pitch = np.arctan2(-v_fwd[:, 1], v_fwd[:, 2])
        yaw = np.arcsin(np.clip(v_fwd[:, 0], -0.999999, 0.999999))
        R_py = np.einsum("tij,tjk->tik", _rot_x_np(pitch), _rot_y_np(yaw))
        R_tw = np.einsum("tji,tjk->tik", R_py, R)
        roll = np.arctan2(R_tw[:, 1, 0], R_tw[:, 0, 0])
        pitch_d = np.degrees(pitch)
        yaw_d = np.degrees(np.abs(yaw))
        roll_d = np.degrees(np.abs(roll))
        t_offmax = max(t_offmax, float(yaw_d.max()), float(roll_d.max()))
        t_pmin = min(t_pmin, float(pitch_d.min()))
        t_pmax = max(t_pmax, float(pitch_d.max()))
    f_l_ax = np.asarray(spec.foot_dir_l if spec is not None else [0.0, -0.3572, 0.934], dtype=np.float64)
    f_r_ax = np.asarray(spec.foot_dir_r if spec is not None else [0.0, -0.3572, 0.934], dtype=np.float64)
    f_roll_max = 0.0
    for fi, ax in ((17, f_l_ax), (21, f_r_ax)):
        R = Rotation.from_rotvec(aa_b23[:, fi].astype(np.float64)).as_matrix()
        _, phi_f, _ = _swing_twist_np(R, ax)
        f_roll_max = max(f_roll_max, float(np.degrees(np.abs(phi_f)).max()))
    return {
        "min_knee_flex_deg": round(k_fmin, 2),
        "max_knee_side_deg": round(k_smax, 2),
        "min_elbow_flex_deg": round(e_fmin, 2),
        "max_toe_offaxis_deg": round(t_offmax, 2),
        "min_toe_pitch_deg": round(t_pmin, 2),
        "max_toe_pitch_deg": round(t_pmax, 2),
        "max_foot_roll_deg": round(f_roll_max, 2),
    }


def anatomical_barrier_loss(R_rel: torch.Tensor, spec: SOMARestSpec) -> torch.Tensor:
    """Exact gimbal-free ASF biomechanical joint-limit barriers (knees, elbows, hips, shoulders, spine, hands, ankles, head)."""
    dev = R_rel.device
    loss = torch.tensor(0.0, device=dev)

    # 1. Knees (LeftShin=16, RightShin=20): 1-DOF flexion [-2, +160] deg, side +-5 deg, twist +-8 deg
    y_down = torch.tensor([0.0, -1.0, 0.0], device=dev)
    for ki in (16, 20):
        Rk = R_rel[:, ki]
        v = -Rk[:, :, 1]  # shin direction in thigh local frame
        flex = torch.atan2(-v[:, 2], -v[:, 1])
        flex = torch.where(flex < -0.5 * math.pi, flex + 2.0 * math.pi, flex)
        side = torch.asin(torch.clamp(v[:, 0], -0.9999, 0.9999))
        tw, _ = swing_twist_angles_torch(Rk, y_down)
        loss = loss + 25.0 * F.relu(math.radians(-2.0) - flex).pow(2).mean()
        loss = loss + 15.0 * F.relu(flex - math.radians(160.0)).pow(2).mean()
        loss = loss + 20.0 * F.relu(side.abs() - math.radians(5.0)).pow(2).mean()
        loss = loss + 12.0 * F.relu(tw.abs() - math.radians(8.0)).pow(2).mean()

    # 2. Elbows (LeftForeArm=9, RightForeArm=13): exact SOMA T-pose hinge basis
    for ei in (9, 13):
        a_np, u_np, f_np = _ELBOW_BASIS_NP[ei]
        a_t = torch.tensor(a_np, dtype=torch.float32, device=dev)
        u_t = torch.tensor(u_np, dtype=torch.float32, device=dev)
        f_t = torch.tensor(f_np, dtype=torch.float32, device=dev)
        Re = R_rel[:, ei]
        v = torch.einsum("tij,j->ti", Re, a_t)
        flex = torch.atan2(torch.sum(v * f_t, dim=-1), torch.sum(v * a_t, dim=-1))
        oop = torch.asin(torch.clamp(torch.sum(v * u_t, dim=-1), -0.9999, 0.9999))
        tw, _ = swing_twist_angles_torch(Re, a_t)
        loss = loss + 25.0 * F.relu(math.radians(-3.0) - flex).pow(2).mean()
        loss = loss + 15.0 * F.relu(flex - math.radians(158.0)).pow(2).mean()
        loss = loss + 15.0 * F.relu(oop.abs() - math.radians(15.0)).pow(2).mean()
        # SOMA procedural ForeArmTwist bones read Hand twist ONLY; keep ForeArm twist near 0°!
        loss = loss + 25.0 * F.relu(tw.abs() - math.radians(5.0)).pow(2).mean()

    # 3. Hips (LeftLeg=15, RightLeg=19) — gate twist barrier away from deep-flexion holonomy (e.g., 55_24 M-sit)
    for hi in (15, 19):
        tw, sw = swing_twist_angles_torch(R_rel[:, hi], y_down)
        sw_gate = torch.clamp((math.radians(105.0) - sw) / math.radians(30.0), 0.0, 1.0)
        loss = loss + 2.5 * (sw_gate * F.relu(tw.abs() - math.radians(85.0)).pow(2)).mean()
        loss = loss + 2.5 * F.relu(sw - math.radians(158.0)).pow(2).mean()

    # 4a. Clavicles (LeftShoulder=7, RightShoulder=11) — Kimodo-SOMA rest twist + bounded swing
    pr = _load_kimodo_prior()
    for sh_i, ax, tw_rest in (
        (7, [1.0, 0.0, 0.0], pr["tw_rest_l_rad"]),
        (11, [-1.0, 0.0, 0.0], pr["tw_rest_r_rad"]),
    ):
        tw, sw = swing_twist_angles_torch(R_rel[:, sh_i], torch.tensor(ax, device=dev))
        loss = loss + 12.0 * F.relu((tw - tw_rest).abs() - math.radians(20.0)).pow(2).mean()
        loss = loss + 12.0 * F.relu(sw - math.radians(38.0)).pow(2).mean()

    # 4b. Upper Arms / Shoulders (LeftArm=8, RightArm=12) — gate twist barrier away from 180° swing singularity
    # Note: SOMA T-pose zero-twist is palms-down; overhead/behind-head external rotation legitimately reaches ±135-145°
    for ai, ax in ((8, [1.0, 0.0, 0.0]), (12, [-1.0, 0.0, 0.0])):
        tw, sw = swing_twist_angles_torch(R_rel[:, ai], torch.tensor(ax, device=dev))
        sw_gate = torch.clamp((math.radians(130.0) - sw) / math.radians(30.0), 0.0, 1.0)
        loss = loss + 1.5 * (sw_gate * F.relu(tw.abs() - math.radians(140.0)).pow(2)).mean()
        loss = loss + 2.0 * F.relu(sw - math.radians(155.0)).pow(2).mean()

    # 5. Spine (Spine1=1, Spine2=2, Chest=3)
    I3 = torch.eye(3, device=dev).unsqueeze(0)
    for si in (1, 2, 3):
        s_ang = mat_geodesic_angle_torch(R_rel[:, si], I3)
        loss = loss + 3.0 * F.relu(s_ang - math.radians(48.0)).pow(2).mean()

    # 6. Hands: twist +-85 deg around [+-1,0,0], swing <= 68 deg
    for jname, ax in [("LeftHand", [1.0, 0.0, 0.0]), ("RightHand", [-1.0, 0.0, 0.0])]:
        tw, sw = swing_twist_angles_torch(R_rel[:, B23_IDX[jname]], torch.tensor(ax, device=dev))
        loss = loss + 8.0 * F.relu(tw.abs() - math.radians(85.0)).pow(2).mean()
        loss = loss + 8.0 * F.relu(sw - math.radians(68.0)).pow(2).mean()

    # 7. Ankles: twist (roll) +-35 deg around foot longitudinal axis, swing <= 75 deg
    for jname, ax in [("LeftFoot", spec.foot_dir_l), ("RightFoot", spec.foot_dir_r)]:
        tw, sw = swing_twist_angles_torch(R_rel[:, B23_IDX[jname]], torch.tensor(ax, dtype=torch.float32, device=dev))
        loss = loss + 4.0 * F.relu(tw.abs() - math.radians(35.0)).pow(2).mean()
        loss = loss + F.relu(sw - math.radians(75.0)).pow(2).mean()

    # 8. Head relative to Chest (approx Neck1@Neck2@Head) <= 85 deg
    R_head_chest = torch.matmul(torch.matmul(R_rel[:, 4], R_rel[:, 5]), R_rel[:, 6])
    h_ang = mat_geodesic_angle_torch(R_head_chest, I3)
    loss = loss + F.relu(h_ang - math.radians(85.0)).pow(2).mean()

    # 9. Neck1 & Neck2 individually <= 45 deg
    for ni in (4, 5):
        n_ang = mat_geodesic_angle_torch(R_rel[:, ni], I3)
        loss = loss + F.relu(n_ang - math.radians(45.0)).pow(2).mean()

    # 10. Toes: exact 1-DOF X-pitch hinge (negative=toes UP/dorsiflexion, positive=DOWN)
    z_fwd = torch.tensor([0.0, 0.0, 1.0], device=dev)
    for ti in (18, 22):
        Rt = R_rel[:, ti]
        v_fwd = Rt[:, :, 2]
        pitch = torch.atan2(-v_fwd[:, 1], v_fwd[:, 2])
        yaw = torch.asin(torch.clamp(v_fwd[:, 0], -0.9999, 0.9999))
        roll_tw, _ = swing_twist_angles_torch(Rt, z_fwd)
        loss = loss + 25.0 * F.relu(math.radians(-48.0) - pitch).pow(2).mean()
        loss = loss + 25.0 * F.relu(pitch - math.radians(15.0)).pow(2).mean()
        loss = loss + 20.0 * F.relu(yaw.abs() - math.radians(4.0)).pow(2).mean()
        loss = loss + 20.0 * F.relu(roll_tw.abs() - math.radians(4.0)).pow(2).mean()
        loss = loss + 0.15 * pitch.pow(2).mean()

    return loss


def repair_c3d_pelvis_marker_swaps(
    pts: np.ndarray,
    mask: np.ndarray,
    marker_names: list[str] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Repair L<->R front-waist swaps (e.g., 05_16 LFWT<->RFWT) and single-marker collisions (e.g., 122_68 RBWT)."""
    T = pts.shape[0]
    pts_out = pts.copy()
    mask_out = mask.copy()
    pel_swap_mask = np.zeros((T,), dtype=bool)
    if marker_names is None or T < 4:
        return pts_out, mask_out, pel_swap_mask, 0

    im = {mn: mi for mi, mn in enumerate(marker_names)}
    i_lf = im.get("LFWT", im.get("LASI"))
    i_rf = im.get("RFWT", im.get("RASI"))
    i_lb = im.get("LBWT", im.get("LPSI"))
    i_rb = im.get("RBWT", im.get("RPSI"))
    if any(x is None for x in (i_lf, i_rf, i_lb, i_rb)):
        return pts_out, mask_out, pel_swap_mask, 0
    assert i_lf is not None and i_rf is not None and i_lb is not None and i_rb is not None
    n_swapped = 0

    # Case 0: Static whole-clip pelvis L<->R label inversion relative to torso frame (e.g., 89_03)
    i_strn, i_t10, i_lsho, i_rsho = im.get("STRN"), im.get("T10"), im.get("LSHO"), im.get("RSHO")
    if all(x is not None for x in (i_strn, i_t10, i_lsho, i_rsho)):
        assert i_strn is not None and i_t10 is not None and i_lsho is not None and i_rsho is not None
        v8 = (
            mask_out[:, i_lf] & mask_out[:, i_rf] & mask_out[:, i_lb] & mask_out[:, i_rb]
            & mask_out[:, i_strn] & mask_out[:, i_t10] & mask_out[:, i_lsho] & mask_out[:, i_rsho]
        )
        if int(v8.sum()) >= 10:
            p8 = pts_out[v8].astype(np.float64)
            fwd = p8[:, i_strn] - p8[:, i_t10]
            up = 0.5 * (p8[:, i_lsho] + p8[:, i_rsho]) - 0.5 * (p8[:, i_lf] + p8[:, i_rf])
            left_ch = np.cross(up, fwd)
            left_ch /= np.maximum(np.linalg.norm(left_ch, axis=-1, keepdims=True), 1e-8)

            def _med_cos_left(ia: int, ib: int) -> float:
                dv = p8[:, ia] - p8[:, ib]
                dv /= np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
                return float(np.median(np.sum(dv * left_ch, axis=-1)))

            c_sho = _med_cos_left(i_lsho, i_rsho)
            c_flr = _med_cos_left(i_lf, i_rf)
            c_blr = _med_cos_left(i_lb, i_rb)
            if c_sho > 0.5 and c_flr < -0.5 and c_blr < -0.5:
                pts_out[:, [i_lf, i_rf]] = pts_out[:, [i_rf, i_lf]]
                mask_out[:, [i_lf, i_rf]] = mask_out[:, [i_rf, i_lf]]
                pts_out[:, [i_lb, i_rb]] = pts_out[:, [i_rb, i_lb]]
                mask_out[:, [i_lb, i_rb]] = mask_out[:, [i_rb, i_lb]]
                n_swapped += int(T)

    def _compute_fb(p_arr: np.ndarray, m_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v4 = m_arr[:, i_lf] & m_arr[:, i_rf] & m_arr[:, i_lb] & m_arr[:, i_rb]
        flr = p_arr[:, i_lf].astype(np.float64) - p_arr[:, i_rf].astype(np.float64)
        blr = p_arr[:, i_lb].astype(np.float64) - p_arr[:, i_rb].astype(np.float64)
        fn = np.linalg.norm(flr, axis=-1)
        bn = np.linalg.norm(blr, axis=-1)
        cos_fb = np.where(v4 & (fn > 1e-4) & (bn > 1e-4), np.sum(flr * blr, axis=-1) / np.maximum(fn * bn, 1e-6), 1.0)
        return v4, fn, bn, cos_fb

    v4, fn, bn, cos_fb = _compute_fb(pts_out, mask_out)

    # Case 1: Symmetric L<->R front-waist swap (e.g., 05_16 f60=233..262)
    swapped_f = np.zeros((T,), dtype=bool)
    p64 = pts_out.astype(np.float64)
    d_lflb = np.linalg.norm(p64[:, i_lf] - p64[:, i_lb], axis=-1)
    d_rfrb = np.linalg.norm(p64[:, i_rf] - p64[:, i_rb], axis=-1)
    d_lfrb = np.linalg.norm(p64[:, i_lf] - p64[:, i_rb], axis=-1)
    d_rflb = np.linalg.norm(p64[:, i_rf] - p64[:, i_lb], axis=-1)
    c1 = v4 & (cos_fb < -0.5) & (d_lfrb + d_rflb + 0.02 < d_lflb + d_rfrb) & (fn > 0.10)
    if np.any(c1):
        sw_idx = np.where(c1)[0]
        tmp = pts_out[sw_idx, i_lf].copy()
        pts_out[sw_idx, i_lf] = pts_out[sw_idx, i_rf]
        pts_out[sw_idx, i_rf] = tmp
        swapped_f[sw_idx] = True
        pel_swap_mask[sw_idx] = True
        n_swapped += int(sw_idx.size)
        # Mask adjacent pre/post-swap collapse frames (within 10 frames of a swap)
        for fi in range(T):
            if swapped_f[fi]:
                continue
            if np.any(swapped_f[max(0, fi - 10) : min(T, fi + 11)]):
                if v4[fi] and (fn[fi] < 0.09 or cos_fb[fi] < 0.65):
                    mask_out[fi, i_lf] = False
                    mask_out[fi, i_rf] = False
                    pel_swap_mask[fi] = True

    # Recompute after Case 1 swap
    v4, fn, bn, cos_fb = _compute_fb(pts_out, mask_out)

    # Case 2: Single-marker collision / jump (e.g., 122_68 RBWT jumping toward LFWT)
    c2_seed = v4 & (cos_fb < -0.3)
    if np.any(c2_seed):
        clean_f = v4 & (cos_fb > 0.6)
        waist_ids = [i_lf, i_rf, i_lb, i_rb]
        pair_list = [(a, b) for a in range(4) for b in range(a + 1, 4)]
        med_dists = np.zeros((len(pair_list),), dtype=np.float64)
        if clean_f.sum() >= 10:
            pc = pts_out[clean_f][:, waist_ids].astype(np.float64)
            for pi, (a, b) in enumerate(pair_list):
                med_dists[pi] = float(np.median(np.linalg.norm(pc[:, a] - pc[:, b], axis=-1)))
        # Expand contiguous cos_fb < 0.25 within +-10 frames of seed
        c2_mask = c2_seed.copy()
        s_idx = np.where(c2_seed)[0]
        for sf in s_idx.tolist():
            for d in (-1, 1):
                for step_k in range(1, 11):
                    k = sf + d * step_k
                    if 0 <= k < T and v4[k] and cos_fb[k] < 0.25:
                        c2_mask[k] = True
                    else:
                        break
        for fi in np.where(c2_mask)[0].tolist():
            pw = pts_out[fi, waist_ids].astype(np.float64)
            bad_local = set()
            if clean_f.sum() >= 10:
                per_m_err = np.zeros(4, dtype=np.float64)
                per_m_cnt = np.zeros(4, dtype=np.float64)
                for pi, (a, b) in enumerate(pair_list):
                    dist_ab = float(np.linalg.norm(pw[a] - pw[b]))
                    if dist_ab < 0.08:
                        bad_local.add(a)
                        bad_local.add(b)
                    dev = abs(dist_ab - med_dists[pi])
                    per_m_err[a] += dev
                    per_m_err[b] += dev
                    per_m_cnt[a] += 1
                    per_m_cnt[b] += 1
                mean_dev = per_m_err / np.maximum(per_m_cnt, 1.0)
                if np.max(mean_dev) > 0.07:
                    for wi in range(4):
                        if mean_dev[wi] > 0.07:
                            bad_local.add(wi)
            if not bad_local:
                bad_local = {0, 1, 2, 3}
            for wi in bad_local:
                mask_out[fi, waist_ids[wi]] = False
            pel_swap_mask[fi] = True
            n_swapped += 1

    return pts_out, mask_out, pel_swap_mask, n_swapped


def _smooth_stance_mask_1d(m: np.ndarray) -> np.ndarray:
    """Close 1-frame gaps and drop isolated 1-frame noise spikes in a boolean stance mask."""
    out = m.copy().astype(bool)
    if out.size < 3:
        return out
    # Fill 1-frame gap: T F T -> T T T
    out[1:-1] |= out[:-2] & out[2:]
    # Drop isolated 1-frame blip: F T F -> F F F
    isolated = np.zeros_like(out)
    isolated[1:-1] = out[1:-1] & (~out[:-2]) & (~out[2:])
    out[isolated] = False
    return out


def _extract_stance_mask_c3d(
    pts_work: np.ndarray,
    mask_c3d: np.ndarray,
    marker_names: list[str] | None,
    floor_y: float,
    fps: float = 60.0,
) -> np.ndarray | None:
    """Extract separate per-part `(T-1, 2, 2)` bool stance mask `[frame, side (L/R), part (ankle/toe)]` from aligned C3D.

    Keeping ankle/heel and toe stance separate ensures boxing pivots (toe planted while heel swings)
    never falsely pin the ankle or poison stance-speed diagnostics.
    """
    T = pts_work.shape[0]
    if marker_names is None or T < 3:
        return None
    im = {mn: mi for mi, mn in enumerate(marker_names)}
    stance = np.zeros((T - 1, 2, 2), dtype=bool)
    dt = 1.0 / max(fps, 1.0)
    any_found = False
    for side_i, (ank_names, toe_names) in enumerate((
        (("LANK", "LHEE"), ("LTOE", "LMT5")),
        (("RANK", "RHEE"), ("RTOE", "RMT5")),
    )):
        a_ids = [im[n] for n in ank_names if n in im]
        t_ids = [im[n] for n in toe_names if n in im]
        if not (a_ids or t_ids):
            continue
        any_found = True
        any_vis_a = np.zeros((T - 1,), dtype=bool)
        all_ok_a = np.ones((T - 1,), dtype=bool)
        for mi in a_ids:
            vb = mask_c3d[:-1, mi] & mask_c3d[1:, mi]
            vxz = np.linalg.norm(pts_work[1:, mi, [0, 2]] - pts_work[:-1, mi, [0, 2]], axis=-1) / dt
            low = pts_work[:-1, mi, 1] < (floor_y + 0.15)
            any_vis_a |= vb
            all_ok_a &= (~vb) | (low & (vxz < 0.12))
        cond_a = any_vis_a & all_ok_a
        any_vis_t = np.zeros((T - 1,), dtype=bool)
        all_ok_t = np.ones((T - 1,), dtype=bool)
        for mi in t_ids:
            vb = mask_c3d[:-1, mi] & mask_c3d[1:, mi]
            vxz = np.linalg.norm(pts_work[1:, mi, [0, 2]] - pts_work[:-1, mi, [0, 2]], axis=-1) / dt
            low = pts_work[:-1, mi, 1] < (floor_y + 0.09)
            any_vis_t |= vb
            all_ok_t &= (~vb) | (low & (vxz < 0.12))
        cond_t = any_vis_t & all_ok_t
        stance[:, side_i, 0] = _smooth_stance_mask_1d(cond_a)
        stance[:, side_i, 1] = _smooth_stance_mask_1d(cond_t)
    return stance if any_found else None


def _extract_stance_mask_pos(
    target_pos_b23: np.ndarray,
    floor_y: float,
    fps: float = 60.0,
) -> np.ndarray | None:
    """Extract separate per-part `(T-1, 2, 2)` bool stance mask `[frame, side (L/R), part (ankle/toe)]`."""
    T = target_pos_b23.shape[0]
    if T < 3:
        return None
    dt = 1.0 / max(fps, 1.0)
    stance = np.zeros((T - 1, 2, 2), dtype=bool)
    for side_i, (fi, ti) in enumerate(((17, 18), (21, 22))):
        vf = np.linalg.norm(target_pos_b23[1:, fi, [0, 2]] - target_pos_b23[:-1, fi, [0, 2]], axis=-1) / dt
        vt = np.linalg.norm(target_pos_b23[1:, ti, [0, 2]] - target_pos_b23[:-1, ti, [0, 2]], axis=-1) / dt
        low_f = target_pos_b23[:-1, fi, 1] < (floor_y + 0.15)
        low_t = target_pos_b23[:-1, ti, 1] < (floor_y + 0.09)
        stance[:, side_i, 0] = _smooth_stance_mask_1d(low_f & (vf < 0.12))
        stance[:, side_i, 1] = _smooth_stance_mask_1d(low_t & (vt < 0.12))
    return stance


def _measure_stance_foot_speed(wp_np: np.ndarray, stance_mask: np.ndarray | None, fps: float = 60.0) -> tuple[float, float]:
    """Return `(median_m_s, p95_m_s)` XZ speed across separately masked ankle and toe stance frames."""
    if stance_mask is None or int(stance_mask.sum()) < 5 or wp_np.shape[0] < 3:
        return 0.0, 0.0
    dt = 1.0 / max(fps, 1.0)
    vals = []
    for side_i, (fi, ti) in enumerate(((17, 18), (21, 22))):
        vf = np.linalg.norm(np.diff(wp_np[:, fi, [0, 2]], axis=0), axis=-1) / dt
        vt = np.linalg.norm(np.diff(wp_np[:, ti, [0, 2]], axis=0), axis=-1) / dt
        if stance_mask.ndim == 3:
            sa, st = stance_mask[:, side_i, 0], stance_mask[:, side_i, 1]
            if sa.any():
                vals.append(vf[sa])
            if st.any():
                vals.append(vt[st])
        else:
            sm = stance_mask[:, side_i]
            if sm.any():
                vals.append(np.maximum(vf[sm], vt[sm]))
    if not vals:
        return 0.0, 0.0
    all_v = np.concatenate(vals)
    return float(np.median(all_v)), float(np.percentile(all_v, 95))


def _compute_split_ee_av_and_jerk(
    aa_b23: np.ndarray,
    wp_np: np.ndarray,
    fps: float = 60.0,
) -> tuple[float, float, float, float, float, float, float]:
    """Return `(hand_av, hand_jerk, foot_av, foot_jerk, max_ee_av, max_jerk, p995_jerk)`."""
    T = aa_b23.shape[0]
    R_sm = axis_angle_to_mat(torch.from_numpy(aa_b23)).numpy()
    dt = 1.0 / max(fps, 1.0)

    def _av(jids: list[int]) -> float:
        if T < 2:
            return 0.0
        mx = 0.0
        for ji in jids:
            rel = np.einsum("fji,fjk->fik", R_sm[:-1, ji], R_sm[1:, ji])
            ang = np.degrees(np.arccos(np.clip((rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)))
            mx = max(mx, float(ang.max()) / dt)
        return mx

    hand_av = _av([10, 14])
    foot_av = _av([17, 21])
    if T >= 4:
        j3_h = np.linalg.norm(np.diff(wp_np[:, [10, 14]], n=3, axis=0), axis=-1) / (dt ** 3)
        j3_f = np.linalg.norm(np.diff(wp_np[:, [17, 21]], n=3, axis=0), axis=-1) / (dt ** 3)
        hand_jerk = float(j3_h.max())
        foot_jerk = float(j3_f.max())
        j3_all = np.concatenate([j3_h, j3_f], axis=1)
        p995_jerk = float(np.percentile(j3_all, 99.5))
    else:
        hand_jerk = foot_jerk = p995_jerk = 0.0
    return hand_av, hand_jerk, foot_av, foot_jerk, max(hand_av, foot_av), max(hand_jerk, foot_jerk), p995_jerk


def foot_contact_loss(
    jp: torch.Tensor,
    floor_y: float,
    ext_stance_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Anti-sliding penalty on BOTH ankle and toe XZ velocity + floor penetration penalty."""
    T = jp.shape[0]
    loss = torch.tensor(0.0, device=jp.device)
    for side_i, (fi, ti) in enumerate([(17, 18), (21, 22)]):
        # Penetration relative to ankle height (~0.072m) and toe height (~0.022m)
        loss = loss + F.relu((floor_y + 0.055) - jp[:, fi, 1]).pow(2).mean()
        loss = loss + F.relu((floor_y + 0.015) - jp[:, ti, 1]).pow(2).mean()
        if T >= 2:
            if ext_stance_mask is not None:
                if ext_stance_mask.ndim == 3:
                    ank_c = ext_stance_mask[:, side_i, 0]
                    toe_c = ext_stance_mask[:, side_i, 1]
                else:
                    ank_c = toe_c = ext_stance_mask[:, side_i]
            else:
                with torch.no_grad():
                    near_floor = (jp[:-1, fi, 1] < floor_y + 0.13) & (jp[:-1, ti, 1] < floor_y + 0.08)
                    v_xz = torch.linalg.norm(jp[1:, ti, [0, 2]] - jp[:-1, ti, [0, 2]], dim=-1) * 60.0
                    ank_c = toe_c = near_floor & (v_xz < 0.12)
            if ank_c.any():
                af = ank_c.float()
                slip_f = (jp[1:, fi, [0, 2]] - jp[:-1, fi, [0, 2]]).pow(2).sum(dim=-1)
                loss = loss + (slip_f * af).sum() / torch.clamp(af.sum(), min=1.0)
            if toe_c.any():
                tf = toe_c.float()
                slip_t = (jp[1:, ti, [0, 2]] - jp[:-1, ti, [0, 2]]).pow(2).sum(dim=-1)
                loss = loss + (slip_t * tf).sum() / torch.clamp(tf.sum(), min=1.0)
    return loss


# ---------------------------------------------------------------------------
# Neural Inference & Shared Marker Config Aggregation (DAMO AnchorSolver)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_soma_damo_on_clip(
    model: SomaDamo,
    cfg: SomaDamoConfig,
    pts_clip: np.ndarray,
    mask_clip: np.ndarray,
    device: str = "cuda:0",
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Run SOMA-DAMO over a full 60 fps C3D clip (T, M, 3), returning predictions."""
    T, M, _ = pts_clip.shape
    if M > cfg.n_max_markers:
        raise ValueError(f"Clip has {M} markers > n_max_markers={cfg.n_max_markers}")
    half = cfg.seq_len // 2
    Mp = cfg.n_max_markers

    pts_pad = np.zeros((T + 2 * half, Mp, 3), dtype=np.float32)
    msk_pad = np.zeros((T + 2 * half, Mp), dtype=bool)
    pts_pad[half : half + T, :M] = pts_clip
    msk_pad[half : half + T, :M] = mask_clip
    # Edge replicate pad
    pts_pad[:half, :M] = pts_clip[:1]
    pts_pad[half + T :, :M] = pts_clip[-1:]
    msk_pad[:half, :M] = mask_clip[:1]
    msk_pad[half + T :, :M] = mask_clip[-1:]

    jp_list, op_list, w_list, z_list, p6_list, rr_list, c_list = [], [], [], [], [], [], []
    for s in range(0, T, batch_size):
        e = min(T, s + batch_size)
        x = np.stack([pts_pad[i : i + cfg.seq_len] for i in range(s, e)], axis=0)
        mk = np.stack([msk_pad[i : i + cfg.seq_len] for i in range(s, e)], axis=0)
        xt = torch.from_numpy(x).to(device)
        mkt = torch.from_numpy(mk).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=("cuda" in device)):
            out = model(xt, mkt)
        jp_list.append(out["joint_probs"][:, :M].float().cpu().numpy())
        op_list.append(out["outlier_prob"][:, :M].float().cpu().numpy())
        w_list.append(out["lbs_weights"][:, :M].float().cpu().numpy())
        z_list.append(out["offsets"][:, :M].float().cpu().numpy())
        p6_list.append(out["poses_6d"].float().cpu().numpy())
        rr_list.append(out["root_rel_pos"].float().cpu().numpy())
        c_list.append(out["center_xyz"].float().cpu().numpy())

    return {
        "joint_probs": np.concatenate(jp_list, axis=0),     # (T, M, 23)
        "outlier_prob": np.concatenate(op_list, axis=0),    # (T, M)
        "lbs_weights": np.concatenate(w_list, axis=0),      # (T, M, 3)
        "offsets": np.concatenate(z_list, axis=0),          # (T, M, 3, 3)
        "poses_6d_nn": np.concatenate(p6_list, axis=0),     # (T, 23, 6)
        "transl_nn": np.concatenate(c_list, axis=0) + np.concatenate(rr_list, axis=0),  # (T, 3)
    }


def _build_b23_kinematic_neighbors(max_hops: int = 2) -> list[list[int]]:
    """Build undirected BFS kinematic neighborhood list (<= max_hops) for SOMA_BODY_23."""
    n = len(SOMA_BODY_23_PARENTS)
    adj: list[list[int]] = [[] for _ in range(n)]
    for j, p in enumerate(SOMA_BODY_23_PARENTS):
        if p >= 0:
            adj[j].append(p)
            adj[p].append(j)
    nbrs: list[list[int]] = []
    for src in range(n):
        visited = {src: 0}
        queue = [src]
        while queue:
            cur = queue.pop(0)
            d = visited[cur]
            if d >= max_hops:
                continue
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited[nxt] = d + 1
                    queue.append(nxt)
        nbrs.append(sorted(k for k in visited if k != src))
    return nbrs


_B23_NEIGHBORS_2HOP: list[list[int]] = _build_b23_kinematic_neighbors(max_hops=2)


def aggregate_shared_marker_config(
    nn_out: dict[str, np.ndarray],
    mask_clip: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """DAMO AnchorSolver principle: aggregate consistent per-clip (top3_j, W_shared, Z_shared) across inlier frames."""
    T, M, _ = nn_out["joint_probs"].shape
    out_p = nn_out["outlier_prob"]
    inlier = mask_clip & (out_p < 0.25)

    top3_j = np.zeros((M, 3), dtype=np.int64)
    w_shared = np.zeros((M, 3), dtype=np.float32)
    z_shared = np.zeros((M, 3, 3), dtype=np.float32)
    conf = (mask_clip.astype(np.float32) * np.clip(1.0 - out_p, 0.0, 1.0)).astype(np.float32)

    for m in range(M):
        use = inlier[:, m]
        if use.sum() < 5:
            use = mask_clip[:, m]
        if use.sum() == 0:
            w_shared[m] = [1.0, 0.0, 0.0]
            continue
        mean_jp = nn_out["joint_probs"][use, m].mean(axis=0)  # (23,)
        j0 = int(np.argmax(mean_jp))
        nbr_sorted = sorted(_B23_NEIGHBORS_2HOP[j0], key=lambda j: -float(mean_jp[j]))
        j1 = nbr_sorted[0] if len(nbr_sorted) >= 1 else j0
        j2 = nbr_sorted[1] if len(nbr_sorted) >= 2 else j0
        cand = np.array([j0, j1, j2], dtype=np.int64)
        top3_j[m] = cand
        # Prefer frames agreeing on primary joint to keep offset slot ordering consistent
        agree = use & (np.argmax(nn_out["joint_probs"][:, m], axis=-1) == j0)
        if agree.sum() < 3:
            agree = use
        wm = np.median(nn_out["lbs_weights"][agree, m], axis=0).astype(np.float64)
        if j1 == j0:
            wm[1] = 0.0
        if j2 == j0:
            wm[2] = 0.0
        ws = float(wm.sum())
        w_shared[m] = (wm / ws).astype(np.float32) if ws > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        zm = np.median(nn_out["offsets"][agree, m], axis=0)
        z_shared[m] = np.clip(zm, -0.40, 0.40).astype(np.float32)
    return top3_j, w_shared, z_shared, conf


def refit_offsets_least_squares(
    pts: np.ndarray,
    conf: np.ndarray,
    world_R: np.ndarray,
    world_p: np.ndarray,
    top3_j: np.ndarray,
    w_shared: np.ndarray,
    z_prior: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Robustly refit per-marker local offsets Z (M, 3, 3) given current FK transforms (subsampled)."""
    T, M, _ = pts.shape
    step = max(1, T // 240)
    fid = np.arange(0, T, step)
    P = pts[fid].astype(np.float64)
    C = conf[fid].astype(np.float64)
    R = world_R[fid].astype(np.float64)
    t = world_p[fid].astype(np.float64)
    z_out = z_prior.copy().astype(np.float64)
    m_rmse = np.full((M,), 999.0, dtype=np.float64)

    for m in range(M):
        use = C[:, m] > 0.3
        if use.sum() < 6:
            continue
        cand = top3_j[m]
        w = w_shared[m].astype(np.float64)
        Rc = R[use][:, cand]  # (K, 3, 3, 3)
        tc = t[use][:, cand]  # (K, 3, 3)
        pm = P[use, m]
        cw = np.sqrt(C[use, m])
        K = int(use.sum())
        b = ((pm - np.sum(w[None, :, None] * tc, axis=1)) * cw[:, None]).reshape(-1)
        A = ((Rc * w[None, :, None, None]) * cw[:, None, None, None]).transpose(0, 2, 1, 3).reshape(3 * K, 9)
        z0 = z_prior[m].astype(np.float64).reshape(-1)
        lam = 5e-2 * K
        z_sol = np.linalg.solve(A.T @ A + lam * np.eye(9), A.T @ b + lam * z0).reshape(3, 3)
        # Re-check residual with IRLS
        pred = np.sum(w[None, :, None] * (np.einsum("kcab,cb->kca", Rc, z_sol) + tc), axis=1)
        err = np.linalg.norm(pred - pm, axis=-1)
        inl = err < max(0.04, float(np.median(err)) * 2.5)
        if inl.sum() >= 6 and inl.sum() < K:
            Ki = int(inl.sum())
            Ai = A.reshape(K, 3, 9)[inl].reshape(3 * Ki, 9)
            bi = b.reshape(K, 3)[inl].reshape(3 * Ki)
            z_sol = np.linalg.solve(Ai.T @ Ai + 5e-2 * Ki * np.eye(9), Ai.T @ bi + 5e-2 * Ki * z0).reshape(3, 3)
            pred = np.sum(w[None, :, None] * (np.einsum("kcab,cb->kca", Rc, z_sol) + tc), axis=1)
            err = np.linalg.norm(pred - pm, axis=-1)
        z_out[m] = np.clip(z_sol, -0.45, 0.45)
        m_rmse[m] = float(np.sqrt(np.mean(err ** 2)) * 1000.0)
    return z_out.astype(np.float32), m_rmse.astype(np.float32)


def lbs_markers_torch(
    world_R: torch.Tensor,
    world_p: torch.Tensor,
    top3_j: torch.Tensor,
    w_shared: torch.Tensor,
    z_shared: torch.Tensor,
) -> torch.Tensor:
    """Predict (T, M, 3) markers from SOMA Body-23 FK transforms and shared LBS configuration."""
    T = world_R.shape[0]
    M = top3_j.shape[0]
    j_flat = top3_j.reshape(-1)  # (M*3,)
    Rm = world_R[:, j_flat].view(T, M, 3, 3, 3)
    pm = world_p[:, j_flat].view(T, M, 3, 3)
    pred = torch.sum(
        w_shared.unsqueeze(0).unsqueeze(-1) * (torch.einsum("tmcab,mcb->tmca", Rm, z_shared) + pm),
        dim=2,
    )
    return pred


# ---------------------------------------------------------------------------
# RTS Smoothing & Constant Floor Grounding
# ---------------------------------------------------------------------------

def apply_soma_rts_polish(
    poses_b23_aa: np.ndarray,
    transl: np.ndarray,
    spec: SOMARestSpec,
    fps: float = 60.0,
    strong_ee: bool = True,
    spike_guard: bool = False,
    mild_spike_guard: bool = False,
    arm_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply NVIDIA SOMA's built-in error-state SO(3) RTS smoother tuned for 60 fps.

    When `arm_only=True`, applies `spike_guard` smoothing strictly to arm/clavicle/hand joints
    `[7..14]` so fast punches (e.g., 14_01/02/03 boxing) never smear planted feet or root translation.
    """
    from soma.fitting.rts_smoothing import (
        RTSSmoothingGains,
        rts_smooth_euclidean,
        rts_smooth_rotations,
    )

    T = poses_b23_aa.shape[0]
    if T < 4:
        return poses_b23_aa.astype(np.float32), transl.astype(np.float32)

    R_t = axis_angle_to_mat(torch.from_numpy(poses_b23_aa).float())  # (T, 23, 3, 3)
    tr_t = torch.from_numpy(transl).float().unsqueeze(1)             # (T, 1, 3)

    if spike_guard:
        body_gains = RTSSmoothingGains(r_obs=0.035, q_pos=0.08, q_vel=9.0)
        ee_gains = RTSSmoothingGains(r_obs=0.14, q_pos=0.05, q_vel=7.0)
        tr_gains = RTSSmoothingGains(r_obs=0.035, q_pos=0.08, q_vel=9.0)
    elif mild_spike_guard:
        body_gains = RTSSmoothingGains(r_obs=0.012, q_pos=0.08, q_vel=18.0)
        ee_gains = RTSSmoothingGains(r_obs=0.06, q_pos=0.05, q_vel=10.0)
        tr_gains = RTSSmoothingGains(r_obs=0.012, q_pos=0.08, q_vel=18.0)
    else:
        # Crisper body/root smoothing to eliminate RTS-induced stance foot sliding
        body_gains = RTSSmoothingGains(r_obs=0.005, q_pos=0.08, q_vel=30.0)
        ee_gains = RTSSmoothingGains(r_obs=0.035, q_pos=0.05, q_vel=12.0) if strong_ee else body_gains
        tr_gains = RTSSmoothingGains(r_obs=0.003, q_pos=0.08, q_vel=35.0)

    if arm_only:
        arm_ids = [7, 8, 9, 10, 11, 12, 13, 14]
        R_arm = R_t[:, arm_ids].clone()
        j_gains_arm = {
            3: ee_gains,  # LeftHand (index inside arm_ids)
            7: ee_gains,  # RightHand
        }
        R_arm_sm = rts_smooth_rotations(R_arm, fps=fps, gains=body_gains, joint_gains=j_gains_arm)
        R_out = R_t.clone()
        R_out[:, arm_ids] = R_arm_sm
        return mat_to_axis_angle_np(R_out.numpy()).astype(np.float32), transl.astype(np.float32)

    j_gains = {
        B23_IDX["LeftHand"]: ee_gains,
        B23_IDX["RightHand"]: ee_gains,
        B23_IDX["LeftFoot"]: ee_gains,
        B23_IDX["RightFoot"]: ee_gains,
        B23_IDX["LeftToeBase"]: ee_gains,
        B23_IDX["RightToeBase"]: ee_gains,
    }
    R_sm = rts_smooth_rotations(R_t, fps=fps, gains=body_gains, joint_gains=j_gains)
    tr_sm = rts_smooth_euclidean(tr_t, fps=fps, gains=tr_gains)[:, 0]

    aa_sm = mat_to_axis_angle_np(R_sm.numpy()).astype(np.float32)
    return aa_sm, tr_sm.numpy().astype(np.float32)


def _taper_stance_1d(m_bool: np.ndarray, ramp: int = 3) -> np.ndarray:
    """Smooth binary stance mask with cosine taper over `ramp` frames inside run boundaries."""
    w = m_bool.astype(np.float32).copy()
    n = len(w)
    k = 0
    while k < n:
        if w[k] < 0.5:
            k += 1
            continue
        j = k
        while j < n and w[j] >= 0.5:
            j += 1
        r = min(ramp, (j - k) // 2)
        for i in range(r):
            val = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / (r + 1)))
            w[k + i] = val
            w[j - 1 - i] = val
        k = j
    return w


def polish_foot_contacts_post_rts(
    aa_b23_sm: np.ndarray,
    tr_sm: np.ndarray,
    sp_fin: np.ndarray,
    spec: SOMARestSpec,
    stance_mask: np.ndarray | None,
    *,
    device: str = "cuda:0",
    pts_c3d: np.ndarray | None = None,
    conf_c3d: np.ndarray | None = None,
    top3_j: np.ndarray | None = None,
    w_shared: np.ndarray | None = None,
    z_fin: np.ndarray | None = None,
    cmu_target_pos: np.ndarray | None = None,
    n_steps: int = 60,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Post-RTS leg-only stance foot-pinning polish (upper body [0..14] & root transl strictly frozen!)."""
    from soma.fitting.rts_smoothing import RTSSmoothingGains, rts_smooth_rotations

    if stance_mask is None or int(stance_mask.sum()) < 10 or aa_b23_sm.shape[0] < 6:
        return aa_b23_sm, tr_sm, False

    T = aa_b23_sm.shape[0]
    sp_t = torch.from_numpy(sp_fin.astype(np.float32)).to(device)
    R_orig_t = axis_angle_to_mat(torch.from_numpy(aa_b23_sm).to(device))
    tr_orig_t = torch.from_numpy(tr_sm.astype(np.float32)).to(device)
    with torch.no_grad():
        wr0, wp0, _ = body23_fk_torch(R_orig_t, tr_orig_t, spec, scale_params=sp_t)
    wp0_np = wp0.cpu().numpy()

    old_med, old_p95 = _measure_stance_foot_speed(wp0_np, stance_mask, fps=60.0)
    if old_med <= 0.055 and old_p95 <= 0.16:
        return aa_b23_sm, tr_sm, False

    old_hav, old_hjk, old_fav, old_fjk, _, _, _ = _compute_split_ee_av_and_jerk(aa_b23_sm, wp0_np, fps=60.0)

    use_c3d = (pts_c3d is not None) and (conf_c3d is not None) and (top3_j is not None) and (w_shared is not None) and (z_fin is not None)
    if use_c3d:
        leg_m_ids = np.where(top3_j[:, 0] >= 15)[0]
        if leg_m_ids.size > 0:
            pts_l_t = torch.from_numpy(pts_c3d[:, leg_m_ids]).to(device)
            conf_l_t = torch.from_numpy(conf_c3d[:, leg_m_ids]).to(device)
            top3_l_t = torch.from_numpy(top3_j[leg_m_ids]).to(device)
            w_l_t = torch.from_numpy(w_shared[leg_m_ids]).to(device)
            z_l_t = torch.from_numpy(z_fin[leg_m_ids]).to(device)
            with torch.no_grad():
                pred0 = lbs_markers_torch(wr0, wp0, torch.from_numpy(top3_j).to(device), torch.from_numpy(w_shared).to(device), torch.from_numpy(z_fin).to(device))
                ct_full = torch.from_numpy(conf_c3d > 0.25).to(device)
                pts_full = torch.from_numpy(pts_c3d).to(device)
                old_rmse_mm = float(torch.sqrt(((pred0 - pts_full).pow(2).sum(-1))[ct_full].mean()).item() * 1000.0) if ct_full.any() else 999.0
        else:
            use_c3d = False
            old_rmse_mm = 999.0
    else:
        old_rmse_mm = 999.0

    # Precompute separate cosine-tapered stance velocity masks & per-run median XZ anchors
    anchor_f_xz = np.zeros((T, 2, 2), dtype=np.float32)
    anchor_t_xz = np.zeros((T, 2, 2), dtype=np.float32)
    anchor_fw = np.zeros((T, 2), dtype=np.float32)
    anchor_tw = np.zeros((T, 2), dtype=np.float32)
    vw_a = np.zeros((T - 1, 2), dtype=np.float32)
    vw_t = np.zeros((T - 1, 2), dtype=np.float32)
    for side_i, (fi, ti) in enumerate(((17, 18), (21, 22))):
        sa = stance_mask[:, side_i, 0] if stance_mask.ndim == 3 else stance_mask[:, side_i]
        st = stance_mask[:, side_i, 1] if stance_mask.ndim == 3 else stance_mask[:, side_i]
        vw_a[:, side_i] = _taper_stance_1d(sa, ramp=3)
        vw_t[:, side_i] = _taper_stance_1d(st, ramp=3)
        for sm_p, j_i, anc_arr, w_arr in (
            (sa, fi, anchor_f_xz, anchor_fw),
            (st, ti, anchor_t_xz, anchor_tw),
        ):
            k = 0
            while k < T - 1:
                if not sm_p[k]:
                    k += 1
                    continue
                j = k
                while j < T - 1 and sm_p[j]:
                    j += 1
                anc_arr[k : j + 1, side_i] = np.median(wp0_np[k : j + 1, j_i, [0, 2]], axis=0)
                w_arr[k : j + 1, side_i] = _taper_stance_1d(np.ones(j + 1 - k, dtype=bool), ramp=3)
                k = j

    anc_f_t = torch.from_numpy(anchor_f_xz).to(device)
    anc_t_t = torch.from_numpy(anchor_t_xz).to(device)
    anc_fw_t = torch.from_numpy(anchor_fw).to(device)
    anc_tw_t = torch.from_numpy(anchor_tw).to(device)
    vw_a_t = torch.from_numpy(vw_a).to(device)
    vw_t_t = torch.from_numpy(vw_t).to(device)
    R_upper_frozen = R_orig_t[:, :15].detach()
    R_legs_prior = R_orig_t[:, 15:].detach()

    d6_legs = torch.nn.Parameter(mat_to_rot6d(R_legs_prior).clone())

    if cmu_target_pos is not None:
        leg_pairs = [(15, 16), (16, 17), (17, 18), (19, 20), (20, 21), (21, 22)]
        lp = [p for p, _ in leg_pairs]
        lc = [c for _, c in leg_pairs]
        tgt_p_t = torch.from_numpy(cmu_target_pos.astype(np.float32)).to(device)
        tgt_ldir = F.normalize(tgt_p_t[:, lc] - tgt_p_t[:, lp], dim=-1, eps=1e-6)
    else:
        lp = lc = []
        tgt_ldir = None

    opt = torch.optim.AdamW([d6_legs], lr=0.005, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.0005)
    y_down = torch.tensor([0.0, -1.0, 0.0], device=device)

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        R_legs = rot6d_to_mat(d6_legs)
        R_rel = torch.cat([R_upper_frozen, R_legs], dim=1)
        wr, wp, _ = body23_fk_torch(R_rel, tr_orig_t, spec, scale_params=sp_t)

        # Velocity-scaled (*60.0) cosine-tapered stance XZ velocity & anchor losses
        l_vel = torch.tensor(0.0, device=device)
        l_anc = torch.tensor(0.0, device=device)
        for side_i, (fi, ti) in enumerate(((17, 18), (21, 22))):
            ca_f = vw_a_t[:, side_i]
            ct_f = vw_t_t[:, side_i]
            if ca_f.sum() > 0:
                sf = ((wp[1:, fi, [0, 2]] - wp[:-1, fi, [0, 2]]) * 60.0).pow(2).sum(dim=-1)
                l_vel = l_vel + (sf * ca_f).sum() / torch.clamp(ca_f.sum(), min=1.0)
            if ct_f.sum() > 0:
                st = ((wp[1:, ti, [0, 2]] - wp[:-1, ti, [0, 2]]) * 60.0).pow(2).sum(dim=-1)
                l_vel = l_vel + (st * ct_f).sum() / torch.clamp(ct_f.sum(), min=1.0)
            afw = anc_fw_t[:, side_i]
            atw = anc_tw_t[:, side_i]
            if afw.sum() > 0:
                af = (wp[:, fi, [0, 2]] - anc_f_t[:, side_i]).pow(2).sum(dim=-1)
                l_anc = l_anc + (af * afw).sum() / torch.clamp(afw.sum(), min=1.0)
            if atw.sum() > 0:
                at = (wp[:, ti, [0, 2]] - anc_t_t[:, side_i]).pow(2).sum(dim=-1)
                l_anc = l_anc + (at * atw).sum() / torch.clamp(atw.sum(), min=1.0)

        l_data = torch.tensor(0.0, device=device)
        if use_c3d:
            pred_l = lbs_markers_torch(wr, wp, top3_l_t, w_l_t, z_l_t)
            hub = F.huber_loss(pred_l - pts_l_t, torch.zeros_like(pred_l), reduction="none", delta=0.025).sum(dim=-1)
            l_data = 40.0 * (hub * conf_l_t).sum() / torch.clamp(conf_l_t.sum(), min=1.0)
        elif tgt_ldir is not None:
            dp = F.normalize(wp[:, lc] - wp[:, lp], dim=-1, eps=1e-6)
            l_data = 12.0 * (1.0 - torch.sum(dp * tgt_ldir, dim=-1)).mean()

        # Leg-only anatomical barrier + smoothness + prior
        l_bar = torch.tensor(0.0, device=device)
        for ki in (16, 20):
            Rk = R_rel[:, ki]
            v = -Rk[:, :, 1]
            fl = torch.atan2(-v[:, 2], -v[:, 1])
            fl = torch.where(fl < -0.5 * math.pi, fl + 2.0 * math.pi, fl)
            sd = torch.asin(torch.clamp(v[:, 0], -0.9999, 0.9999))
            tw, _ = swing_twist_angles_torch(Rk, y_down)
            l_bar = l_bar + 25.0 * F.relu(math.radians(-2.0) - fl).pow(2).mean()
            l_bar = l_bar + 15.0 * F.relu(fl - math.radians(160.0)).pow(2).mean()
            l_bar = l_bar + 20.0 * F.relu(sd.abs() - math.radians(5.0)).pow(2).mean()
            l_bar = l_bar + 12.0 * F.relu(tw.abs() - math.radians(8.0)).pow(2).mean()
        for hi in (15, 19):
            tw, sw = swing_twist_angles_torch(R_rel[:, hi], y_down)
            sw_gate = torch.clamp((math.radians(105.0) - sw) / math.radians(30.0), 0.0, 1.0)
            l_bar = l_bar + 2.5 * (sw_gate * F.relu(tw.abs() - math.radians(85.0)).pow(2)).mean()
            l_bar = l_bar + 2.5 * F.relu(sw - math.radians(158.0)).pow(2).mean()

        l_rot_s, l_pos_s = temporal_smoothness_loss(R_rel, wp, ee_mult=3.0)
        l_prior = (R_legs - R_legs_prior).pow(2).mean()

        loss = (
            0.55 * l_vel
            + 12.0 * l_anc
            + l_data
            + 3.0 * l_bar
            + 1.5 * l_rot_s
            + 4.0 * l_pos_s
            + 1.0 * l_prior
        )
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        R_up_cpu = R_upper_frozen.cpu()
        R_lg_cpu = rot6d_to_mat(d6_legs).cpu()
        top3_t_eval = torch.from_numpy(top3_j).to(device) if use_c3d else None
        w_t_eval = torch.from_numpy(w_shared).to(device) if use_c3d else None
        z_t_eval = torch.from_numpy(z_fin).to(device) if use_c3d else None
        ct_full = torch.from_numpy(conf_c3d > 0.25).to(device) if use_c3d else None
        pts_full = torch.from_numpy(pts_c3d).to(device) if use_c3d else None
        for r_obs in (0.0010, 0.0025):
            g_leg = RTSSmoothingGains(r_obs=r_obs, q_pos=0.08, q_vel=40.0)
            R_lg_s = rts_smooth_rotations(R_lg_cpu, fps=60.0, gains=g_leg)
            R_new = torch.cat([R_up_cpu, R_lg_s], dim=1).numpy()
            aa_new = project_anatomical_hinges_np(mat_to_axis_angle_np(R_new).astype(np.float32))
            wr_n, wp_n, _ = body23_fk_torch(
                axis_angle_to_mat(torch.from_numpy(aa_new).to(device)),
                tr_orig_t,
                spec,
                scale_params=sp_t,
            )
            wp_n_np = wp_n.cpu().numpy()
            new_med, new_p95 = _measure_stance_foot_speed(wp_n_np, stance_mask, fps=60.0)
            new_hav, new_hjk, new_fav, new_fjk, _, _, _ = _compute_split_ee_av_and_jerk(aa_new, wp_n_np, fps=60.0)
            improved = (new_p95 < old_p95 - 0.01) or (new_med < old_med - 0.005)
            safe_jerk = (new_fjk <= max(old_fjk * 1.15, 2800.0)) and (new_fjk < 3400.0) and (new_hjk <= max(old_hjk * 1.05, 3400.0))
            safe_av = new_fav < 850.0 and new_hav < 950.0
            safe_rmse = True
            if use_c3d:
                pred_n = lbs_markers_torch(wr_n, wp_n, top3_t_eval, w_t_eval, z_t_eval)
                new_rmse_mm = float(torch.sqrt(((pred_n - pts_full).pow(2).sum(-1))[ct_full].mean()).item() * 1000.0) if ct_full.any() else 999.0
                safe_rmse = new_rmse_mm <= old_rmse_mm + 1.5
            if improved and safe_jerk and safe_av and safe_rmse:
                return aa_new, tr_sm, True

    return aa_b23_sm, tr_sm, False


def _apply_adaptive_rts_guard(
    aa_b23_sm: np.ndarray,
    tr_sm: np.ndarray,
    sp_t: torch.Tensor,
    spec: SOMARestSpec,
    device: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Limb-aware adaptive 2nd/3rd-pass RTS spike guard (exact same math/order across both solvers)."""
    rts_pass2 = False
    for pass_i in range(3):
        with torch.no_grad():
            _, wp_f, _ = body23_fk_torch(
                axis_angle_to_mat(torch.from_numpy(aa_b23_sm).to(device)),
                torch.from_numpy(tr_sm).to(device),
                spec,
                scale_params=sp_t,
            )
            wp_np = wp_f.cpu().numpy()
        _, _, f_av, f_jk, max_ee_av, max_jerk, _ = _compute_split_ee_av_and_jerk(aa_b23_sm, wp_np, fps=60.0)
        if pass_i < 2 and (max_ee_av > 950.0 or max_jerk > 3500.0):
            rts_pass2 = True
            use_arm_only = (f_av <= 850.0) and (f_jk <= 3200.0)
            use_mild = (pass_i == 0) and (max_ee_av <= 950.0) and (3500.0 < max_jerk <= 6500.0)
            aa_b23_sm, tr_sm = apply_soma_rts_polish(
                aa_b23_sm,
                tr_sm,
                spec,
                fps=60.0,
                strong_ee=True,
                spike_guard=not use_mild,
                mild_spike_guard=use_mild,
                arm_only=use_arm_only,
            )
            aa_b23_sm = project_anatomical_hinges_np(aa_b23_sm)
            continue
        break
    return aa_b23_sm, tr_sm, rts_pass2


def compute_constant_floor_shift(
    poses_77_aa: np.ndarray,
    transl: np.ndarray,
    scale_params: np.ndarray,
    soma_layer,
    device: str = "cuda:0",
) -> float:
    """Compute a single constant Y shift using real SOMALayer(lod='xlo') mesh vertices (zero per-frame jitter)."""
    T = poses_77_aa.shape[0]
    n_sample = min(T, 90)
    ids = np.linspace(0, T - 1, n_sample, dtype=np.int64)
    n_id = int(getattr(getattr(soma_layer, "identity_model", None), "num_identity_coeffs", 128))
    with torch.no_grad():
        id_c = torch.zeros(1, n_id, device=device)
        sp_t = torch.from_numpy(scale_params.astype(np.float32)).to(device).unsqueeze(0)
        soma_layer.prepare_identity(id_c, sp_t)
        out = soma_layer.pose(
            poses=torch.from_numpy(poses_77_aa[ids]).to(device),
            transl=torch.from_numpy(transl[ids]).to(device),
            apply_correctives=False,
        )
        min_ys = out["vertices"][:, :, 1].min(dim=1).values.cpu().numpy()
    return float(np.percentile(min_ys, 2.0))


# ---------------------------------------------------------------------------
# Solver Mode 1: C3D + SOMA-DAMO Neural Hybrid Optimizer
# ---------------------------------------------------------------------------

def solve_c3d_neural_hybrid(
    pts_c3d: np.ndarray,
    mask_c3d: np.ndarray,
    damo_model: SomaDamo,
    damo_cfg: SomaDamoConfig,
    spec: SOMARestSpec,
    soma_layer,
    *,
    init_poses_b23_aa: np.ndarray | None = None,
    init_transl: np.ndarray | None = None,
    init_scale_params: np.ndarray | None = None,
    hand_glitch_mask: np.ndarray | None = None,
    limb_glitch_mask: np.ndarray | None = None,
    pelvis_glitch_mask: np.ndarray | None = None,
    head_inverted: bool = False,
    optimize_scales: bool = False,
    align_marker_names: list[str] | None = None,
    n_steps: int = 180,
    neutral_hand_swing: bool = False,
    hips_tilt_comp_deg: float = 0.0,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Solve a 60 fps C3D clip (with optional cleaned ASF/AMC warm start) using SOMA-DAMO + GPU FK."""
    t0 = time.time()
    use_pure_nn = (init_poses_b23_aa is None) or (init_transl is None)
    trim_lead = 0
    trim_tail = 0
    if use_pure_nn:
        good_f = mask_c3d.sum(axis=1) >= 10
        if good_f.any():
            good_idx = np.where(good_f)[0]
            first_good = int(good_idx[0])
            last_good = int(good_idx[-1])
            trim_lead = first_good
            trim_tail = mask_c3d.shape[0] - 1 - last_good
            pts_c3d = pts_c3d[first_good : last_good + 1]
            mask_c3d = mask_c3d[first_good : last_good + 1]

    # Repair C3D pelvis marker L<->R swaps & collisions BEFORE kinematic teleport gate
    # (prevents 05_16's 0.255m LFWT swap jump from getting masked as a teleport!)
    pts_c3d, mask_c3d, pelvis_swap_mask, pelvis_swaps_repaired = repair_c3d_pelvis_marker_swaps(
        pts_c3d, mask_c3d, align_marker_names
    )

    # Physical C3D outlier pre-filter (body radius, 1-frame spikes, extreme teleports)
    mask_orig = mask_c3d.copy()
    mask_c3d, phys_out = filter_c3d_outliers_kinematic(pts_c3d, mask_c3d)
    phys_outlier_frac = float(phys_out[mask_orig].mean()) if mask_orig.any() else 0.0
    pts_c3d = np.where(mask_c3d[..., None], pts_c3d, 0.0).astype(np.float32)

    T, M, _ = pts_c3d.shape
    pel_gl = pelvis_swap_mask.copy()
    if pelvis_glitch_mask is not None and len(pelvis_glitch_mask) == T:
        pel_gl = pel_gl | pelvis_glitch_mask.astype(bool)
    nn_out = run_soma_damo_on_clip(damo_model, damo_cfg, pts_c3d, mask_c3d, device=device)
    top3_j, w_shared, z_shared, conf = aggregate_shared_marker_config(nn_out, mask_c3d)

    n_vicon_match = 0
    if use_pure_nn and align_marker_names is not None:
        n_vicon_match = sum(1 for mn in align_marker_names if mn in VICON41_TO_B23_PRIMARY)
        if n_vicon_match >= 25:
            for m_i, mn in enumerate(align_marker_names):
                if mn in VICON41_TO_B23_PRIMARY:
                    new_j = VICON41_TO_B23_PRIMARY[mn]
                    if top3_j[m_i, 0] != new_j:
                        z_shared[m_i, 0] = 0.0
                    top3_j[m_i, 0] = new_j
                    w_shared[m_i] = [1.0, 0.0, 0.0]

    # Neural pose initialization (decoded cleanly via rot6d -> SO(3))
    with torch.no_grad():
        R_nn = rot6d_to_mat(torch.from_numpy(nn_out["poses_6d_nn"]).to(device)).cpu().numpy()
    tr_nn = nn_out["transl_nn"].astype(np.float32)

    nn_frame_w = np.ones((T,), dtype=np.float32)
    ovr_mask = np.zeros((T,), dtype=bool)
    low_vis_f = np.zeros((T,), dtype=bool)
    amc_prox_outlier_frac = 0.0
    palm_inv_frames = 0
    hm_eff = hand_glitch_mask.copy() if hand_glitch_mask is not None else np.zeros((T, 2), dtype=bool)
    lm_eff = limb_glitch_mask.copy() if limb_glitch_mask is not None else np.zeros((T, 4), dtype=bool)
    n_pole_fixed = 0
    sp_base = init_scale_params.astype(np.float32).copy() if init_scale_params is not None else np.ones(len(spec.scale_param_names), dtype=np.float32)
    vicon_pure = bool(use_pure_nn and align_marker_names is not None and n_vicon_match >= 25)
    # Initialize purely from neural pose (C3D-only) or hybrid (keep Stage-1 body/legs/arms)
    if use_pure_nn:
        R_init = R_nn.copy()
        tr_init = tr_nn.copy()
        # Smooth noisy neural frame-to-frame init slightly before optimizing
        aa_tmp = mat_to_axis_angle_np(R_init).astype(np.float32)
        aa_tmp, tr_init = apply_soma_rts_polish(aa_tmp, tr_init, spec, fps=60.0, strong_ee=False)
        R_init = axis_angle_to_mat(torch.from_numpy(aa_tmp)).numpy()
        # Shift C3D + tr_init so frame-0 faces +Z and sits near XZ origin
        if init_poses_b23_aa is None:
            fwd0 = R_init[0, 0, :, 2]
            yaw0 = math.atan2(float(fwd0[0]), float(fwd0[2]))
            c, s = math.cos(-yaw0), math.sin(-yaw0)
            Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
            pts_work = np.einsum("ij,tmj->tmi", Ry, pts_c3d).astype(np.float32)
            pts_work = np.where(mask_c3d[..., None], pts_work, 0.0)
            tr_init = (tr_init @ Ry.T).astype(np.float32)
            R_init[:, 0] = np.einsum("ij,tjk->tik", Ry, R_init[:, 0])
            R_nn[:, 0] = np.einsum("ij,tjk->tik", Ry, R_nn[:, 0])
            tr_nn = (tr_nn @ Ry.T).astype(np.float32)
            xz0 = tr_init[0, [0, 2]].copy()
            pts_work[:, :, 0] -= xz0[0]
            pts_work[:, :, 2] -= xz0[1]
            pts_work = np.where(mask_c3d[..., None], pts_work, 0.0)
            tr_init[:, 0] -= xz0[0]
            tr_init[:, 2] -= xz0[1]
            tr_nn[:, 0] -= xz0[0]
            tr_nn[:, 2] -= xz0[1]
        else:
            pts_work = pts_c3d.copy()

        # Override upright-biased neural init on inverted/tilted acrobatic frames using Vicon pelvis/chest frame
        if align_marker_names is not None and n_vicon_match >= 25:
            R_hips_c3d, p_pelvis, pel_ok = estimate_hips_from_vicon_pelvis(pts_work, mask_c3d, align_marker_names)
            tr_rel = np.einsum("tij,tij->t", R_hips_c3d, R_nn[:, 0])
            ang_pel = np.arccos(np.clip((tr_rel - 1.0) * 0.5, -1.0, 1.0))
            ovr = pel_ok & (ang_pel > math.radians(25.0))
            if ovr.any():
                ovr_mask = ovr
                R_init[ovr, 0] = R_hips_c3d[ovr]
                tr_init[ovr] = p_pelvis[ovr]
                R_init[ovr, 1:] = np.eye(3, dtype=np.float32)
                nn_frame_w[ovr] = 0.0
                aa_tmp = mat_to_axis_angle_np(R_init).astype(np.float32)
                aa_tmp, tr_init = apply_soma_rts_polish(aa_tmp, tr_init, spec, fps=60.0, strong_ee=False)
                R_init = axis_angle_to_mat(torch.from_numpy(aa_tmp)).numpy()
    else:
        R_init = axis_angle_to_mat(torch.from_numpy(init_poses_b23_aa)).numpy()
        tr_init = init_transl.astype(np.float32).copy()
        # Align C3D to bootstrap SOMA frame using rigid yaw + 3D translation
        if align_marker_names is not None:
            from prepare_soma_damo_data import align_c3d_to_soma_rigid_yaw_t
            sp0 = torch.from_numpy(sp_base).to(device)
            with torch.no_grad():
                _, s_jp, _ = body23_fk_torch(
                    torch.from_numpy(R_init).to(device),
                    torch.from_numpy(tr_init).to(device), spec, scale_params=sp0
                )
            pts_work, Ry_al, t_al, _ = align_c3d_to_soma_rigid_yaw_t(
                pts_c3d, mask_c3d, align_marker_names, s_jp.cpu().numpy(), exclude_head=head_inverted
            )
            # Align neural predictions into the same frame FIRST so amc_far checks SomaDamo agreement!
            R_nn[:, 0] = np.einsum("ij,tjk->tik", Ry_al, R_nn[:, 0])
            tr_nn = (tr_nn @ Ry_al.T + t_al).astype(np.float32)

            # Repair paired-Vicon 180-deg knee-pole-vector flips BEFORE amc_far so smooth C3D knee markers survive!
            n_vicon_p_early = sum(1 for mn in align_marker_names if mn in VICON41_TO_B23_PRIMARY)
            if n_vicon_p_early >= 25:
                pole_mask, n_pole_fixed = repair_paired_vicon_knee_pole_flips(
                    R_init, tr_init, pts_work, mask_c3d, align_marker_names, spec, sp_base
                )
                if n_pole_fixed > 0:
                    pole_mask_dil = np.zeros_like(pole_mask)
                    for s_i in (0, 1):
                        for sh in range(-3, 4):
                            if sh == 0:
                                pole_mask_dil[:, s_i] |= pole_mask[:, s_i]
                            elif sh > 0:
                                pole_mask_dil[sh:, s_i] |= pole_mask[:-sh, s_i]
                            else:
                                pole_mask_dil[:sh, s_i] |= pole_mask[-sh:, s_i]
                    lm_eff[:, :2] |= pole_mask_dil
                    with torch.no_grad():
                        _, s_jp, _ = body23_fk_torch(
                            torch.from_numpy(R_init).to(device),
                            torch.from_numpy(tr_init).to(device), spec, scale_params=sp0
                        )

            # Paired-AMC proximity outlier gating gated by SomaDamo agreement:
            # Keeps clean C3D markers when raw AMC flipped a limb (e.g., 05_05),
            # while still rejecting true ghost/inter-actor markers (d_amc > 0.35 AND (d_nn > 0.30 | out_p > 0.35)).
            s_jp_np = s_jp.cpu().numpy()
            with torch.no_grad():
                _, nn_jp, _ = body23_fk_torch(
                    torch.from_numpy(R_nn).to(device),
                    torch.from_numpy(tr_nn).to(device),
                    spec,
                    scale_params=sp0,
                )
                nn_jp_np = nn_jp.cpu().numpy()
            d_amc = np.linalg.norm(pts_work[:, :, None, :] - s_jp_np[:, None, :, :], axis=-1).min(axis=-1)
            d_nn = np.linalg.norm(pts_work[:, :, None, :] - nn_jp_np[:, None, :, :], axis=-1).min(axis=-1)
            gl_any = np.zeros((T, 1), dtype=bool)
            if lm_eff.any():
                gl_any |= lm_eff.any(axis=1)[:, None]
            if pel_gl.any():
                gl_any |= pel_gl[:, None]
            if gl_any.any():
                amc_far_clean = (~gl_any) & mask_c3d & (d_amc > 0.35)
                amc_far_gl = gl_any & mask_c3d & (d_amc > 0.35) & ((d_nn > 0.30) | (nn_out["outlier_prob"] > 0.35))
                amc_far = amc_far_clean | amc_far_gl
            else:
                amc_far = mask_c3d & (d_amc > 0.35)
            if head_inverted:
                from prepare_soma_damo_data import HEAD_ALIGN_MARKERS
                for mi, mn in enumerate(align_marker_names):
                    if mn in HEAD_ALIGN_MARKERS:
                        amc_far[:, mi] = False
            if amc_far.any():
                amc_prox_outlier_frac = float(amc_far[mask_c3d].mean()) if mask_c3d.any() else 0.0
                mask_c3d = mask_c3d & (~amc_far)
                pts_work = np.where(mask_c3d[..., None], pts_work, 0.0).astype(np.float32)
                conf = np.where(mask_c3d, conf, 0.0).astype(np.float32)
            # On glitched-limb / pelvis frames (e.g. 05_05 kick, 05_16 pelvis swap, 111_21 knee pole), boost clean C3D markers
            if gl_any.any():
                keep_boost = gl_any & mask_c3d & (d_amc <= 0.35)
                if lm_eff[:, :2].any():
                    for s_i, leg_names in (
                        (0, ("LTHI", "LKNE", "LSHN", "LANK", "LHEE", "LTOE", "LMT5")),
                        (1, ("RTHI", "RKNE", "RSHN", "RANK", "RHEE", "RTOE", "RMT5")),
                    ):
                        if lm_eff[:, s_i].any():
                            leg_m_ids = [mi for mi, mn in enumerate(align_marker_names) if mn in leg_names]
                            for lmi in leg_m_ids:
                                keep_boost[:, lmi] |= lm_eff[:, s_i] & mask_c3d[:, lmi]
                if pel_gl.any():
                    pel_m_ids = [mi for mi, mn in enumerate(align_marker_names) if mn in ("LFWT", "RFWT", "LBWT", "RBWT", "LASI", "RASI", "LPSI", "RPSI")]
                    if pel_m_ids:
                        for pmi in pel_m_ids:
                            keep_boost[:, pmi] |= pel_gl & mask_c3d[:, pmi]
                conf = np.where(keep_boost, np.maximum(conf, 0.85), conf).astype(np.float32)

            # C3D Palm Inversion Detector (verified on 02_01/05_05=0%, 111_07=80%, 126_02=61%, 126_07=67%):
            # Normal Vicon radial-ulnar vector satisfies (LWRA-LWRB)·(+LeftHand_Y) > 0, (RWRA-RWRB)·(-RightHand_Y) > 0.
            with torch.no_grad():
                s_wr, _, _ = body23_fk_torch(
                    axis_angle_to_mat(torch.from_numpy(init_poses_b23_aa).to(device)),
                    torch.from_numpy(init_transl).to(device), spec, scale_params=sp0
                )
                s_wr_np = s_wr.cpu().numpy()
            for side_i, (a_nm, b_nm, j_i, y_sgn) in enumerate((
                ("LWRA", "LWRB", B23_IDX["LeftHand"], 1.0),
                ("RWRA", "RWRB", B23_IDX["RightHand"], -1.0),
            )):
                if a_nm in align_marker_names and b_nm in align_marker_names:
                    ia = align_marker_names.index(a_nm)
                    ib = align_marker_names.index(b_nm)
                    vb = mask_c3d[:, ia] & mask_c3d[:, ib]
                    if vb.any():
                        dv = pts_work[vb, ia] - pts_work[vb, ib]
                        dn = np.linalg.norm(dv, axis=-1, keepdims=True)
                        ok_d = dn[:, 0] > 0.02
                        if ok_d.any():
                            dv_u = dv[ok_d] / dn[ok_d]
                            hand_y = y_sgn * s_wr_np[vb][ok_d, j_i, :, 1]
                            inv_local = np.sum(dv_u * hand_y, axis=-1) < -0.25
                            vb_idx = np.where(vb)[0][ok_d]
                            hm_eff[vb_idx[inv_local], side_i] = True
                            palm_inv_frames += int(inv_local.sum())

            # Paired volume-exit occlusion guard (e.g., Subject 138 clips exiting/re-entering camera volume)
            n_vis_f = mask_c3d.sum(axis=1)
            lv = n_vis_f < max(24, int(0.60 * M))
            if lv.any() and (~lv).sum() >= 15:
                low_vis_f = lv
                mask_c3d[low_vis_f] = False
                pts_work[low_vis_f] = 0.0
                conf[low_vis_f] = 0.0
                nn_frame_w = np.where(low_vis_f, 4.0, 1.0).astype(np.float32)
        else:
            pts_work = pts_c3d.copy()

        # For head_inverted clips, keep Stage-1 body/legs/arms and override ONLY Neck1, Neck2, Head (4, 5, 6)
        if head_inverted:
            R_init[:, 4:7] = R_nn[:, 4:7]
        # Keep Stage-1 cleanly SLERP-repaired R_init (plus repaired knee-pole frames) on lm_eff frames
        # (do NOT overwrite with R_nn, which confuses 1.75m ballet kicks with hands!);
        # prior_w_tj is lowered to 0.02 below so clean C3D markers drive the limb directly.
        # Override flagged wrist/palm glitch frames with neural pose init!
        if hm_eff[:, 0].any():
            R_init[hm_eff[:, 0], B23_IDX["LeftHand"]] = R_nn[hm_eff[:, 0], B23_IDX["LeftHand"]]
        if hm_eff[:, 1].any():
            R_init[hm_eff[:, 1], B23_IDX["RightHand"]] = R_nn[hm_eff[:, 1], B23_IDX["RightHand"]]

    # Disambiguate inverted/twisted knees & elbows geometrically on pure Vicon-41 C3D clips
    n_limbs_disambig = 0
    if vicon_pure and align_marker_names is not None:
        n_limbs_disambig = disambiguate_limbs_from_vicon(
            R_init, tr_init, pts_work, mask_c3d, align_marker_names, ovr_mask, spec, sp_base
        )
        if n_limbs_disambig > 0:
            aa_tmp = mat_to_axis_angle_np(R_init).astype(np.float32)
            aa_tmp = project_anatomical_hinges_np(aa_tmp)
            aa_tmp, tr_init = apply_soma_rts_polish(aa_tmp, tr_init, spec, fps=60.0, strong_ee=False)
            R_init = axis_angle_to_mat(torch.from_numpy(aa_tmp)).numpy()

    # For standard Vicon-41 pure-C3D clips (e.g. Subject 144 acrobatics/kicks), use kinematic
    # jump-based confidence instead of upright-biased neural outlier probabilities.
    jump_mask = np.zeros_like(mask_c3d, dtype=bool)
    if vicon_pure and T >= 2:
        dp = np.linalg.norm(np.diff(pts_work, axis=0), axis=-1)
        both = mask_c3d[1:] & mask_c3d[:-1]
        j_step = both & (dp > 0.18)  # > 10.8 m/s physical spike at 60 fps
        jump_mask[1:] |= j_step
        jump_mask[:-1] |= j_step
        conf = np.where(mask_c3d, np.where(jump_mask, 0.1, 1.0), 0.0).astype(np.float32)

    # Clean initial ToeBase pose onto 1-DOF hinge BEFORE fitting z_ref so crooked toes never bake into offsets
    for ti in (18, 22):
        Rt = R_init[:, ti].astype(np.float64)
        v_fwd = Rt[:, :, 2]
        pitch_d = np.degrees(np.arctan2(-v_fwd[:, 1], v_fwd[:, 2]))
        if use_pure_nn and pitch_d.size > 0:
            med_p = float(np.median(pitch_d))
            spread_p = float(np.percentile(pitch_d, 90) - np.percentile(pitch_d, 10))
            if abs(med_p) > 25.0 and spread_p < 12.0:
                pitch_d = pitch_d - med_p
        pitch_c = np.radians(np.clip(pitch_d, -45.0, 15.0))
        R_init[:, ti] = _rot_x_np(pitch_c).astype(np.float32)

    # Optionally strip static wrist swing (keep pronation/supination twist only) BEFORE fitting z_ref
    if neutral_hand_swing:
        for hd_i, ax_list in ((10, [1.0, 0.0, 0.0]), (14, [-1.0, 0.0, 0.0])):
            a_h = np.asarray(ax_list, dtype=np.float64)
            _, phi_h, _ = _swing_twist_np(R_init[:, hd_i].astype(np.float64), a_h)
            R_init[:, hd_i] = Rotation.from_rotvec(phi_h[:, None] * a_h[None, :]).as_matrix().astype(np.float32)

    # Rigid subject-level Hips pitch compensation (ASF/AMC-backed clips ONLY; never pure-C3D)
    if (not use_pure_nn) and abs(hips_tilt_comp_deg) > 1e-4:
        R_init = apply_hips_tilt_compensation_np(R_init, hips_tilt_comp_deg)

    # First least-squares refit of local offsets Z against initial FK transforms!
    with torch.no_grad():
        wr0, wp0, _ = body23_fk_torch(
            torch.from_numpy(R_init).to(device),
            torch.from_numpy(tr_init).to(device),
            spec,
            scale_params=torch.from_numpy(sp_base).to(device),
        )
        wr0_np, wp0_np = wr0.cpu().numpy(), wp0.cpu().numpy()
    if vicon_pure and ovr_mask.any() and (~ovr_mask).sum() >= 30:
        conf_init_z = np.where(ovr_mask[:, None], 0.0, conf)
    else:
        conf_init_z = conf
    z_ref, m_rmse0 = refit_offsets_least_squares(pts_work, conf_init_z, wr0_np, wp0_np, top3_j, w_shared, z_shared)
    # Hybrid safeguard: on paired clips with unusual poses (e.g., prone swimming 126_01/07,
    # hanging 01_14, yoga 111_41, crawling/lay-down 111_03/111_12), if neural LBS assignment yields
    # poor initial RMSE, fall back to geometry-based label-agnostic LBS assignment with Vicon-41 side/region guard.
    n_vicon_paired = (
        sum(1 for mn in align_marker_names if mn in VICON41_TO_B23_PRIMARY)
        if align_marker_names is not None
        else 0
    )
    ok_init = m_rmse0[m_rmse0 < 900.0]
    med_init_rmse = float(np.median(ok_init)) if ok_init.size else 999.0
    p80_init_rmse = float(np.percentile(ok_init, 80)) if ok_init.size else 999.0
    max_init_rmse = float(ok_init.max()) if ok_init.size else 0.0
    used_geom_lbs_fallback = False
    fb_conf_floor = 0.55 if n_vicon_paired >= 25 else 0.1
    if (not use_pure_nn) and (med_init_rmse > 28.0 or p80_init_rmse > 45.0 or max_init_rmse > 70.0):
        from prepare_soma_damo_data import fit_lbs_gt_label_agnostic
        gfit = fit_lbs_gt_label_agnostic(pts_work, mask_c3d, wr0_np, wp0_np)
        g_all = gfit["marker_rmse_mm"]
        g_valid = g_all[g_all < 900.0]
        g_med = float(np.median(g_valid)) if g_valid.size else 999.0
        g_n_good = int((g_valid < 120.0).sum())
        if g_med < med_init_rmse - 3.0 and g_n_good >= 20:
            top3_j = gfit["top3_joints"].astype(np.int64)
            w_shared = gfit["lbs_weights"].astype(np.float32)
            z_ref = gfit["local_offsets"].astype(np.float32)
            m_rmse0 = g_all.astype(np.float32)
            conf = (mask_c3d.astype(np.float32) * gfit["gt_inlier_mask"].astype(np.float32))
            conf = np.where(mask_c3d & (conf < 0.5), fb_conf_floor, conf).astype(np.float32)
            used_geom_lbs_fallback = True
        else:
            replaced_any = False
            for m in range(M):
                if m_rmse0[m] > 45.0 and g_all[m] < min(95.0, m_rmse0[m] - 15.0):
                    top3_j[m] = gfit["top3_joints"][m].astype(np.int64)
                    w_shared[m] = gfit["lbs_weights"][m].astype(np.float32)
                    z_ref[m] = gfit["local_offsets"][m].astype(np.float32)
                    m_rmse0[m] = float(g_all[m])
                    cm = mask_c3d[:, m].astype(np.float32) * gfit["gt_inlier_mask"][:, m].astype(np.float32)
                    conf[:, m] = np.where(mask_c3d[:, m] & (cm < 0.5), fb_conf_floor, cm).astype(np.float32)
                    replaced_any = True
            if replaced_any:
                used_geom_lbs_fallback = True

    # Protect paired Vicon-41 LBS assignments against cross-side / cross-region mis-attachments
    # (e.g., 111_03 RSHO->LeftShoulder, LKNE->LeftFoot, 111_12 RKNE->RightLeg/LTHI->LeftShin)
    if (not use_pure_nn) and n_vicon_paired >= 25 and align_marker_names is not None:
        left_leg_s = {15, 16, 17, 18}
        right_leg_s = {19, 20, 21, 22}
        left_arm_s = {7, 8, 9, 10}
        right_arm_s = {11, 12, 13, 14}
        left_any_s = left_leg_s | left_arm_s
        right_any_s = right_leg_s | right_arm_s
        upper_s = {0, 1, 2, 3, 4, 5, 6} | left_arm_s | right_arm_s
        lower_s = left_leg_s | right_leg_s
        prox_leg_mk = {"LTHI", "LKNE", "RTHI", "RKNE"}
        fixed_any_vicon = False
        for m, mn in enumerate(align_marker_names):
            pj = VICON41_TO_B23_PRIMARY.get(mn)
            if pj is None:
                continue
            j0 = int(top3_j[m, 0])
            bad_side = (mn.startswith("L") and j0 in right_any_s) or (mn.startswith("R") and mn != "RBAC" and j0 in left_any_s)
            bad_region = (pj in upper_s and j0 in lower_s) or (pj in lower_s and j0 in upper_s)
            bad_knee = (mn in prox_leg_mk and j0 in (17, 18, 21, 22))
            if bad_side or bad_region or bad_knee:
                nbrs = _B23_NEIGHBORS_2HOP[pj]
                top3_j[m] = [pj, nbrs[0] if len(nbrs) >= 1 else pj, nbrs[1] if len(nbrs) >= 2 else pj]
                w_shared[m] = [1.0, 0.0, 0.0]
                z_ref[m] = 0.0
                fixed_any_vicon = True
        if fixed_any_vicon:
            z_ref, m_rmse0 = refit_offsets_least_squares(pts_work, conf_init_z, wr0_np, wp0_np, top3_j, w_shared, z_ref)

    # Re-evaluate median initial RMSE after guards
    ok_init = m_rmse0[m_rmse0 < 900.0]
    med_init_rmse = float(np.median(ok_init)) if ok_init.size else 999.0

    # Downweight persistently bad markers (>12 cm RMSE initially) only when warm-started
    bad_m = m_rmse0 > 120.0
    conf_work = conf.copy()
    if (not use_pure_nn) and bad_m.any() and (~bad_m).sum() >= 20:
        conf_work[:, bad_m] *= 0.1

    eff_opt_scales = bool(optimize_scales or ((not use_pure_nn) and med_init_rmse > 35.0))
    sc_reg_w = 0.5 if optimize_scales else 2.0
    sc_lo = 0.78 if optimize_scales else 0.75
    dz_lim = 0.06 if ((not use_pure_nn) and med_init_rmse > 35.0) else 0.04

    # GPU tensors
    pts_t = torch.from_numpy(pts_work).to(device)
    conf_t = torch.from_numpy(conf_work).to(device)
    top3_t = torch.from_numpy(top3_j).to(device)
    w_t = torch.from_numpy(w_shared).to(device)
    z_prior_t = torch.from_numpy(z_ref).to(device)
    R_nn_t = torch.from_numpy(R_nn).to(device)
    R_prior_t = R_nn_t if use_pure_nn else torch.from_numpy(R_init).to(device)
    tr_init_t = torch.from_numpy(tr_init).to(device)
    low_vis_t = torch.from_numpy(low_vis_f).to(device)
    has_low_vis_paired = (not use_pure_nn) and bool(low_vis_f.any())
    nn_frame_w_t = torch.from_numpy(nn_frame_w).to(device)
    prior_w_tj = torch.ones((T, 23), dtype=torch.float32, device=device)
    # Unfreeze CMU's frozen clavicles so Kimodo scapulohumeral rhythm + C3D markers articulate them naturally
    prior_w_tj[:, 7] = 0.02
    prior_w_tj[:, 11] = 0.02
    if not use_pure_nn:
        if pel_gl.any():
            pel_t = torch.from_numpy(pel_gl).to(device)
            for ji in (0, 1, 2, 3, 15, 16, 19, 20):
                prior_w_tj[pel_t, ji] = 0.02
        if lm_eff.any():
            lm_t = torch.from_numpy(lm_eff).to(device)
            for m_i, joints_pair in ((0, (15, 16)), (1, (19, 20)), (2, (8, 9)), (3, (12, 13))):
                if lm_t[:, m_i].any():
                    for ji in joints_pair:
                        prior_w_tj[lm_t[:, m_i], ji] = 0.02
        hm_t = torch.from_numpy(hm_eff).to(device)
        if hm_t[:, 0].any():
            prior_w_tj[hm_t[:, 0], B23_IDX["LeftHand"]] = 0.02
        if hm_t[:, 1].any():
            prior_w_tj[hm_t[:, 1], B23_IDX["RightHand"]] = 0.02
    d6_p = torch.nn.Parameter(mat_to_rot6d(torch.from_numpy(R_init).to(device)).clone())
    tr_p = torch.nn.Parameter(torch.from_numpy(tr_init).to(device).clone())
    dz_p = torch.nn.Parameter(torch.zeros_like(z_prior_t))

    body_sc_ids = spec.body_scale_indices
    sc_delta_p = torch.nn.Parameter(torch.zeros(len(body_sc_ids), device=device))
    sp_base_t = torch.from_numpy(sp_base).to(device)

    params = [
        {"params": [d6_p], "lr": 0.025},
        {"params": [tr_p], "lr": 0.020},
        {"params": [dz_p], "lr": 0.005},
    ]
    if eff_opt_scales:
        params.append({"params": [sc_delta_p], "lr": 0.005})
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.002)

    # Estimate floor Y from lowest valid marker percentile
    valid_pts_y = pts_work[mask_c3d, 1]
    est_floor_y = float(np.percentile(valid_pts_y, 1.0)) if valid_pts_y.size else 0.0
    ext_stance_np = _extract_stance_mask_c3d(pts_work, mask_c3d, align_marker_names, est_floor_y, fps=60.0)
    ext_stance_t = torch.from_numpy(ext_stance_np).to(device) if ext_stance_np is not None else None

    # Iterative 2-phase optimization with mid-run offset refit + IRLS reweighting + knee-flip escape
    for step in range(n_steps):
        if vicon_pure and step == 60:
            # Zero-error 180-deg thigh-twist branch flip escape if any knee remains hyperextended < -8 deg
            with torch.no_grad():
                Rm = rot6d_to_mat(d6_p)
                D_y = torch.diag(torch.tensor([-1.0, 1.0, -1.0], device=device))
                flipped_any = False
                for leg_i, shin_i in ((15, 16), (19, 20)):
                    Rk = Rm[:, shin_i]
                    v = -Rk[:, :, 1]
                    flex = torch.atan2(-v[:, 2], -v[:, 1])
                    bad_k = flex < math.radians(-8.0)
                    if bad_k.any():
                        Rm[bad_k, leg_i] = torch.matmul(Rm[bad_k, leg_i], D_y)
                        Rm[bad_k, shin_i] = torch.matmul(D_y, Rm[bad_k, shin_i])
                        flipped_any = True
                if flipped_any:
                    d6_p.copy_(mat_to_rot6d(Rm))

        if step == 45 or (eff_opt_scales and not use_pure_nn and step == 100) or (use_pure_nn and n_steps >= 200 and step == 120):
            # Mid-run IRLS + LS offset refit from improved pose!
            with torch.no_grad():
                Rm = rot6d_to_mat(d6_p)
                sp_cur = sp_base_t.clone()
                if eff_opt_scales:
                    sp_cur[body_sc_ids] = torch.clamp(sp_base_t[body_sc_ids] + sc_delta_p, sc_lo, 1.30)
                wr, wp, _ = body23_fk_torch(Rm, tr_p, spec, scale_params=sp_cur)
                z_new, _ = refit_offsets_least_squares(
                    pts_work, conf_work, wr.cpu().numpy(), wp.cpu().numpy(), top3_j, w_shared, z_ref
                )
                z_prior_t.copy_(torch.from_numpy(z_new).to(device))
                dz_p.zero_()
                # Re-weight transient outlier frames via residual
                pred_m = lbs_markers_torch(wr, wp, top3_t, w_t, z_prior_t)
                err_m = torch.linalg.norm(pred_m - pts_t, dim=-1)
                if vicon_pure:
                    irls_floor = 0.25 if step == 45 else 0.08
                    irls = torch.clamp(0.03 / torch.clamp(err_m, min=0.03), min=irls_floor, max=1.0)
                else:
                    irls = torch.clamp(0.025 / torch.clamp(err_m, min=0.025), min=0.02, max=1.0)
                conf_t = torch.from_numpy(conf_work).to(device) * irls

        opt.zero_grad(set_to_none=True)
        R_rel = rot6d_to_mat(d6_p)
        sp_cur = sp_base_t.clone()
        if eff_opt_scales:
            sp_cur[body_sc_ids] = torch.clamp(sp_base_t[body_sc_ids] + sc_delta_p, sc_lo, 1.30)
        wr, wp, _ = body23_fk_torch(R_rel, tr_p, spec, scale_params=sp_cur)

        z_use = z_prior_t + (torch.clamp(dz_p, -dz_lim, dz_lim) if step >= 45 else 0.0)
        pred_m = lbs_markers_torch(wr, wp, top3_t, w_t, z_use)

        # Confidence-weighted Huber marker reprojection loss
        diff_m = pred_m - pts_t
        hub = F.huber_loss(diff_m, torch.zeros_like(diff_m), reduction="none", delta=0.025).sum(dim=-1)
        loss_marker = (hub * conf_t).sum() / torch.clamp(conf_t.sum(), min=1.0)

        # Gentle pose prior (per-frame, per-joint weights so glitched limbs & frozen clavicles release cleanly!)
        diff_r = (R_rel - R_prior_t).pow(2).mean(dim=(2, 3))  # (T, 23)
        loss_nn = ((diff_r * prior_w_tj).mean(dim=1) * nn_frame_w_t).mean()
        loss_lowvis_tr = F.mse_loss(tr_p[low_vis_t], tr_init_t[low_vis_t]) if has_low_vis_paired else torch.tensor(0.0, device=device)
        loss_dz = dz_p.pow(2).mean()
        loss_sc = sc_delta_p.pow(2).mean()

        l_rot_t, l_pos_t = temporal_smoothness_loss(R_rel, wp, ee_mult=2.5)
        l_anat = anatomical_barrier_loss(R_rel, spec)
        l_clav = clavicle_scapulohumeral_loss(R_rel)
        l_foot = foot_contact_loss(wp, est_floor_y, ext_stance_mask=ext_stance_t)
        foot_w = 1.5 if step < 45 else 6.0

        # Weight marker strongly; keep temporal jerk clean
        nn_weight = (0.30 if step < 45 else 0.02) if use_pure_nn else 0.18
        loss = (
            120.0 * loss_marker
            + nn_weight * loss_nn
            + (5.0 * loss_lowvis_tr if has_low_vis_paired else 0.0)
            + 2.0 * loss_dz
            + (sc_reg_w * loss_sc if eff_opt_scales else 0.0)
            + 0.45 * l_rot_t
            + 0.85 * l_pos_t
            + 3.0 * l_anat
            + 0.8 * l_clav
            + foot_w * l_foot
        )
        if neutral_hand_swing:
            l_hand_sw = torch.tensor(0.0, device=device)
            for h_i, h_ax in ((10, [1.0, 0.0, 0.0]), (14, [-1.0, 0.0, 0.0])):
                _, h_sw = swing_twist_angles_torch(R_rel[:, h_i], torch.tensor(h_ax, device=device))
                l_hand_sw = l_hand_sw + h_sw.pow(2).mean()
            loss = loss + 4.5 * l_hand_sw
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        R_fin = rot6d_to_mat(d6_p).cpu().numpy()
        tr_fin = tr_p.cpu().numpy().astype(np.float32)
        sp_fin = sp_base.copy()
        if eff_opt_scales:
            sp_fin[body_sc_ids] = np.clip(sp_base[body_sc_ids] + sc_delta_p.cpu().numpy(), sc_lo, 1.30)
        z_fin = (z_prior_t + torch.clamp(dz_p, -dz_lim, dz_lim)).cpu().numpy()

    # Polish with crisp SOMA error-state SO(3) RTS smoother + hard anatomical hinge safety projection
    aa_b23 = mat_to_axis_angle_np(R_fin).astype(np.float32)
    aa_b23_sm, tr_sm = apply_soma_rts_polish(aa_b23, tr_fin, spec, fps=60.0, strong_ee=True)
    aa_b23_sm = project_anatomical_hinges_np(aa_b23_sm)

    # Limb-aware adaptive 2nd/3rd-pass RTS spike guard (arm_only when feet are already clean!)
    aa_b23_sm, tr_sm, rts_pass2 = _apply_adaptive_rts_guard(
        aa_b23_sm, tr_sm, torch.from_numpy(sp_fin).to(device), spec, device
    )

    # Post-RTS leg-only stance foot-pinning polish (upper body [0..14] strictly frozen!)
    aa_b23_sm, tr_sm, post_foot_lock = polish_foot_contacts_post_rts(
        aa_b23_sm, tr_sm, sp_fin, spec, ext_stance_np,
        device=device,
        pts_c3d=pts_work, conf_c3d=conf_work,
        top3_j=top3_j, w_shared=w_shared, z_fin=z_fin,
        n_steps=60,
    )

    # Embed into full 77 joints and apply single constant floor shift from real SOMALayer mesh
    poses_77 = body23_to_full77_aa(aa_b23_sm, spec)
    floor_shift = compute_constant_floor_shift(poses_77, tr_sm, sp_fin, soma_layer, device=device)
    tr_sm[:, 1] -= floor_shift
    pts_work_g = pts_work.copy()
    pts_work_g[:, :, 1] -= floor_shift

    # Compute final verified metrics
    with torch.no_grad():
        wr_f, wp_f, rg_d = body23_fk_torch(
            axis_angle_to_mat(torch.from_numpy(aa_b23_sm).to(device)),
            torch.from_numpy(tr_sm).to(device),
            spec,
            scale_params=torch.from_numpy(sp_fin).to(device),
        )
        pred_m_f = lbs_markers_torch(wr_f, wp_f, top3_t, w_t, torch.from_numpy(z_fin).to(device))
        err_f = (pred_m_f - torch.from_numpy(pts_work_g).to(device)).norm(dim=-1).cpu().numpy()
        wp_np = wp_f.cpu().numpy()
        rg_d_np = rg_d.cpu().numpy()
    _, _, _, _, max_ee_av, max_jerk, p995_jerk = _compute_split_ee_av_and_jerk(aa_b23_sm, wp_np, fps=60.0)
    st_med, st_p95 = _measure_stance_foot_speed(wp_np, ext_stance_np, fps=60.0)

    hinge_m = compute_hinge_metrics_np(aa_b23_sm, spec=spec)
    upper_m = compute_upper_body_metrics_np(aa_b23_sm)
    valid_inlier = (mask_c3d & (~jump_mask)) if vicon_pure else (mask_c3d & (nn_out["outlier_prob"] < 0.5))
    marker_rmse_mm = float(np.sqrt(np.mean(err_f[valid_inlier] ** 2)) * 1000.0) if valid_inlier.any() else 999.0
    marker_p95_mm = float(np.percentile(err_f[valid_inlier], 95) * 1000.0) if valid_inlier.any() else 999.0
    marker_all_rmse_mm = float(np.sqrt(np.mean(err_f[mask_c3d] ** 2)) * 1000.0) if mask_c3d.any() else 999.0
    head_dot_up = float(np.median(np.sum(rg_d_np[:, 6, :, 1] * rg_d_np[:, 3, :, 1], axis=-1)))

    # Body mean outlier fraction
    out_frac = float(np.mean(nn_out["outlier_prob"][mask_c3d] > 0.5)) if mask_c3d.any() else 0.0

    return {
        "poses_77_aa": poses_77,
        "transl": tr_sm,
        "scale_params": sp_fin,
        "joints_b23": wp_np,
        "solver_mode": "c3d_neural_pure" if use_pure_nn else ("c3d_neural_override" if head_inverted else "c3d_neural_hybrid"),
        "metrics": {
            "marker_rmse_inlier_mm": round(marker_rmse_mm, 2),
            "marker_p95_inlier_mm": round(marker_p95_mm, 2),
            "marker_rmse_all_mm": round(marker_all_rmse_mm, 2),
            "outlier_frac": round(out_frac, 4),
            "phys_outlier_frac": round(phys_outlier_frac, 4),
            "amc_prox_outlier_frac": round(amc_prox_outlier_frac, 4),
            "palm_inv_frames_detected": int(palm_inv_frames),
            "pelvis_swaps_repaired": int(pelvis_swaps_repaired),
            "knee_pole_flips_repaired": int(n_pole_fixed),
            "head_dot_up": round(head_dot_up, 3),
            "max_ee_ang_vel_deg_s": round(max_ee_av, 1),
            "max_ee_pos_jerk_m_s3": round(max_jerk, 2),
            "p995_ee_pos_jerk_m_s3": round(p995_jerk, 2),
            "stance_foot_med_m_s": round(st_med, 4),
            "stance_foot_p95_m_s": round(st_p95, 4),
            "post_rts_foot_lock_applied": bool(post_foot_lock),
            **hinge_m,
            **upper_m,
            "geom_lbs_fallback": used_geom_lbs_fallback,
            "rts_pass2_guard": rts_pass2,
            "hips_tilt_comp_deg": round(float(hips_tilt_comp_deg if not use_pure_nn else 0.0), 2),
            "trimmed_leading_frames": int(trim_lead),
            "trimmed_trailing_frames": int(trim_tail),
            "solve_time_sec": round(time.time() - t0, 2),
        },
        "pts_aligned_grounded": pts_work_g,
        "mask": mask_c3d,
        "outlier_prob": nn_out["outlier_prob"],
    }


# ---------------------------------------------------------------------------
# Solver Mode 2: ASF/AMC GPU Temporal Optimizer (for AMC-only clips)
# ---------------------------------------------------------------------------

def solve_asf_amc_temporal(
    poses_b23_aa: np.ndarray,
    transl_init: np.ndarray,
    target_rg_b23: np.ndarray,
    cmu_target_pos: np.ndarray,
    scale_params: np.ndarray,
    spec: SOMARestSpec,
    soma_layer,
    *,
    hand_glitch_mask: np.ndarray | None = None,
    limb_glitch_mask: np.ndarray | None = None,
    pelvis_glitch_mask: np.ndarray | None = None,
    n_steps: int = 120,
    hips_tilt_comp_deg: float = 0.0,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """GPU-batched differentiable FK refinement for AMC-only clips with temporal jerk & anatomical barriers."""
    t0 = time.time()
    T = poses_b23_aa.shape[0]
    sp_t = torch.from_numpy(scale_params.astype(np.float32)).to(device)
    R_init_np = axis_angle_to_mat(torch.from_numpy(poses_b23_aa)).numpy()
    tgt_rg_work = target_rg_b23.astype(np.float32).copy()
    if abs(hips_tilt_comp_deg) > 1e-4:
        R_init_np = apply_hips_tilt_compensation_np(R_init_np, hips_tilt_comp_deg)
        R_fix = _rot_x_np(np.array(math.radians(hips_tilt_comp_deg), dtype=np.float64)).astype(np.float32)
        tgt_rg_work[:, 0] = np.einsum("tij,jk->tik", tgt_rg_work[:, 0], R_fix)
    R_init_t = torch.from_numpy(R_init_np).to(device)
    d6_p = torch.nn.Parameter(mat_to_rot6d(R_init_t).clone())
    tr_p = torch.nn.Parameter(torch.from_numpy(transl_init.astype(np.float32)).to(device).clone())

    tgt_rg_t = torch.from_numpy(tgt_rg_work).to(device)      # (T, 23, 3, 3)
    cmu_p_t = torch.from_numpy(cmu_target_pos.astype(np.float32)).to(device)      # (T, 23, 3)

    # Limb target unit directions
    lp_ids = [p for p, _ in LIMB_BONE_PAIRS_B23]
    lc_ids = [c for _, c in LIMB_BONE_PAIRS_B23]
    tgt_dirs_t = F.normalize(cmu_p_t[:, lc_ids] - cmu_p_t[:, lp_ids], dim=-1, eps=1e-6)

    # Per-frame, per-joint rotation weights (lower weight on repaired wrist glitch frames!)
    rot_w = torch.ones(T, 23, device=device)
    # Exclude Neck1/Neck2 slightly so chord/smoothness wins over internal ASF zig-zag
    rot_w[:, 4] = 0.45
    rot_w[:, 5] = 0.45
    # Unfreeze CMU's frozen clavicles so Kimodo scapulohumeral rhythm drives them smoothly
    rot_w[:, 7] = 0.05
    rot_w[:, 11] = 0.05
    if pelvis_glitch_mask is not None and len(pelvis_glitch_mask) == T and pelvis_glitch_mask.any():
        pm_t = torch.from_numpy(pelvis_glitch_mask.astype(bool)).to(device)
        for ji in (0, 1, 2, 3):
            rot_w[pm_t, ji] = 0.15
    if limb_glitch_mask is not None:
        lm_t = torch.from_numpy(limb_glitch_mask).to(device)
        for m_i, joints_pair in ((0, (15, 16)), (1, (19, 20)), (2, (8, 9)), (3, (12, 13))):
            if lm_t[:, m_i].any():
                for ji in joints_pair:
                    rot_w[lm_t[:, m_i], ji] = 0.15
    if hand_glitch_mask is not None:
        hm = torch.from_numpy(hand_glitch_mask).to(device)
        rot_w[:, B23_IDX["LeftHand"]] = torch.where(hm[:, 0], torch.full((T,), 0.15, device=device), torch.ones(T, device=device))
        rot_w[:, B23_IDX["RightHand"]] = torch.where(hm[:, 1], torch.full((T,), 0.15, device=device), torch.ones(T, device=device))

    # Pelvis-relative scaled target positions
    with torch.no_grad():
        _, wp0, _ = body23_fk_torch(R_init_t, tr_p, spec, scale_params=sp_t)
        est_floor_y = float(torch.quantile(torch.minimum(wp0[:, 18, 1], wp0[:, 22, 1]), 0.02).item()) - 0.02
    ext_stance_np = _extract_stance_mask_pos(cmu_target_pos, est_floor_y, fps=60.0)
    ext_stance_t = torch.from_numpy(ext_stance_np).to(device) if ext_stance_np is not None else None
    hip_xz_t = cmu_p_t[:, 0, [0, 2]]
    tgt_rel_t = cmu_p_t - cmu_p_t[:, :1]

    opt = torch.optim.AdamW([
        {"params": [d6_p], "lr": 0.025},
        {"params": [tr_p], "lr": 0.020},
    ], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.002)

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        R_rel = rot6d_to_mat(d6_p)
        _, wp, rg_delta = body23_fk_torch(R_rel, tr_p, spec, scale_params=sp_t)

        d_pred = F.normalize(wp[:, lc_ids] - wp[:, lp_ids], dim=-1, eps=1e-6)
        loss_dir = (1.0 - torch.sum(d_pred * tgt_dirs_t, dim=-1)).mean()
        loss_rot = ((rg_delta - tgt_rg_t).pow(2).sum(dim=(-1, -2)) * rot_w).sum() / torch.clamp(rot_w.sum(), min=1.0)
        loss_pos = F.smooth_l1_loss(wp - wp[:, :1], tgt_rel_t, beta=0.05)
        loss_xz = F.mse_loss(wp[:, 0, [0, 2]], hip_xz_t)

        l_rot_t, l_pos_t = temporal_smoothness_loss(R_rel, wp, ee_mult=2.5)
        l_anat = anatomical_barrier_loss(R_rel, spec)
        l_clav = clavicle_scapulohumeral_loss(R_rel)
        l_foot = foot_contact_loss(wp, est_floor_y, ext_stance_mask=ext_stance_t)

        loss = (
            12.0 * loss_dir
            + 5.0 * loss_rot
            + 1.0 * loss_pos
            + 8.0 * loss_xz
            + 0.45 * l_rot_t
            + 0.90 * l_pos_t
            + 3.0 * l_anat
            + 0.8 * l_clav
            + 4.0 * l_foot
        )
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        R_fin = rot6d_to_mat(d6_p).cpu().numpy()
        tr_fin = tr_p.cpu().numpy().astype(np.float32)

    # Crisp SOMA SO(3) error-state RTS polish + hard anatomical hinge safety projection
    aa_b23 = mat_to_axis_angle_np(R_fin).astype(np.float32)
    aa_b23_sm, tr_sm = apply_soma_rts_polish(aa_b23, tr_fin, spec, fps=60.0, strong_ee=True)
    aa_b23_sm = project_anatomical_hinges_np(aa_b23_sm)

    # Limb-aware adaptive 2nd/3rd-pass RTS spike guard
    aa_b23_sm, tr_sm, rts_pass2 = _apply_adaptive_rts_guard(aa_b23_sm, tr_sm, sp_t, spec, device)

    # Post-RTS leg-only stance foot-pinning polish (upper body [0..14] strictly frozen!)
    aa_b23_sm, tr_sm, post_foot_lock = polish_foot_contacts_post_rts(
        aa_b23_sm, tr_sm, scale_params, spec, ext_stance_np,
        device=device,
        cmu_target_pos=cmu_target_pos,
        n_steps=60,
    )

    poses_77 = body23_to_full77_aa(aa_b23_sm, spec)
    floor_shift = compute_constant_floor_shift(poses_77, tr_sm, scale_params, soma_layer, device=device)
    tr_sm[:, 1] -= floor_shift

    with torch.no_grad():
        R_sm_t = axis_angle_to_mat(torch.from_numpy(aa_b23_sm).to(device))
        _, wp_f, rg_d = body23_fk_torch(R_sm_t, torch.from_numpy(tr_sm).to(device), spec, scale_params=sp_t)
        d_pred_f = F.normalize(wp_f[:, lc_ids] - wp_f[:, lp_ids], dim=-1, eps=1e-6)
        limb_err_deg = float(torch.rad2deg(torch.acos(torch.clamp((d_pred_f * tgt_dirs_t).sum(dim=-1), -1.0, 1.0))).mean().item())
        wp_np = wp_f.cpu().numpy()
        rg_d_np = rg_d.cpu().numpy()
    _, _, _, _, max_ee_av, max_jerk, p995_jerk = _compute_split_ee_av_and_jerk(aa_b23_sm, wp_np, fps=60.0)
    st_med, st_p95 = _measure_stance_foot_speed(wp_np, ext_stance_np, fps=60.0)
    head_dot_up = float(np.median(np.sum(rg_d_np[:, 6, :, 1] * rg_d_np[:, 3, :, 1], axis=-1)))
    hinge_m = compute_hinge_metrics_np(aa_b23_sm, spec=spec)
    upper_m = compute_upper_body_metrics_np(aa_b23_sm)

    return {
        "poses_77_aa": poses_77,
        "transl": tr_sm,
        "scale_params": scale_params.astype(np.float32),
        "joints_b23": wp_np,
        "solver_mode": "asf_amc_temporal",
        "metrics": {
            "limb_dir_err_deg": round(limb_err_deg, 2),
            "head_dot_up": round(head_dot_up, 3),
            "max_ee_ang_vel_deg_s": round(max_ee_av, 1),
            "max_ee_pos_jerk_m_s3": round(max_jerk, 2),
            "p995_ee_pos_jerk_m_s3": round(p995_jerk, 2),
            "stance_foot_med_m_s": round(st_med, 4),
            "stance_foot_p95_m_s": round(st_p95, 4),
            "post_rts_foot_lock_applied": bool(post_foot_lock),
            **hinge_m,
            **upper_m,
            "hips_tilt_comp_deg": round(float(hips_tilt_comp_deg), 2),
            "rts_pass2_guard": rts_pass2,
            "solve_time_sec": round(time.time() - t0, 2),
        },
    }
