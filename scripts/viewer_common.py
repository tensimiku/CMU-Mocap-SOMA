#!/usr/bin/env python3
"""Shared pure-NumPy/SciPy helpers for CMU-Mocap-SOMA offline viewer & MP4 renderer.

Zero torch / CUDA / py-soma-x imports so `compare_viewer.py` stays lightweight.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

ALIGN_LANDMARKS: dict[str, str] = {
    "LFWT": "Hips", "RFWT": "Hips", "LBWT": "Hips", "RBWT": "Hips",
    "LASI": "Hips", "RASI": "Hips", "LPSI": "Hips", "RPSI": "Hips",
    "C7": "Chest", "T10": "Chest", "CLAV": "Chest", "STRN": "Chest",
    "LFHD": "Head", "RFHD": "Head", "LBHD": "Head", "RBHD": "Head",
    "LSHO": "LeftArm", "RSHO": "RightArm",
    "LELB": "LeftForeArm", "RELB": "RightForeArm",
    "LWRA": "LeftHand", "LWRB": "LeftHand", "RWRA": "RightHand", "RWRB": "RightHand",
    "LKNE": "LeftShin", "RKNE": "RightShin",
    "LANK": "LeftFoot", "RANK": "RightFoot",
    "LTOE": "LeftToeBase", "RTOE": "RightToeBase",
}

CMU_LEFT = frozenset({
    "lhipjoint", "lfemur", "ltibia", "lfoot", "ltoes",
    "lclavicle", "lhumerus", "lradius", "lwrist", "lhand", "lfingers", "lthumb",
})
CMU_RIGHT = frozenset({
    "rhipjoint", "rfemur", "rtibia", "rfoot", "rtoes",
    "rclavicle", "rhumerus", "rradius", "rwrist", "rhand", "rfingers", "rthumb",
})


def _dir_contains_ext(p: Path, ext: str) -> bool:
    if not (p.exists() and p.is_dir()):
        return False
    low = ext.lower()
    for _, _, files in os.walk(p):
        if any(fn.lower().endswith(low) for fn in files):
            return True
    return False


def find_asf_root(root: Path, hint: str = "") -> Path | None:
    """Locate raw CMU ASF/AMC directory relative to repo root (no machine-specific paths)."""
    cands: list[Path] = []
    if hint:
        cands.append(Path(hint))
    cands.extend([
        root / "data" / "cmu_raw" / "extracted" / "all_asfamc" / "subjects",
        root / "data" / "cmu_raw" / "extracted",
        root.parent / "data" / "cmu_raw" / "extracted" / "all_asfamc" / "subjects",
        root.parent / "data" / "cmu_raw" / "extracted",
    ])
    for p in cands:
        if _dir_contains_ext(p, ".amc"):
            return p
    return None


def find_c3d_root(root: Path, hint: str = "") -> Path | None:
    """Locate raw CMU C3D directory relative to repo root (verifying `.c3d` files exist)."""
    cands: list[Path] = []
    if hint:
        cands.append(Path(hint))
    cands.extend([
        root / "data" / "cmu_raw" / "c3d",
        root / "data" / "cmu_raw" / "extracted",
        root.parent / "data" / "cmu_raw" / "c3d",
        root.parent / "data" / "cmu_raw" / "extracted",
    ])
    for p in cands:
        if _dir_contains_ext(p, ".c3d"):
            return p
    return None


def repair_static_pelvis_swap_np(
    pts: np.ndarray,
    mask: np.ndarray,
    marker_names: list[str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect and swap static whole-clip pelvis L<->R inversions (e.g., CMU `89_03`)."""
    if marker_names is None or pts.shape[0] < 10:
        return pts, mask
    im = {mn: mi for mi, mn in enumerate(marker_names)}
    i_lf = im.get("LFWT", im.get("LASI"))
    i_rf = im.get("RFWT", im.get("RASI"))
    i_lb = im.get("LBWT", im.get("LPSI"))
    i_rb = im.get("RBWT", im.get("RPSI"))
    i_strn, i_t10, i_lsho, i_rsho = im.get("STRN"), im.get("T10"), im.get("LSHO"), im.get("RSHO")
    req = (i_lf, i_rf, i_lb, i_rb, i_strn, i_t10, i_lsho, i_rsho)
    if any(x is None for x in req):
        return pts, mask
    assert i_lf is not None and i_rf is not None and i_lb is not None and i_rb is not None
    assert i_strn is not None and i_t10 is not None and i_lsho is not None and i_rsho is not None

    v8 = (
        mask[:, i_lf] & mask[:, i_rf] & mask[:, i_lb] & mask[:, i_rb]
        & mask[:, i_strn] & mask[:, i_t10] & mask[:, i_lsho] & mask[:, i_rsho]
    )
    if int(v8.sum()) < 10:
        return pts, mask
    p8 = pts[v8].astype(np.float64)
    fwd = p8[:, i_strn] - p8[:, i_t10]
    up = 0.5 * (p8[:, i_lsho] + p8[:, i_rsho]) - 0.5 * (p8[:, i_lf] + p8[:, i_rf])
    left_ch = np.cross(up, fwd)
    left_ch /= np.maximum(np.linalg.norm(left_ch, axis=-1, keepdims=True), 1e-8)

    def _med_cos_left(ia: int, ib: int) -> float:
        dv = p8[:, ia] - p8[:, ib]
        dv /= np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-8)
        return float(np.median(np.sum(dv * left_ch, axis=-1)))

    if _med_cos_left(i_lsho, i_rsho) > 0.5 and _med_cos_left(i_lf, i_rf) < -0.5 and _med_cos_left(i_lb, i_rb) < -0.5:
        pts = pts.copy()
        mask = mask.copy()
        pts[:, [i_lf, i_rf]] = pts[:, [i_rf, i_lf]]
        mask[:, [i_lf, i_rf]] = mask[:, [i_rf, i_lf]]
        pts[:, [i_lb, i_rb]] = pts[:, [i_rb, i_lb]]
        mask[:, [i_lb, i_rb]] = mask[:, [i_rb, i_lb]]
    return pts, mask


def _rigid_yaw_t_kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sm, dm = src.mean(axis=0), dst.mean(axis=0)
    H = (src - sm)[:, [0, 2]].T @ (dst - dm)[:, [0, 2]]
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(2)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[1, 1] = -1.0
    R2 = Vt.T @ D @ U.T
    Ry = np.eye(3, dtype=np.float64)
    Ry[0, 0], Ry[0, 2], Ry[2, 0], Ry[2, 2] = R2[0, 0], R2[0, 1], R2[1, 0], R2[1, 1]
    t = dm - Ry @ sm
    return Ry, t


def align_c3d_points_irls(
    pts: np.ndarray,
    msk: np.ndarray,
    marker_names: list[str],
    soma_jp: np.ndarray,
    b23_idx: dict[str, int],
    max_sample_frames: int = 80,
) -> np.ndarray:
    """Align C3D points (L, M, 3) to SOMA-X frame using 2-pass IRLS rigid yaw + 3D shift."""
    L = min(pts.shape[0], soma_jp.shape[0])
    if L == 0 or pts.shape[1] == 0:
        return np.zeros((0, pts.shape[1], 3), dtype=np.float32)
    pts64 = pts[:L].astype(np.float64)
    msk_l = msk[:L]
    step = max(1, L // max_sample_frames)
    f_ids = np.arange(0, L, step)
    src_l, dst_l = [], []
    for mi, mn in enumerate(marker_names):
        sn = ALIGN_LANDMARKS.get(mn)
        if sn is None or sn not in b23_idx:
            continue
        si = b23_idx[sn]
        vf = f_ids[msk_l[f_ids, mi]]
        if vf.size >= 3:
            src_l.append(pts64[vf, mi])
            dst_l.append(soma_jp[vf, si])
    if src_l:
        src = np.concatenate(src_l, axis=0)
        dst = np.concatenate(dst_l, axis=0)
        Ry, t = _rigid_yaw_t_kabsch(src, dst)
        # 2nd pass IRLS excluding ghost / swapped outlier landmarks
        err = np.linalg.norm((src @ Ry.T + t) - dst, axis=-1)
        inl = err < max(0.15, float(np.median(err)) * 2.5)
        if int(inl.sum()) >= 20:
            Ry, t = _rigid_yaw_t_kabsch(src[inl], dst[inl])
        pts64 = pts64 @ Ry.T + t
    return np.where(msk_l[..., None], pts64, 0.0).astype(np.float32)


def load_aligned_c3d_clip(
    c3d_path: str,
    rec: dict[str, Any],
    soma_jp: np.ndarray,
    b23_idx: dict[str, int],
    *,
    cmu_trim_start: int = 0,
    cmu_trim_end: int = 0,
    cmu_stride: int = 0,
    cmu_root_pos: np.ndarray | None = None,
    max_sample_frames: int = 80,
) -> dict[str, Any] | None:
    """Load, time-align (honoring `trimmed_leading_frames`), repair static pelvis swap, and rigidly align C3D."""
    from cmu_io import load_cmu_c3d

    frame_match = bool(rec.get("frame_match"))
    has_amc = bool(rec.get("has_amc"))
    stride = (
        int(cmu_stride)
        if (frame_match and cmu_stride >= 1 and cmu_trim_end > cmu_trim_start)
        else (2 if float(rec.get("source_fps", 120.0)) >= 100.0 else 1)
    )
    # Only pass AMC root hint when frames actually match (avoid misleading multi-actor selection on trimmed/unmatched C3D)
    amc_r = cmu_root_pos if (frame_match and has_amc and cmu_root_pos is not None) else None
    if frame_match and cmu_trim_end > cmu_trim_start:
        c3d_d = load_cmu_c3d(
            c3d_path,
            amc_root_pos_yup=amc_r,
            trim_start=cmu_trim_start,
            trim_end=cmu_trim_end,
            stride=stride,
        )
        pts = c3d_d["points"][cmu_trim_start:cmu_trim_end][::stride]
        msk = c3d_d["mask"][cmu_trim_start:cmu_trim_end][::stride]
    else:
        c3d_d = load_cmu_c3d(c3d_path, amc_root_pos_yup=amc_r, stride=stride)
        pts = c3d_d["points"][::stride]
        msk = c3d_d["mask"][::stride]

    mnames = list(c3d_d["marker_names"])
    lead_trim = int(rec.get("trimmed_leading_frames") or 0)
    if lead_trim > 0 and lead_trim < pts.shape[0]:
        pts = pts[lead_trim:]
        msk = msk[lead_trim:]
    elif not frame_match:
        good = np.where(msk.sum(axis=1) >= 10)[0]
        if good.size > 0:
            pts = pts[good[0] : good[-1] + 1]
            msk = msk[good[0] : good[-1] + 1]

    if pts.shape[0] == 0:
        return None
    pts, msk = repair_static_pelvis_swap_np(pts, msk, mnames)
    L = min(pts.shape[0], soma_jp.shape[0])
    if L == 0:
        return None
    pts_al = align_c3d_points_irls(pts[:L], msk[:L], mnames, soma_jp[:L], b23_idx, max_sample_frames=max_sample_frames)
    return {
        "n_frames": int(L),
        "n_markers": int(pts_al.shape[1]),
        "pts": pts_al,
        "mask": msk[:L].astype(np.uint8),
        "marker_names": mnames,
    }
