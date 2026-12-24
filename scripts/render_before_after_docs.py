#!/usr/bin/env python3
"""Render genuine Before <-> After comparison PNGs for docs/ARTIFACT_FIXES.md and README.md.

Uses real NVlabs/SOMA-X `SOMALayer(lod='mid', apply_correctives=True)` on CUDA/CPU for all
Before/After motion comparisons (comparing genuine backed-up Phase 4 `.npz` files against
the new Phase 5 `.npz` files, identically framed with aligned C3D optical markers overlaid),
plus a dedicated 23-bone folded vs 55-bone procedural twist offline-viewer LBS comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmu_io import load_cmu_c3d  # noqa: E402
from prepare_soma_damo_data import align_c3d_to_soma_rigid_yaw_t  # noqa: E402
from soma_fk import SOMA_BODY_23, axis_angle_to_mat, body23_fk_torch, build_soma_rest_spec  # noqa: E402
from soma_skin_rig import compute_soma_skin_matrices, skin_vertices_lbs  # noqa: E402

BG = np.array([15, 20, 29], dtype=np.uint8)
KEY_LIGHT = np.array([-0.55, 0.65, 0.52], dtype=np.float64)
KEY_LIGHT /= np.linalg.norm(KEY_LIGHT)
FILL_LIGHT = np.array([0.55, 0.25, -0.45], dtype=np.float64)
FILL_LIGHT /= np.linalg.norm(FILL_LIGHT)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-8, v / np.maximum(n, 1e-8), 0.0)


def _look_at(eye: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    up = np.array([0.0, 1.0, 0.0])
    f = _unit(tgt - eye)
    s = _unit(np.cross(f, up))
    if np.linalg.norm(s) < 1e-4:
        s = np.array([1.0, 0.0, 0.0])
    u = np.cross(s, f)
    M = np.eye(4, dtype=np.float64)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[0, 3], M[1, 3], M[2, 3] = -np.dot(s, eye), -np.dot(u, eye), np.dot(f, eye)
    return M


def _persp(fov_deg: float, aspect: float, zn: float = 0.08, zf: float = 40.0) -> np.ndarray:
    t = math.tan(math.radians(fov_deg) * 0.5)
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0], P[1, 1] = 1.0 / (aspect * t), 1.0 / t
    P[2, 2], P[2, 3], P[3, 2] = zf / (zn - zf), -(zf * zn) / (zf - zn), -1.0
    return P


def _proj(pts: np.ndarray, view: np.ndarray, proj: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    hom = np.concatenate([pts.astype(np.float64), np.ones((pts.shape[0], 1))], axis=1)
    clip = (hom @ view.T) @ proj.T
    denom = np.where(np.abs(clip[:, 3:4]) > 1e-6, clip[:, 3:4], 1e-6)
    ndc = clip[:, :3] / denom
    return np.stack([(ndc[:, 0] * 0.5 + 0.5) * w, (0.5 - ndc[:, 1] * 0.5) * h], axis=1), ndc[:, 2]


def _draw_floor_grid(img: np.ndarray, view: np.ndarray, proj: np.ndarray, tgt: np.ndarray) -> None:
    h, w = img.shape[:2]
    cx, cz = round(tgt[0] * 2.0) / 2.0, round(tgt[2] * 2.0) / 2.0
    segs = []
    for d in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
        segs.append(((cx + d, 0.0, cz - 1.5), (cx + d, 0.0, cz + 1.5)))
        segs.append(((cx - 1.5, 0.0, cz + d), (cx + 1.5, 0.0, cz + d)))
    pts = np.array([p for s in segs for p in s], dtype=np.float64)
    uv, z = _proj(pts, view, proj, w, h)
    for i in range(0, len(pts), 2):
        if z[i] > 0 and z[i + 1] > 0:
            cv2.line(img, (int(uv[i, 0]), int(uv[i, 1])), (int(uv[i + 1, 0]), int(uv[i + 1, 1])), (38, 52, 70), 1, cv2.LINE_AA)


def _render_panel(
    verts: np.ndarray,
    faces: np.ndarray,
    eye: np.ndarray,
    tgt: np.ndarray,
    w: int,
    h: int,
    *,
    fov_deg: float = 36.0,
    base_rgb: tuple[float, float, float] = (0.76, 0.82, 0.89),
    markers: np.ndarray | None = None,
    marker_mask: np.ndarray | None = None,
    draw_grid: bool = True,
    badge: str = "",
    badge_color: tuple[int, int, int] = (230, 238, 248),
) -> np.ndarray:
    img = np.broadcast_to(BG, (h, w, 3)).copy()
    view = _look_at(eye, tgt)
    proj = _persp(fov_deg, w / h)
    if draw_grid:
        _draw_floor_grid(img, view, proj, np.array([tgt[0], 0.0, tgt[2]]))

    uv, z_ndc = _proj(verts, view, proj, w, h)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn = _unit(vn)
    vd = _unit(eye[None, :] - verts)
    nk = np.clip(vn @ KEY_LIGHT, 0.0, 1.0)
    nf = np.clip(vn @ FILL_LIGHT, 0.0, 1.0)
    rim = np.clip(1.0 - np.abs(np.sum(vn * vd, axis=1)), 0.0, 1.0) ** 3
    vcol = np.clip((
        np.array(base_rgb)[None, :] * (0.24 + 0.72 * nk[:, None])
        + np.array([0.28, 0.36, 0.50])[None, :] * (0.35 * nf[:, None])
        + np.array([0.38, 0.68, 0.92])[None, :] * (0.24 * rim[:, None])
    ) * 255.0, 0.0, 255.0)

    p0, p1, p2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    z0, z1, z2 = z_ndc[faces[:, 0]], z_ndc[faces[:, 1]], z_ndc[faces[:, 2]]
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    valid = (area < -1e-3) & (z0 > 0) & (z1 > 0) & (z2 > 0) & (z0 < 1) & (z1 < 1) & (z2 < 1)
    fv = faces[valid]
    if fv.shape[0] > 0:
        depth = (z0[valid] + z1[valid] + z2[valid]) * (1.0 / 3.0)
        order = np.argsort(-depth)
        fcol = (vcol[fv[:, 0]] + vcol[fv[:, 1]] + vcol[fv[:, 2]]) * (1.0 / 3.0)
        pts_all = np.stack([p0[valid], p1[valid], p2[valid]], axis=1).astype(np.int32)
        for oi in order:
            c = fcol[oi]
            cv2.fillConvexPoly(img, pts_all[oi], (int(c[0]), int(c[1]), int(c[2])), cv2.LINE_AA)

    if markers is not None and marker_mask is not None and marker_mask.any():
        muv, mz = _proj(markers[marker_mask], view, proj, w, h)
        for oi in np.argsort(-mz):
            if 0 < mz[oi] < 1:
                x, y = int(round(muv[oi, 0])), int(round(muv[oi, 1]))
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(img, (x, y), 4, (12, 18, 26), -1, cv2.LINE_AA)
                    cv2.circle(img, (x, y), 3, (68, 245, 178), -1, cv2.LINE_AA)

    if badge:
        pil = Image.fromarray(img)
        dr = ImageDraw.Draw(pil)
        fnt = _load_font(12)
        dr.rectangle([6, 6, 12 + len(badge) * 7, 26], fill=(15, 22, 34))
        dr.text((10, 9), badge, fill=badge_color, font=fnt)
        img = np.array(pil)
    return img


def _load_font(sz: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _compose_sheet(
    title: str,
    subtitle: str,
    rows: list[tuple[str, list[np.ndarray]]],
    out_path: Path,
    pad: int = 8,
) -> None:
    n_cols = max(len(r[1]) for r in rows)
    pw, ph = rows[0][1][0].shape[1], rows[0][1][0].shape[0]
    hdr_h = 68
    lbl_w = 112
    W = lbl_w + n_cols * pw + (n_cols + 1) * pad
    H = hdr_h + len(rows) * ph + (len(rows) + 1) * pad
    canvas = Image.new("RGB", (W, H), (20, 26, 36))
    dr = ImageDraw.Draw(canvas)
    f_title = _load_font(20)
    f_sub = _load_font(13)
    f_lbl = _load_font(14)

    dr.text((16, 10), title, fill=(242, 247, 255), font=f_title)
    dr.text((16, 40), subtitle, fill=(160, 218, 198), font=f_sub)
    for ri, (rlabel, imgs) in enumerate(rows):
        y0 = hdr_h + pad + ri * (ph + pad)
        bg_c = (72, 30, 34) if "BEFORE" in rlabel.upper() else ((26, 62, 48) if "AFTER" in rlabel.upper() else (32, 42, 60))
        dr.rectangle([pad, y0, lbl_w - 2, y0 + ph], fill=bg_c)
        lines = rlabel.split("\n")
        ty = y0 + ph // 2 - len(lines) * 10
        for ln in lines:
            dr.text((14, ty), ln, fill=(240, 246, 255), font=f_lbl)
            ty += 20
        for ci, im in enumerate(imgs):
            x0 = lbl_w + pad + ci * (pw + pad)
            canvas.paste(Image.fromarray(im), (x0, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Saved {out_path} ({W}x{H}, {out_path.stat().st_size / 1024:.0f} KB)", flush=True)


def _eval_soma_layer(
    layer,
    npz_path: Path,
    frame_ids: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(verts (K, V, 3), joints_b23 (K, 23, 3))` using real SOMALayer(apply_correctives=True)."""
    d = np.load(npz_path, allow_pickle=False)
    poses = d["poses"][frame_ids].astype(np.float32)
    transl = d["transl"][frame_ids].astype(np.float32)
    idc = d["identity_coeffs"].astype(np.float32).reshape(1, -1)
    sp = d["scale_params"].astype(np.float32).reshape(1, -1)
    pub_names = list(layer.public_joint_names)
    b23_pub_ids = [pub_names.index(n) for n in SOMA_BODY_23]
    with torch.no_grad():
        layer.prepare_identity(torch.from_numpy(idc).to(device), torch.from_numpy(sp).to(device))
        out = layer.pose(
            poses=torch.from_numpy(poses).to(device),
            transl=torch.from_numpy(transl).to(device),
            apply_correctives=True,
        )
    verts = out["vertices"].detach().cpu().numpy().astype(np.float64)
    tf = out["transforms"].detach().cpu().numpy().astype(np.float64)
    jp = tf[:, b23_pub_ids][:, :, :3, 3]
    return verts, jp


def _load_aligned_c3d_frames(
    idx_rec: dict[str, Any],
    after_npz: Path,
    frame_ids: np.ndarray,
    spec,
    rig_b23_to_77: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not idx_rec.get("c3d_path") or not Path(idx_rec["c3d_path"]).exists():
        return None, None
    d = np.load(after_npz, allow_pickle=False)
    aa_b23 = d["poses"][:, rig_b23_to_77].astype(np.float32)
    tr = d["transl"].astype(np.float32)
    sp = d["scale_params"].reshape(-1).astype(np.float32)
    with torch.no_grad():
        _, wp, _ = body23_fk_torch(
            axis_angle_to_mat(torch.from_numpy(aa_b23)),
            torch.from_numpy(tr),
            spec,
            scale_params=torch.from_numpy(sp),
        )
    wp_np = wp.numpy()
    stride = 2 if idx_rec["source_fps"] >= 100.0 else 1
    cd = load_cmu_c3d(
        idx_rec["c3d_path"],
        amc_root_pos_yup=wp_np[:, 0] if (idx_rec.get("c3d_raw_n_markers") or 41) > 45 else None,
        stride=stride,
    )
    pts = cd["points"][::stride]
    msk = cd["mask"][::stride]
    L = min(len(pts), len(wp_np))
    pts_al, _, _, _ = align_c3d_to_soma_rigid_yaw_t(pts[:L], msk[:L], cd["marker_names"], wp_np[:L])
    f_cl = np.clip(frame_ids, 0, L - 1)
    return pts_al[f_cl], msk[f_cl]


def _pick_peak_frames(
    bef_npz: Path,
    aft_npz: Path,
    b23_to_77: np.ndarray,
    mode: str,
    n_frames: int = 4,
) -> np.ndarray:
    pb = np.load(bef_npz, allow_pickle=False)["poses"][:, b23_to_77]
    pa = np.load(aft_npz, allow_pickle=False)["poses"][:, b23_to_77]
    T = min(len(pb), len(pa))
    pb, pa = pb[:T], pa[:T]
    if mode == "05_05":
        return np.array([min(T - 1, f) for f in (162, 170, 178, 186)], dtype=np.int64)
    if mode == "wrist":
        # Pick frames with largest Before hand rotation angle change relative to After
        diff = np.linalg.norm(pb[:, [10, 14]] - pa[:, [10, 14]], axis=-1).sum(axis=-1)
    elif mode == "clavicle":
        diff = np.linalg.norm(pb[:, [7, 11]] - pa[:, [7, 11]], axis=-1).sum(axis=-1)
    elif mode == "forearm":
        diff = np.linalg.norm(pb[:, [9, 13]] - pa[:, [9, 13]], axis=-1).sum(axis=-1)
    else:
        # Leg/body jerk peak
        diff = np.linalg.norm(pb[:, [15, 16, 19, 20]] - pa[:, [15, 16, 19, 20]], axis=-1).sum(axis=-1)
    peak = int(np.argmax(diff))
    if n_frames == 2:
        cand = [max(0, peak - 6), peak]
    else:
        cand = [max(0, peak - 12), max(0, peak - 4), peak, min(T - 1, peak + 8)]
    return np.unique(np.clip(np.asarray(cand, dtype=np.int64), 0, T - 1))


def _load_aligned_c3d_full(
    idx_rec: dict[str, Any],
    after_npz: Path,
    spec,
    rig_b23_to_77: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, list[str] | None, np.ndarray]:
    d = np.load(after_npz, allow_pickle=False)
    aa_b23 = d["poses"][:, rig_b23_to_77].astype(np.float32)
    tr = d["transl"].astype(np.float32)
    sp = d["scale_params"].reshape(-1).astype(np.float32)
    with torch.no_grad():
        _, wp, _ = body23_fk_torch(
            axis_angle_to_mat(torch.from_numpy(aa_b23)),
            torch.from_numpy(tr),
            spec,
            scale_params=torch.from_numpy(sp),
        )
    wp_np = wp.numpy()
    if not idx_rec.get("c3d_path") or not Path(idx_rec["c3d_path"]).exists():
        return None, None, None, wp_np
    stride = 2 if idx_rec["source_fps"] >= 100.0 else 1
    cd = load_cmu_c3d(
        idx_rec["c3d_path"],
        amc_root_pos_yup=wp_np[:, 0] if (idx_rec.get("c3d_raw_n_markers") or 41) > 45 else None,
        stride=stride,
    )
    pts = cd["points"][::stride]
    msk = cd["mask"][::stride]
    L = min(len(pts), len(wp_np))
    from soma_hybrid_solver import repair_c3d_pelvis_marker_swaps
    pts_rep, msk_rep, _, _ = repair_c3d_pelvis_marker_swaps(pts[:L], msk[:L], cd["marker_names"])
    pts_al, _, _, _ = align_c3d_to_soma_rigid_yaw_t(pts_rep, msk_rep, cd["marker_names"], wp_np[:L])
    return pts_al, msk_rep, cd["marker_names"], wp_np


def _draw_foot_speed_strip(
    width: int,
    height: int,
    pts_al: np.ndarray,
    msk: np.ndarray,
    marker_names: list[str],
    wp_bef: np.ndarray,
    wp_aft: np.ndarray,
    highlight_frames: list[int],
) -> Image.Image:
    """Draw a crisp dark-theme stance foot speed curve + p95 summary bar (ASCII-only)."""
    from soma_hybrid_solver import _extract_stance_mask_c3d, _measure_stance_foot_speed

    L = min(len(pts_al), len(wp_bef), len(wp_aft))
    fy = float(np.percentile(pts_al[msk[:L], 1], 1.0)) if msk[:L].any() else 0.0
    st = _extract_stance_mask_c3d(pts_al[:L], msk[:L], marker_names, fy, 60.0)
    dt = 1.0 / 60.0

    def _part_series(wp: np.ndarray) -> np.ndarray:
        out = np.full((L - 1,), np.nan, dtype=np.float64)
        for si, (fi, ti) in enumerate(((17, 18), (21, 22))):
            vf = np.linalg.norm(np.diff(wp[:L, fi, [0, 2]], axis=0), axis=-1) / dt
            vt = np.linalg.norm(np.diff(wp[:L, ti, [0, 2]], axis=0), axis=-1) / dt
            for sm, vv in ((st[:, si, 0], vf), (st[:, si, 1], vt)):
                out[sm] = np.where(np.isnan(out[sm]), vv[sm], np.maximum(out[sm], vv[sm]))
        return out

    # C3D true ankle/toe stance speed across the exact same stance masks
    im = {n: i for i, n in enumerate(marker_names)}
    c3d_spd = np.full((L - 1,), np.nan, dtype=np.float64)
    for si, (ank_n, toe_n) in enumerate((("LANK", "LTOE"), ("RANK", "RTOE"))):
        for mn, sm in ((ank_n, st[:, si, 0]), (toe_n, st[:, si, 1])):
            if mn in im:
                mi = im[mn]
                vc = np.linalg.norm(np.diff(pts_al[:L, mi, [0, 2]], axis=0), axis=-1) / dt
                vb = msk[: L - 1, mi] & msk[1:L, mi] & sm
                c3d_spd[vb] = np.where(np.isnan(c3d_spd[vb]), vc[vb], np.maximum(c3d_spd[vb], vc[vb]))

    bef_spd = _part_series(wp_bef)
    aft_spd = _part_series(wp_aft)
    b_med, b_p95 = _measure_stance_foot_speed(wp_bef[:L], st, 60.0)
    a_med, a_p95 = _measure_stance_foot_speed(wp_aft[:L], st, 60.0)
    c_vals = c3d_spd[np.isfinite(c3d_spd)]
    c_med = float(np.median(c_vals)) if c_vals.size else 0.0
    c_p95 = float(np.percentile(c_vals, 95)) if c_vals.size else 0.0

    # Smooth slightly with 5-frame rolling mean for legibility
    def _smooth(arr: np.ndarray, k: int = 5) -> np.ndarray:
        out = arr.copy()
        half = k // 2
        for i in range(len(arr)):
            seg = arr[max(0, i - half) : min(len(arr), i + half + 1)]
            fin = seg[np.isfinite(seg)]
            if fin.size:
                out[i] = float(np.mean(fin))
        return out

    bef_sm = _smooth(bef_spd, 7)
    aft_sm = _smooth(aft_spd, 7)
    c3d_sm = _smooth(c3d_spd, 7)

    canvas = Image.new("RGB", (width, height), (18, 24, 34))
    dr = ImageDraw.Draw(canvas)
    f_hdr = _load_font(13)
    f_sm = _load_font(11)

    # Left area: time series plot
    bar_panel_w = 300
    px0, py0 = 64, 38
    px1, py1 = width - bar_panel_w - 28, height - 30
    ymax = 0.65

    dr.text((16, 10), "Stance Foot XZ Speed (m/s, masked C3D ankle/toe stance frames; lower = less sliding)", fill=(235, 242, 250), font=f_hdr)
    dr.rectangle([px0, py0, px1, py1], fill=(13, 18, 26), outline=(52, 68, 90))
    for yv in (0.0, 0.2, 0.4, 0.6):
        yy = int(py1 - (yv / ymax) * (py1 - py0))
        dr.line([(px0, yy), (px1, yy)], fill=(36, 48, 66), width=1)
        dr.text((px0 - 38, yy - 7), f"{yv:.1f}", fill=(150, 168, 190), font=f_sm)

    # Highlight vertical lines for rendered stance frames
    for hf in highlight_frames:
        if 0 <= hf < L - 1:
            xx = int(px0 + (hf / max(L - 2, 1)) * (px1 - px0))
            dr.line([(xx, py0), (xx, py1)], fill=(65, 82, 110), width=1)
            dr.text((xx - 14, py1 + 6), f"f={hf}", fill=(140, 162, 190), font=f_sm)

    def _plot_curve(vals: np.ndarray, color: tuple[int, int, int], w: int = 2) -> None:
        seg: list[tuple[int, int]] = []
        for i in range(0, len(vals), 2):
            v = vals[i]
            if not np.isfinite(v):
                if len(seg) >= 2:
                    dr.line(seg, fill=color, width=w)
                seg = []
                continue
            xx = int(px0 + (i / max(len(vals) - 1, 1)) * (px1 - px0))
            yy = int(py1 - (min(float(v), ymax) / ymax) * (py1 - py0))
            seg.append((xx, yy))
        if len(seg) >= 2:
            dr.line(seg, fill=color, width=w)

    _plot_curve(bef_sm, (238, 108, 108), 2)
    _plot_curve(c3d_sm, (110, 232, 172), 2)
    _plot_curve(aft_sm, (96, 196, 255), 2)

    # Legend top-right inside plot
    lx = px1 - 300
    for dx, lbl, col in ((0, "Before (Phase 5)", (238, 108, 108)), (118, "C3D Raw", (110, 232, 172)), (192, "After (Phase 6)", (96, 196, 255))):
        dr.line([(lx + dx, py0 + 14), (lx + dx + 16, py0 + 14)], fill=col, width=3)
        dr.text((lx + dx + 20, py0 + 7), lbl, fill=(220, 232, 245), font=f_sm)

    # Right area: median & p95 bar chart
    bx0 = width - bar_panel_w - 6
    bx1 = width - 18
    dr.rectangle([bx0, py0, bx1, py1], fill=(13, 18, 26), outline=(52, 68, 90))
    dr.text((bx0 + 12, py0 + 8), "Summary (m/s): Median / p95", fill=(220, 232, 245), font=f_sm)
    bmax = max(b_p95, 0.55) * 1.15
    bar_specs = [
        ("Before", b_med, b_p95, (238, 108, 108)),
        ("C3D", c_med, c_p95, (110, 232, 172)),
        ("After", a_med, a_p95, (96, 196, 255)),
    ]
    bw = 26
    for i, (lbl, mv, pv, col) in enumerate(bar_specs):
        cx = bx0 + 52 + i * 86
        ym = int(py1 - 24 - (mv / bmax) * (py1 - py0 - 60))
        yp = int(py1 - 24 - (pv / bmax) * (py1 - py0 - 60))
        dr.rectangle([cx - bw, ym, cx - 2, py1 - 24], fill=col)
        pcol = (min(255, col[0] + 25), min(255, col[1] + 25), min(255, col[2] + 25))
        dr.rectangle([cx + 2, yp, cx + bw, py1 - 24], outline=pcol, fill=(col[0] // 2, col[1] // 2, col[2] // 2), width=2)
        dr.text((cx - 26, ym - 14), f"{mv:.3f}", fill=col, font=f_sm)
        dr.text((cx + 0, yp - 14), f"{pv:.3f}", fill=pcol, font=f_sm)
        dr.text((cx - 18, py1 - 18), lbl, fill=(220, 232, 245), font=f_sm)

    return canvas


def _run_phase6_sheets(
    layer,
    faces: np.ndarray,
    backup: Path,
    rel: Path,
    idx_map: dict[str, Any],
    aft_man: dict[str, Any],
    bef_man: dict[str, Any],
    spec,
    b23_to_77: np.ndarray,
    out_dir: Path,
    device: str,
) -> None:
    def _render_pair_rows(
        cid: str,
        fids: np.ndarray,
        cam_off: np.ndarray,
        *,
        fov: float = 40.0,
        pw: int = 310,
        ph: int = 310,
        show_c3d: bool = True,
        tgt_y: float = 0.85,
        tag_extra: str = "",
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        bef_p = backup / f"{cid}.npz"
        aft_p = rel / aft_man[cid]["npz_path"]
        vb, _ = _eval_soma_layer(layer, bef_p, fids, device)
        va, jpa = _eval_soma_layer(layer, aft_p, fids, device)
        c3d_pts, c3d_msk = (None, None)
        if show_c3d:
            pts_al, msk_al, _, _ = _load_aligned_c3d_full(idx_map[cid], aft_p, spec, b23_to_77)
            if pts_al is not None:
                f_cl = np.clip(fids, 0, len(pts_al) - 1)
                c3d_pts, c3d_msk = pts_al[f_cl], msk_al[f_cl]
        rb, ra = [], []
        for k, fi in enumerate(fids):
            tgt = np.array([jpa[k, 0, 0], tgt_y, jpa[k, 0, 2]])
            eye = tgt + cam_off
            mp = c3d_pts[k] if c3d_pts is not None else None
            mm = c3d_msk[k] if c3d_msk is not None else None
            suffix = f" {tag_extra}" if tag_extra else ""
            rb.append(_render_panel(
                vb[k], faces, eye, tgt, pw, ph, fov_deg=fov,
                base_rgb=(0.86, 0.68, 0.68), markers=mp, marker_mask=mm,
                draw_grid=True, badge=f"{cid} f={int(fi)} BEFORE{suffix}", badge_color=(255, 165, 165),
            ))
            ra.append(_render_panel(
                va[k], faces, eye, tgt, pw, ph, fov_deg=fov,
                base_rgb=(0.72, 0.85, 0.88), markers=mp, marker_mask=mm,
                draw_grid=True, badge=f"{cid} f={int(fi)} AFTER{suffix}", badge_color=(150, 250, 200),
            ))
        return rb, ra

    # 1. 05_16 pelvis L<->R swap & spine twist fix
    def _fmt_f(d: dict[str, Any], k: str, spec_f: str = ".1f", unit: str = "") -> str:
        v = d.get(k)
        return f"{float(v):{spec_f}}{unit}" if v is not None else "N/A"

    f0516 = np.array([234, 244, 254, 256], dtype=np.int64)
    rb, ra = _render_pair_rows("05_16", f0516, np.array([2.25, 0.35, 2.05]), fov=42.0, pw=310, ph=310, show_c3d=True, tgt_y=0.95)
    bm, am = bef_man["05_16"], aft_man["05_16"]
    _compose_sheet(
        "Pelvis L<->R Marker Swap & Waist Twist Fix: CMU 05_16 (f=234..256)",
        f"RMSE: {_fmt_f(bm, 'marker_rmse_inlier_mm')} -> {_fmt_f(am, 'marker_rmse_inlier_mm')} mm  |  "
        f"Jerk: {_fmt_f(bm, 'max_ee_pos_jerk_m_s3', '.0f')} -> {_fmt_f(am, 'max_ee_pos_jerk_m_s3', '.0f')} m/s^3  |  "
        f"Tier: {bm['quality_tier'].upper()} -> {am['quality_tier'].upper()}  |  Green dots = C3D markers",
        [("BEFORE\n(Phase 5)", rb), ("AFTER\n(Phase 6)", ra)],
        out_dir / "fix_05_16_pelvis_swap.png",
    )

    # 2. 55_24 (M-sit) + 111_03 + 111_12 (knee dual-branch & pole-vector flip fixes)
    rb55, ra55 = _render_pair_rows("55_24", np.array([750, 1877], dtype=np.int64), np.array([1.75, 0.50, 1.55]), fov=38.0, pw=230, ph=260, show_c3d=False, tgt_y=0.45)
    rb03, ra03 = _render_pair_rows("111_03", np.array([220, 749], dtype=np.int64), np.array([1.95, 0.70, 1.65]), fov=40.0, pw=230, ph=260, show_c3d=True, tgt_y=0.42)
    rb12, ra12 = _render_pair_rows("111_12", np.array([220, 226], dtype=np.int64), np.array([1.95, 0.70, 1.65]), fov=40.0, pw=230, ph=260, show_c3d=True, tgt_y=0.42)
    _compose_sheet(
        "Dual-Branch Knee & Pole-Vector Fixes: CMU 55_24 (M-Sit), 111_03 & 111_12 (Lay Down)",
        f"55_24 Jerk: {_fmt_f(bef_man['55_24'], 'max_ee_pos_jerk_m_s3', '.0f')} -> {_fmt_f(aft_man['55_24'], 'max_ee_pos_jerk_m_s3', '.0f')}  |  "
        f"111_03 Jerk: {_fmt_f(bef_man['111_03'], 'max_ee_pos_jerk_m_s3', '.0f')} -> {_fmt_f(aft_man['111_03'], 'max_ee_pos_jerk_m_s3', '.0f')} m/s^3  |  "
        f"111_12: {_fmt_f(bef_man['111_12'], 'marker_rmse_inlier_mm')} -> {_fmt_f(aft_man['111_12'], 'marker_rmse_inlier_mm')} mm (Jerk {_fmt_f(bef_man['111_12'], 'max_ee_pos_jerk_m_s3', '.0f')}->{_fmt_f(aft_man['111_12'], 'max_ee_pos_jerk_m_s3', '.0f')})  |  Green=C3D",
        [("BEFORE\n(Phase 5)", rb55 + rb03 + rb12), ("AFTER\n(Phase 6)", ra55 + ra03 + ra12)],
        out_dir / "fix_55_24_111_03_111_12_knee_branch.png",
    )

    # 3. 14_02 boxing foot-sliding fix (3D frames + C3D vs Before vs After speed curve & p95 bars)
    f14_list = [178, 494, 860, 1314]
    f14 = np.array(f14_list, dtype=np.int64)
    rb14, ra14 = _render_pair_rows("14_02", f14, np.array([2.05, 0.28, 1.95]), fov=42.0, pw=310, ph=285, show_c3d=True, tgt_y=0.72)
    tmp_path = out_dir / "_tmp_14_02_top.png"
    b14, a14 = bef_man["14_02"], aft_man["14_02"]
    _compose_sheet(
        "Boxing Foot-Sliding Fix: CMU 14_02 (Leg-Only Velocity-Scaled Stance Lock)",
        f"RMSE: {_fmt_f(b14, 'marker_rmse_inlier_mm')} -> {_fmt_f(a14, 'marker_rmse_inlier_mm')} mm  |  "
        f"Stance med/p95 -> {_fmt_f(a14, 'stance_foot_med_m_s', '.4f')} / {_fmt_f(a14, 'stance_foot_p95_m_s', '.4f')} m/s  |  "
        f"Jerk: {_fmt_f(b14, 'max_ee_pos_jerk_m_s3', '.0f')} -> {_fmt_f(a14, 'max_ee_pos_jerk_m_s3', '.0f')} m/s^3  |  Tier: {a14['quality_tier'].upper()}",
        [("BEFORE\n(Phase 5)", rb14), ("AFTER\n(Phase 6)", ra14)],
        tmp_path,
    )
    top_img = Image.open(tmp_path).convert("RGB")
    pts_al, msk_al, m_names, wp_aft = _load_aligned_c3d_full(idx_map["14_02"], rel / aft_man["14_02"]["npz_path"], spec, b23_to_77)
    _, _, _, wp_bef = _load_aligned_c3d_full(idx_map["14_02"], backup / "14_02.npz", spec, b23_to_77)
    if pts_al is not None and msk_al is not None and m_names is not None:
        strip = _draw_foot_speed_strip(top_img.width, 220, pts_al, msk_al, m_names, wp_bef, wp_aft, f14_list)
        full_img = Image.new("RGB", (top_img.width, top_img.height + strip.height), (18, 24, 34))
        full_img.paste(top_img, (0, 0))
        full_img.paste(strip, (0, top_img.height))
    else:
        full_img = top_img
    out_p = out_dir / "fix_14_02_foot_sliding.png"
    full_img.save(out_p, optimize=True)
    tmp_path.unlink(missing_ok=True)
    print(f"Saved {out_p} ({full_img.width}x{full_img.height}, {out_p.stat().st_size / 1024:.0f} KB)", flush=True)


def _run_phase7_sheet(
    layer,
    faces: np.ndarray,
    backup: Path,
    rel: Path,
    idx_map: dict[str, Any],
    aft_man: dict[str, Any],
    bef_man: dict[str, Any],
    spec,
    b23_to_77: np.ndarray,
    out_dir: Path,
    device: str,
) -> None:
    def _fmt_f(d: dict[str, Any], k: str, spec_f: str = ".1f") -> str:
        v = d.get(k)
        return f"{float(v):{spec_f}}" if v is not None else "N/A"

    specs = [
        ("104_26", 350, np.array([2.05, 0.35, 1.90]), 40.0, 0.65),
        ("104_26", 400, np.array([2.05, 0.35, 1.90]), 40.0, 0.65),
        ("03_02",   90, np.array([2.15, 0.30, 1.95]), 40.0, 0.90),
        ("138_33", 300, np.array([2.15, 0.30, 1.95]), 40.0, 0.85),
        ("55_24",  750, np.array([1.75, 0.50, 1.55]), 38.0, 0.45),
    ]
    c3d_cache: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
    rb, ra = [], []
    pw, ph = 256, 285
    for cid, fi, cam_off, fov, tgt_y in specs:
        bef_p = backup / f"{cid}.npz"
        aft_p = rel / aft_man[cid]["npz_path"]
        d_b = np.load(bef_p, allow_pickle=False)
        d_a = np.load(aft_p, allow_pickle=False)
        fb = min(fi, int(d_b["poses"].shape[0]) - 1)
        fa = min(fi, int(d_a["poses"].shape[0]) - 1)
        vb, _ = _eval_soma_layer(layer, bef_p, np.array([fb], dtype=np.int64), device)
        va, jpa = _eval_soma_layer(layer, aft_p, np.array([fa], dtype=np.int64), device)
        if cid not in c3d_cache:
            pts_al, msk_al, _, _ = _load_aligned_c3d_full(idx_map[cid], aft_p, spec, b23_to_77)
            c3d_cache[cid] = (pts_al, msk_al)
        pts_al, msk_al = c3d_cache[cid]
        mp = pts_al[min(fa, len(pts_al) - 1)] if pts_al is not None else None
        mm = msk_al[min(fa, len(msk_al) - 1)] if msk_al is not None else None
        tgt = np.array([jpa[0, 0, 0], tgt_y, jpa[0, 0, 2]])
        eye = tgt + cam_off
        rb.append(_render_panel(
            vb[0], faces, eye, tgt, pw, ph, fov_deg=fov,
            base_rgb=(0.86, 0.68, 0.68), markers=mp, marker_mask=mm,
            draw_grid=True, badge=f"{cid} f={fb} BEFORE", badge_color=(255, 165, 165),
        ))
        ra.append(_render_panel(
            va[0], faces, eye, tgt, pw, ph, fov_deg=fov,
            base_rgb=(0.72, 0.85, 0.88), markers=mp, marker_mask=mm,
            draw_grid=True, badge=f"{cid} f={fa} AFTER", badge_color=(150, 250, 200),
        ))

    _compose_sheet(
        "Phase 7: allc3d_56789 (94.0% C3D) & Lightly-Trimmed Pure-C3D Rescue",
        f"104_26: {_fmt_f(bef_man['104_26'],'marker_rmse_inlier_mm')}->{_fmt_f(aft_man['104_26'],'marker_rmse_inlier_mm')}mm  |  "
        f"03_02: {_fmt_f(bef_man['03_02'],'marker_rmse_inlier_mm')}->{_fmt_f(aft_man['03_02'],'marker_rmse_inlier_mm')}mm  |  "
        f"138_33(trim): {_fmt_f(bef_man['138_33'],'marker_rmse_inlier_mm')}->{_fmt_f(aft_man['138_33'],'marker_rmse_inlier_mm')}mm  |  "
        f"55_24(+C3D): {_fmt_f(aft_man['55_24'],'marker_rmse_inlier_mm')}mm  |  Green=C3D",
        [("BEFORE\n(Phase 6)", rb), ("AFTER\n(Phase 7)", ra)],
        out_dir / "fix_104_26_138_33_pure_c3d.png",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup-dir", default="outputs/before_phase5_backup")
    ap.add_argument("--phase6-backup", default="outputs/before_phase6_backup")
    ap.add_argument("--phase6-only", action="store_true")
    ap.add_argument("--phase7-backup", default="outputs/before_phase7_backup")
    ap.add_argument("--phase7-only", action="store_true")
    ap.add_argument("--release-root", default=str(SCRIPT_DIR.parent))
    ap.add_argument("--index-json", default="outputs/dataset_index.json")
    ap.add_argument("--out-dir", default="docs/images")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from soma import SOMALayer

    device = args.device if torch.cuda.is_available() else "cpu"
    rel = Path(args.release_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aft_man = {r["clip_id"]: r for r in json.loads((rel / "manifest.json").read_text())["clips"]}
    idx_map = {r["clip_id"]: r for r in json.loads(Path(args.index_json).read_text())["clips"]}

    mid_rig_p = rel / "viewer_assets" / "soma_mid_rig.npz"
    low_rig_p = rel / "viewer_assets" / "soma_low_rig.npz"
    rig_new = np.load(mid_rig_p if mid_rig_p.exists() else low_rig_p, allow_pickle=False)
    b23_to_77 = rig_new["body23_to_poses77"].astype(np.int32)
    spec = build_soma_rest_spec("cpu")

    layer = SOMALayer(identity_model_type="soma", device=device, lod="mid")
    faces = layer.faces.detach().cpu().numpy().astype(np.int32)

    if args.phase6_only:
        p6_backup = Path(args.phase6_backup)
        p6_bef_man = {r["clip_id"]: r for r in json.loads((p6_backup / "manifest.json").read_text())["clips"]}
        _run_phase6_sheets(layer, faces, p6_backup, rel, idx_map, aft_man, p6_bef_man, spec, b23_to_77, out_dir, device)
        return 0

    if args.phase7_only:
        p7_backup = Path(args.phase7_backup)
        p7_bef_man = {r["clip_id"]: r for r in json.loads((p7_backup / "manifest.json").read_text())["clips"]}
        _run_phase7_sheet(layer, faces, p7_backup, rel, idx_map, aft_man, p7_bef_man, spec, b23_to_77, out_dir, device)
        return 0

    backup = Path(args.backup_dir)
    bef_man = {r["clip_id"]: r for r in json.loads((backup / "manifest.json").read_text())["clips"]}
    rig_old = np.load(backup / "soma_low_rig.npz", allow_pickle=False)

    def _stats_line(cid: str) -> str:
        bm, am = bef_man[cid], aft_man[cid]
        parts = []
        if bm.get("marker_rmse_inlier_mm") is not None:
            parts.append(f"RMSE: {bm['marker_rmse_inlier_mm']:.1f} -> {am['marker_rmse_inlier_mm']:.1f} mm")
        if bm.get("max_ee_pos_jerk_m_s3") is not None:
            parts.append(f"Jerk: {bm['max_ee_pos_jerk_m_s3']:.0f} -> {am['max_ee_pos_jerk_m_s3']:.0f} m/s^3")
        parts.append(f"Tier: {bm['quality_tier'].upper()} -> {am['quality_tier'].upper()}")
        return f"CMU {cid}  |  " + "  |  ".join(parts)

    def _render_pair_rows(
        cid: str,
        fids: np.ndarray,
        cam_off: np.ndarray,
        focus_joint: int | None = None,
        fov: float = 38.0,
        pw: int = 310,
        ph: int = 310,
        show_c3d: bool = True,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        bef_p = backup / f"{cid}.npz"
        aft_p = rel / aft_man[cid]["npz_path"]
        vb, jpb = _eval_soma_layer(layer, bef_p, fids, device)
        va, jpa = _eval_soma_layer(layer, aft_p, fids, device)
        c3d_pts, c3d_msk = (None, None)
        if show_c3d:
            c3d_pts, c3d_msk = _load_aligned_c3d_frames(idx_map[cid], aft_p, fids, spec, b23_to_77)
        rb, ra = [], []
        for k, fi in enumerate(fids):
            tgt = jpa[k, focus_joint] if focus_joint is not None else np.array([jpa[k, 0, 0], 0.90, jpa[k, 0, 2]])
            eye = tgt + cam_off
            mp = c3d_pts[k] if c3d_pts is not None else None
            mm = c3d_msk[k] if c3d_msk is not None else None
            rb.append(_render_panel(
                vb[k], faces, eye, tgt, pw, ph, fov_deg=fov,
                base_rgb=(0.86, 0.68, 0.68), markers=mp, marker_mask=mm,
                draw_grid=(focus_joint is None), badge=f"{cid} f={int(fi)} BEFORE", badge_color=(255, 165, 165),
            ))
            ra.append(_render_panel(
                va[k], faces, eye, tgt, pw, ph, fov_deg=fov,
                base_rgb=(0.72, 0.85, 0.88), markers=mp, marker_mask=mm,
                draw_grid=(focus_joint is None), badge=f"{cid} f={int(fi)} AFTER", badge_color=(150, 250, 200),
            ))
        return rb, ra

    # 1. 05_05 ballet leg-pop (real SOMALayer + green C3D markers)
    f05 = _pick_peak_frames(backup / "05_05.npz", rel / aft_man["05_05"]["npz_path"], b23_to_77, "05_05", 4)
    rb, ra = _render_pair_rows("05_05", f05, np.array([2.55, 0.30, 2.15]), fov=43.0)
    _compose_sheet(
        "Leg-Pop Fix: CMU 05_05 (AMC Dual-Branch Femur Flip vs. C3D-Grounded Recovery)",
        _stats_line("05_05") + "  |  Green dots = real C3D optical markers (SOMALayer apply_correctives=True)",
        [("BEFORE\n(Phase 4)", rb), ("AFTER\n(Phase 5)", ra)],
        out_dir / "fix_05_05_leg_pop.png",
    )

    # 2. 60_08 & 88_02 AMC-only femur flip & jerk spikes
    f60 = _pick_peak_frames(backup / "60_08.npz", rel / aft_man["60_08"]["npz_path"], b23_to_77, "leg", 2)
    f88 = _pick_peak_frames(backup / "88_02.npz", rel / aft_man["88_02"]["npz_path"], b23_to_77, "leg", 2)
    rb60, ra60 = _render_pair_rows("60_08", f60, np.array([2.35, 0.28, 2.0]), show_c3d=False)
    rb88, ra88 = _render_pair_rows("88_02", f88, np.array([2.35, 0.28, 2.0]), show_c3d=False)
    _compose_sheet(
        "AMC-Only Proximal Limb-Flip Fixes: CMU 60_08 & 88_02",
        f"60_08 Jerk: {bef_man['60_08']['max_ee_pos_jerk_m_s3']:.0f} -> {aft_man['60_08']['max_ee_pos_jerk_m_s3']:.0f} m/s^3  |  "
        f"88_02 Jerk: {bef_man['88_02']['max_ee_pos_jerk_m_s3']:.0f} -> {aft_man['88_02']['max_ee_pos_jerk_m_s3']:.0f} m/s^3",
        [("BEFORE\n(Phase 4)", rb60 + rb88), ("AFTER\n(Phase 5)", ra60 + ra88)],
        out_dir / "fix_60_08_88_02_amc_pop.png",
    )

    # 3. 61_08 & 80_55 flipped/hyper-bent wrists (close-up on upper body/hands)
    f61 = _pick_peak_frames(backup / "61_08.npz", rel / aft_man["61_08"]["npz_path"], b23_to_77, "wrist", 2)
    f80 = _pick_peak_frames(backup / "80_55.npz", rel / aft_man["80_55"]["npz_path"], b23_to_77, "wrist", 2)
    rb61, ra61 = _render_pair_rows("61_08", f61, np.array([0.85, 0.22, 0.95]), focus_joint=3, fov=44.0, show_c3d=False)
    rb80, ra80 = _render_pair_rows("80_55", f80, np.array([0.85, 0.22, 0.95]), focus_joint=3, fov=44.0, show_c3d=False)
    _compose_sheet(
        "Flipped / Hyper-Bent Wrist Fix: CMU 61_08 & 80_55",
        f"61_08 Hand tw/sw -> {aft_man['61_08'].get('max_hand_twist_deg')} / {aft_man['61_08'].get('max_hand_swing_deg')} deg (was 176.9 / 131.8)  |  "
        f"80_55 -> {aft_man['80_55'].get('max_hand_twist_deg')} / {aft_man['80_55'].get('max_hand_swing_deg')} deg (was 170.8 / 138.8)",
        [("BEFORE\n(Phase 4)", rb61 + rb80), ("AFTER\n(Phase 5)", ra61 + ra80)],
        out_dir / "fix_61_08_80_55_wrist_flip.png",
    )

    # 4. 111_07 & 126_07 palm inversion + ForeArm twist transfer (close-up on upper body & arms)
    f111 = _pick_peak_frames(backup / "111_07.npz", rel / aft_man["111_07"]["npz_path"], b23_to_77, "wrist", 2)
    f126 = _pick_peak_frames(backup / "126_07.npz", rel / aft_man["126_07"]["npz_path"], b23_to_77, "forearm", 2)
    rb111, ra111 = _render_pair_rows("111_07", f111, np.array([0.95, 0.25, 0.95]), focus_joint=8, fov=46.0, show_c3d=True)
    rb126, ra126 = _render_pair_rows("126_07", f126, np.array([1.05, 0.45, 0.85]), focus_joint=3, fov=46.0, show_c3d=True)
    _compose_sheet(
        "Palm Inversion & Lossless ForeArm->Hand Twist Transfer: CMU 111_07 & 126_07",
        f"111_07 ForeArm tw -> {aft_man['111_07'].get('max_forearm_twist_deg')} deg  |  "
        f"126_07 Arm tw -> {aft_man['126_07'].get('max_arm_twist_deg')} deg, ForeArm tw -> {aft_man['126_07'].get('max_forearm_twist_deg')} deg",
        [("BEFORE\n(Phase 4)", rb111 + rb126), ("AFTER\n(Phase 5)", ra111 + ra126)],
        out_dir / "fix_111_07_126_07_palm_forearm.png",
    )

    # 5. 144_32 clavicle spin (+90.7° -> Kimodo-SOMA scapulohumeral rhythm) & 144_01 overhead shoulder
    f144_32 = _pick_peak_frames(backup / "144_32.npz", rel / aft_man["144_32"]["npz_path"], b23_to_77, "clavicle", 2)
    f144_01 = _pick_peak_frames(backup / "144_01.npz", rel / aft_man["144_01"]["npz_path"], b23_to_77, "clavicle", 2)
    rb32, ra32 = _render_pair_rows("144_32", f144_32, np.array([0.85, 0.25, 1.05]), focus_joint=3, fov=42.0, show_c3d=True)
    rb01, ra01 = _render_pair_rows("144_01", f144_01, np.array([0.95, 0.20, 1.05]), focus_joint=3, fov=44.0, show_c3d=True)
    _compose_sheet(
        "Shoulder / Clavicle Fix via Kimodo-SOMA Prior: CMU 144_32 & 144_01",
        f"144_32 Clav tw -> {aft_man['144_32'].get('max_clavicle_twist_deg')} deg (was 90.7)  |  "
        f"144_01 ForeArm tw -> {aft_man['144_01'].get('max_forearm_twist_deg')} deg (was 75.4), Clav tw -> {aft_man['144_01'].get('max_clavicle_twist_deg')} deg",
        [("BEFORE\n(Phase 4)", rb32 + rb01), ("AFTER\n(Phase 5)", ra32 + ra01)],
        out_dir / "fix_144_32_shoulder_clavicle.png",
    )

    # 6. Offline viewer LBS rig comparison: 23-bone folded vs 55-bone procedural twist vs SOMALayer(corr=T)
    pub_names = list(layer.public_joint_names)
    p77_idx = {n: i - 1 for i, n in enumerate(pub_names) if i > 0}
    cases = [
        ("LeftHand +90°\nPronation", "LeftHand", 90.0, np.array([0.46, 0.42, 0.0]), np.array([0.0, 0.08, 0.88])),
        ("LeftArm +120°\nTwist", "LeftArm", 120.0, np.array([0.36, 0.40, 0.0]), np.array([0.04, 0.12, 0.86])),
    ]
    row_23, row_55, row_gt = [], [], []
    rig_old_d = {k: rig_old[k] for k in rig_old.files}
    rig_new_d = {k: rig_new[k] for k in rig_new.files}
    faces_old = rig_old["faces"].astype(np.int32)
    faces_new = rig_new["faces"].astype(np.int32)
    for lbl, jn, deg, tgt, off in cases:
        p77 = np.zeros((1, 77, 3), dtype=np.float32)
        p77[0, p77_idx[jn], 0] = math.radians(deg)
        tr = np.zeros((1, 3), dtype=np.float32)
        sp = np.ones((1, 60), dtype=np.float32)
        M_old, _ = compute_soma_skin_matrices(rig_old_d, p77, tr, sp)
        v_old = skin_vertices_lbs(rig_old_d, M_old)[0]
        M_new, _ = compute_soma_skin_matrices(rig_new_d, p77, tr, sp)
        v_new = skin_vertices_lbs(rig_new_d, M_new)[0]
        with torch.no_grad():
            layer.prepare_identity(torch.zeros(1, 128, device=device), torch.ones(1, 60, device=device))
            v_gt = layer.pose(poses=torch.from_numpy(p77).to(device), transl=torch.zeros(1, 3, device=device), apply_correctives=True)["vertices"][0].cpu().numpy()
        eye = tgt + off
        tag = lbl.replace("\n", " ")
        row_23.append(_render_panel(v_old, faces_old, eye, tgt, 340, 240, fov_deg=38.0, base_rgb=(0.86, 0.68, 0.68), draw_grid=False, badge=f"{tag} | 23-bone (no twist)", badge_color=(255, 165, 165)))
        row_55.append(_render_panel(v_new, faces_new, eye, tgt, 340, 240, fov_deg=38.0, base_rgb=(0.72, 0.85, 0.88), draw_grid=False, badge=f"{tag} | 55-bone (exact twist)", badge_color=(150, 250, 200)))
        row_gt.append(_render_panel(v_gt, faces, eye, tgt, 340, 240, fov_deg=38.0, base_rgb=(0.78, 0.84, 0.92), draw_grid=False, badge=f"{tag} | SOMALayer corr=T", badge_color=(180, 220, 255)))
    _compose_sheet(
        "Offline Viewer Rig Upgrade: 23-Bone Folded vs. 55-Bone Procedural Twist Rig",
        "Restoring SOMA's 32 procedural twist bones (162 KB, zero-CUDA) eliminates fake wrist/arm LBS collapse (0.001 mm p95 vs SOMALayer)",
        [("BEFORE\n23-Bone", row_23), ("AFTER\n55-Bone", row_55), ("Reference\ncorr=True", row_gt)],
        out_dir / "fix_viewer_procedural_twists.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
