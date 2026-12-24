#!/usr/bin/env python3
"""Render refreshed static QA contact sheets and hero showcase PNGs (CPU-only).

Uses the bundled 55-bone `viewer_assets/soma_mid_rig.npz` (fallback: `soma_low_rig.npz`)
with zero CUDA / `py-soma-x` dependency, honoring full 60 Hz C3D synchronization and
current `manifest.json` metrics.

Outputs:
  1. `qa_sheets/qa_<clip>.png` (14 curated 5-frame x 3-panel sheets)
  2. `docs/images/example_amc_vs_c3d_neural.png` (6-clip hero AMC vs. CMU-Mocap-SOMA)
  3. `docs/images/example_curated_arm_rescue_v5.png` (4-clip curated arm/wrist rescue)

Example:
    python scripts/render_qa_sheets.py --root . --cmu-asf-dir /path/to/cmu_asf_amc
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmu_io import load_cmu_asf_amc  # noqa: E402
from render_compare_video import (  # noqa: E402
    BG_COLOR,
    CMU_LEFT,
    CMU_RIGHT,
    FILL_LIGHT,
    KEY_LIGHT,
    _draw_floor_grid,
    _load_font,
    _look_at,
    _persp,
    _proj,
    _render_c3d_markers,
    _render_cmu_stick,
    _render_soma_mesh,
)
from soma_skin_rig import compute_soma_skin_matrices, skin_vertices_lbs  # noqa: E402
from viewer_common import find_asf_root, find_c3d_root, load_aligned_c3d_clip  # noqa: E402

QA_SHEET_CLIPS = [
    "02_01", "117_05", "126_01", "126_07", "127_32",
    "138_42", "138_54", "143_21", "144_01", "144_05",
    "144_32", "23_17", "24_01", "69_35",
]

HERO_AMC_VS_SOMA = [
    ("05_05", 172, "AMC femur flip"),
    ("05_16", 256, "AMC pelvis twist"),
    ("104_26", 375, "AMC legs off"),
    ("89_03", 198, "AMC + pelvis swap"),
    ("90_19", 315, "AMC drift"),
    ("126_02", 440, "179 deg counter-twist"),
]

HERO_CURATED_ARM_RESCUE = [
    ("01_14", 270, "Counter-twist & elbow"),
    ("126_02", 440, "179 deg arm-hand twist"),
    ("88_05", 75, "46.5 mm AMC divergence"),
    ("13_34", 610, "Ladder hand jitter"),
]


def _scan_raw_maps(asf_root: str, c3d_root: str) -> tuple[dict[str, str], dict[str, str], dict[str, str], bool]:
    asf_map: dict[str, str] = {}
    amc_map: dict[str, str] = {}
    if asf_root:
        for dp, _, files in os.walk(asf_root):
            sub = os.path.basename(dp)
            for fn in files:
                low = fn.lower()
                full = os.path.join(dp, fn)
                if low.endswith(".asf"):
                    asf_map[sub] = full
                    asf_map[sub.lstrip("0") or "0"] = full
                elif low.endswith(".amc"):
                    amc_map[os.path.splitext(fn)[0]] = full
    c3d_map: dict[str, str] = {}
    has_c3d = False
    if c3d_root:
        try:
            import c3d  # noqa: F401
            has_c3d = True
            for dp, _, files in os.walk(c3d_root):
                for fn in files:
                    if fn.lower().endswith(".c3d"):
                        c3d_map[os.path.splitext(fn)[0]] = os.path.join(dp, fn)
        except ImportError:
            print("[WARN] python `c3d` package not installed; omitting C3D overlays.", flush=True)
    return asf_map, amc_map, c3d_map, has_c3d


def _load_clip_bundle(
    rec: dict[str, Any],
    root: Path,
    rig_data: dict[str, np.ndarray],
    b23_idx: dict[str, int],
    asf_map: dict[str, str],
    amc_map: dict[str, str],
    c3d_map: dict[str, str],
    has_c3d: bool,
    frame_ids: np.ndarray,
) -> dict[str, Any]:
    cid = rec["clip_id"]
    npz_path = root / rec["npz_path"]
    d = np.load(npz_path, allow_pickle=False)
    poses77 = d["poses"].astype(np.float32)
    transl = d["transl"].astype(np.float32)
    sp = d["scale_params"].astype(np.float32).reshape(-1)
    M_all, wp_all = compute_soma_skin_matrices(rig_data, poses77, transl, sp)
    T_tot = M_all.shape[0]
    fids = np.clip(frame_ids, 0, T_tot - 1)
    verts = skin_vertices_lbs(rig_data, M_all[fids])
    soma_jp = wp_all[fids]

    cmu_gp = cmu_gr = cmu_names = cmu_parents = None
    ts = te = 0
    stride_src = 2 if rec.get("source_fps", 120.0) >= 100.0 else 1
    amc_p = amc_map.get(cid)
    asf_p = asf_map.get(rec["subject"]) or asf_map.get(rec["subject"].lstrip("0") or "0")
    if rec.get("has_amc") and amc_p and asf_p:
        cmu = load_cmu_asf_amc(asf_p, amc_p)
        gp = cmu["global_positions"].astype(np.float64)
        gr = cmu["global_rotations"].astype(np.float64)
        idx = cmu["idx"]
        F = gp.shape[0]
        rn = np.linalg.norm(gp[:, idx["root"]], axis=-1)
        rdp = np.linalg.norm(np.diff(gp[:, idx["root"]], axis=0), axis=-1)
        te = F
        kk = 0
        while kk < F - 1 and rn[kk] < 1e-4:
            kk += 1
        if 0 < kk < F - 1 and rdp[kk - 1] > 0.15:
            ts = kk
        elif F > 4 and rdp[0] > 0.25:
            ts = 1
        ke = F - 1
        while ke > ts + 1 and rn[ke] < 1e-4:
            ke -= 1
        if ke < F - 1 and rdp[ke] > 0.15:
            te = ke + 1
        elif te - ts > 4 and rdp[te - 2] > 0.25:
            te -= 1
        gp, gr = gp[ts:te][::stride_src], gr[ts:te][::stride_src]
        lat0 = 0.5 * ((gp[0, idx["lfemur"]] - gp[0, idx["rfemur"]]) + (gp[0, idx["lhumerus"]] - gp[0, idx["rhumerus"]]))
        fwd0 = np.cross(lat0, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(fwd0) < 1e-6:
            fwd0 = np.array([0.0, 0.0, 1.0])
        yaw0 = math.atan2(float(fwd0[0]), float(fwd0[2]))
        c, s = math.cos(-yaw0), math.sin(-yaw0)
        Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
        gp = np.einsum("ij,tnj->tni", Ry, gp)
        gr = np.einsum("ij,tnjk->tnik", Ry, gr)
        xz0 = gp[0, idx["root"], [0, 2]].copy()
        gp[:, :, 0] -= xz0[0]
        gp[:, :, 2] -= xz0[1]
        f_ids = [idx[j] for j in ("lfoot", "ltoes", "rfoot", "rtoes") if j in idx]
        gp[:, :, 1] -= float(np.percentile(gp[:, f_ids, 1], 1.0)) if f_ids else 0.0
        cmu_gp, cmu_gr = gp, gr
        cmu_names, cmu_parents = cmu["names"], cmu["parents"]

    c3d_pts = c3d_msk = None
    if rec.get("has_c3d") and has_c3d and cid in c3d_map:
        c3d_full = load_aligned_c3d_clip(
            c3d_map[cid],
            rec,
            wp_all,
            b23_idx,
            cmu_trim_start=ts,
            cmu_trim_end=te,
            cmu_stride=stride_src,
            cmu_root_pos=(cmu_gp[:, 0] if cmu_gp is not None else None),
            max_sample_frames=60,
        )
        if c3d_full is not None and c3d_full["n_frames"] > 0:
            sel_c = np.minimum(fids, c3d_full["n_frames"] - 1)
            c3d_pts = c3d_full["pts"][sel_c]
            c3d_msk = c3d_full["mask"][sel_c].astype(bool)

    return {
        "T_tot": T_tot,
        "fids": fids,
        "verts": verts,
        "soma_jp": soma_jp,
        "cmu_gp": cmu_gp,
        "cmu_gr": cmu_gr,
        "cmu_names": cmu_names,
        "cmu_parents": cmu_parents,
        "c3d_pts": c3d_pts,
        "c3d_msk": c3d_msk,
    }


def _overlay_markers(
    img: np.ndarray,
    pts: np.ndarray,
    msk: np.ndarray,
    view: np.ndarray,
    proj: np.ndarray,
    w: int,
    h: int,
    radius: int = 3,
) -> np.ndarray:
    if not msk.any():
        return img
    uv, z = _proj(pts[msk], view, proj, w, h)
    for oi in np.argsort(-z):
        if z[oi] <= 0 or z[oi] >= 1:
            continue
        x, y = int(round(uv[oi, 0])), int(round(uv[oi, 1]))
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(img, (x, y), radius + 1, (15, 20, 29), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), radius, (78, 245, 178), -1, cv2.LINE_AA)
    return img


def _compute_camera(
    verts: np.ndarray,
    hips: np.ndarray,
    c3d_pts: np.ndarray | None = None,
    c3d_msk: np.ndarray | None = None,
    cmu_gp: np.ndarray | None = None,
    azim_deg: float = 42.0,
    elev_deg: float = 12.0,
    fov_deg: float = 40.0,
    min_dist: float = 2.75,
    pad_scale: float = 1.28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a camera centered on the pose that avoids clipping hands/feet/head."""
    all_pts = [verts]
    if cmu_gp is not None:
        all_pts.append(cmu_gp)
    if c3d_pts is not None and c3d_msk is not None and c3d_msk.any():
        p_valid = c3d_pts[c3d_msk]
        d_hip = np.linalg.norm(p_valid - hips[None, :], axis=-1)
        p_near = p_valid[d_hip < 1.8]
        if p_near.shape[0] > 0:
            all_pts.append(p_near)
    cat = np.concatenate(all_pts, axis=0)
    lo = cat.min(axis=0)
    hi = cat.max(axis=0)
    tgt = 0.5 * (lo + hi)
    # Keep target Y smoothly grounded if nearly standard height
    span_y = float(hi[1] - lo[1])
    span_xz = float(max(hi[0] - lo[0], hi[2] - lo[2]))
    half_ext = 0.5 * max(span_y, span_xz * 0.85) * pad_scale
    tan_h = math.tan(math.radians(fov_deg) * 0.5)
    dist = max(min_dist, half_ext / max(tan_h, 1e-4))
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    offset = np.array([
        dist * math.cos(el) * math.sin(az),
        dist * math.sin(el),
        dist * math.cos(el) * math.cos(az),
    ], dtype=np.float64)
    eye = tgt + offset
    return _look_at(eye, tgt), tgt, np.array([hips[0], hips[2]], dtype=np.float64)


def _draw_panel_label(
    img: np.ndarray,
    text: str,
    bg_rgb: tuple[int, int, int] = (20, 26, 36),
    fg_rgb: tuple[int, int, int] = (228, 236, 248),
    font=None,
    centered: bool = False,
) -> np.ndarray:
    pil = Image.fromarray(img)
    dr = ImageDraw.Draw(pil, "RGBA")
    f = font or _load_font(12)
    bbox = dr.textbbox((0, 0), text, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if centered:
        h, w = img.shape[:2]
        x0 = (w - tw) // 2 - 8
        y0 = (h - th) // 2 - 6
    else:
        x0, y0 = 6, 6
    dr.rectangle([x0, y0, x0 + tw + 12, y0 + th + 8], fill=(bg_rgb[0], bg_rgb[1], bg_rgb[2], 210))
    dr.text((x0 + 6, y0 + 4), text, fill=fg_rgb, font=f)
    return np.array(pil)


def _format_metrics_line(rec: dict[str, Any]) -> str:
    m_s = (
        f"m_rmse={rec.get('marker_rmse_inlier_mm'):.2f}mm"
        if rec.get("marker_rmse_inlier_mm") is not None
        else f"limb={rec.get('limb_dir_err_deg'):.2f} deg"
        if rec.get("limb_dir_err_deg") is not None
        else "m_rmse=n/a"
    )
    if rec.get("marker_rmse_inlier_mm") is not None and rec.get("limb_dir_err_deg") is not None:
        m_s += f"  |  limb={rec.get('limb_dir_err_deg'):.2f} deg"
    hd_raw = rec.get("head_dot_up_raw")
    hd_fin = rec.get("head_dot_up")
    hd_s = f"{hd_raw:.3f}->{hd_fin:.3f}" if hd_raw is not None and hd_fin is not None else (f"{hd_fin:.3f}" if hd_fin is not None else "n/a")
    av_raw = rec.get("raw_max_ee_ang_vel_deg_s")
    av_fin = rec.get("max_ee_ang_vel_deg_s")
    av_s = f"{av_raw:.1f}->{av_fin:.1f} deg/s" if av_raw is not None and av_fin is not None else f"{av_fin:.1f} deg/s"
    jk_raw = rec.get("raw_max_ee_pos_jerk_m_s3")
    jk_fin = rec.get("max_ee_pos_jerk_m_s3")
    jk_s = f"{jk_raw:.0f}->{jk_fin:.0f} m/s^3" if jk_raw is not None and jk_fin is not None else f"{jk_fin:.0f} m/s^3"
    return f"{m_s}  |  hd={hd_s}  |  ee_av={av_s}  |  jerk={jk_s}"


def _render_qa_sheet(
    rec: dict[str, Any],
    root: Path,
    rig_data: dict[str, np.ndarray],
    faces: np.ndarray,
    b23_idx: dict[str, int],
    asf_map: dict[str, str],
    amc_map: dict[str, str],
    c3d_map: dict[str, str],
    has_c3d: bool,
    out_path: Path,
) -> None:
    T_tot = int(rec["n_frames_60fps"])
    fids = np.linspace(0, max(T_tot - 1, 0), 5).round().astype(np.int64)
    bun = _load_clip_bundle(rec, root, rig_data, b23_idx, asf_map, amc_map, c3d_map, has_c3d, fids)

    pw, ph = 360, 340
    hdr_h, col_h, pad = 74, 28, 6
    cols = [
        "CMU Original (+Y green, +Z yellow)",
        "C3D Real Optical Markers",
        f"CMU-Mocap-SOMA 55-bone ({rec['solver_mode']})",
    ]
    W = len(cols) * pw + (len(cols) + 1) * pad
    H = hdr_h + col_h + 5 * ph + 6 * pad

    canvas = Image.new("RGB", (W, H), (20, 26, 36))
    dr = ImageDraw.Draw(canvas)
    f16, f12, f11 = _load_font(16), _load_font(12), _load_font(11)
    desc = (rec.get("activity_description") or "").strip()[:64]
    dup = " [DUP]" if rec.get("is_duplicate") else ""
    tier = rec["quality_tier"].upper()
    title_parts = [f"CMU {rec['clip_id']}"]
    if desc:
        title_parts.append(desc)
    title_parts.extend([f"mode={rec['solver_mode']}", f"T60={T_tot}", f"{tier}{dup}"])
    dr.text((12, 8), "  |  ".join(title_parts), fill=(240, 246, 255), font=f16)
    dr.text((12, 32), _format_metrics_line(rec), fill=(162, 224, 198), font=f12)
    dr.text((12, 52), f"frames(60fps): {fids.tolist()}", fill=(170, 186, 206), font=f11)

    for ci, ct in enumerate(cols):
        x0 = pad + ci * (pw + pad)
        dr.rectangle([x0, hdr_h, x0 + pw, hdr_h + col_h - 2], fill=(32, 42, 60))
        dr.text((x0 + 8, hdr_h + 6), ct, fill=(228, 236, 248), font=f12)

    img_np = np.array(canvas)
    proj = _persp(40.0, pw / ph)

    for ri in range(5):
        hips = bun["soma_jp"][ri, 0].astype(np.float64)
        gp_aligned = None
        if bun["cmu_gp"] is not None:
            cf = min(int(fids[ri]), bun["cmu_gp"].shape[0] - 1)
            gp_aligned = bun["cmu_gp"][cf].copy()
            gp_aligned[:, 0] += hips[0] - gp_aligned[0, 0]
            gp_aligned[:, 2] += hips[2] - gp_aligned[0, 2]
        c3d_p = bun["c3d_pts"][ri] if bun["c3d_pts"] is not None else None
        c3d_m = bun["c3d_msk"][ri] if bun["c3d_msk"] is not None else None

        view, _, center_xz = _compute_camera(
            bun["verts"][ri],
            hips,
            c3d_p,
            c3d_m,
            gp_aligned,
            azim_deg=42.0,
            elev_deg=11.0,
            fov_deg=40.0,
            min_dist=2.75,
            pad_scale=1.24,
        )

        # Col 0: CMU Original
        if gp_aligned is not None:
            cf = min(int(fids[ri]), bun["cmu_gp"].shape[0] - 1)
            pan0 = _render_cmu_stick(gp_aligned, bun["cmu_gr"][cf], bun["cmu_names"], bun["cmu_parents"], view, proj, pw, ph)
        else:
            pan0 = np.broadcast_to(BG_COLOR, (ph, pw, 3)).copy()
            _draw_floor_grid(pan0, view, proj, np.array([center_xz[0], 0.0, center_xz[1]]))
            pan0 = _draw_panel_label(pan0, "No raw ASF/AMC (C3D-only)", fg_rgb=(176, 192, 212), font=f12, centered=True)

        # Col 1: C3D Real Optical Markers
        if c3d_p is not None and c3d_m is not None:
            pan1 = _render_c3d_markers(c3d_p, c3d_m, center_xz, view, proj, pw, ph)
        else:
            pan1 = np.broadcast_to(BG_COLOR, (ph, pw, 3)).copy()
            _draw_floor_grid(pan1, view, proj, np.array([center_xz[0], 0.0, center_xz[1]]))
            pan1 = _draw_panel_label(pan1, "No C3D file (AMC-only)", fg_rgb=(176, 192, 212), font=f12, centered=True)

        # Col 2: SOMA-X 55-bone Mesh
        pan2 = _render_soma_mesh(bun["verts"][ri], faces, center_xz, view, proj, pw, ph)
        pan0 = _draw_panel_label(pan0, f"f={int(fids[ri])} ({fids[ri]/60.0:.2f}s)", bg_rgb=(18, 24, 34), fg_rgb=(205, 220, 238), font=f11)

        y0 = hdr_h + col_h + ri * (ph + pad) + pad
        for ci, pan in enumerate((pan0, pan1, pan2)):
            x0 = pad + ci * (pw + pad)
            img_np[y0 : y0 + ph, x0 : x0 + pw] = pan

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_np).save(out_path, optimize=True)


def _render_hero_comparison(
    title: str,
    subtitle: str,
    items: list[tuple[str, int, str]],
    clip_map: dict[str, dict[str, Any]],
    root: Path,
    rig_data: dict[str, np.ndarray],
    faces: np.ndarray,
    b23_idx: dict[str, int],
    asf_map: dict[str, str],
    amc_map: dict[str, str],
    c3d_map: dict[str, str],
    has_c3d: bool,
    out_path: Path,
) -> None:
    pw, ph = 360, 360
    left_w, hdr_h, pad = 164, 68, 8
    n_cols = len(items)
    W = left_w + n_cols * pw + (n_cols + 1) * pad
    H = hdr_h + 2 * ph + 3 * pad

    canvas = Image.new("RGB", (W, H), (20, 26, 36))
    dr = ImageDraw.Draw(canvas)
    f18, f13, f12 = _load_font(18), _load_font(13), _load_font(12)
    dr.text((16, 12), title, fill=(242, 248, 255), font=f18)
    dr.text((16, 38), subtitle, fill=(168, 198, 224), font=f13)

    # Row labels on left strip
    row_top_y = hdr_h + pad
    row_bot_y = hdr_h + 2 * pad + ph
    dr.rectangle([pad, row_top_y, pad + left_w - pad, row_top_y + ph], fill=(30, 41, 59))
    dr.text((22, row_top_y + ph // 2 - 22), "RAW CMU\nASF/AMC", fill=(216, 228, 242), font=f13, spacing=6)

    dr.rectangle([pad, row_bot_y, pad + left_w - pad, row_bot_y + ph], fill=(16, 52, 44))
    dr.text((22, row_bot_y + ph // 2 - 28), "AFTER\nCMU-Mocap-SOMA\n(55-bone mid)", fill=(166, 244, 212), font=f13, spacing=6)

    img_np = np.array(canvas)
    proj = _persp(40.0, pw / ph)

    for ci, (cid, f_req, note) in enumerate(items):
        rec = clip_map[cid]
        bun = _load_clip_bundle(
            rec, root, rig_data, b23_idx, asf_map, amc_map, c3d_map, has_c3d,
            np.array([f_req], dtype=np.int64),
        )
        f_act = int(bun["fids"][0])
        hips = bun["soma_jp"][0, 0].astype(np.float64)
        gp_aligned = None
        if bun["cmu_gp"] is not None:
            cf = min(f_act, bun["cmu_gp"].shape[0] - 1)
            gp_aligned = bun["cmu_gp"][cf].copy()
            gp_aligned[:, 0] += hips[0] - gp_aligned[0, 0]
            gp_aligned[:, 2] += hips[2] - gp_aligned[0, 2]
        c3d_p = bun["c3d_pts"][0] if bun["c3d_pts"] is not None else None
        c3d_m = bun["c3d_msk"][0] if bun["c3d_msk"] is not None else None

        # Choose slightly more front-facing angles on crouch/arm clips for clarity
        azim = 34.0 if cid in ("104_26", "90_01", "90_19", "126_02") else 42.0
        elev = 14.0 if cid in ("104_26", "90_19", "126_02") else 10.0
        view, _, center_xz = _compute_camera(
            bun["verts"][0],
            hips,
            c3d_p,
            c3d_m,
            gp_aligned,
            azim_deg=azim,
            elev_deg=elev,
            fov_deg=40.0,
            min_dist=2.55,
            pad_scale=1.26,
        )

        # Top panel: Raw CMU ASF/AMC + real green C3D optical markers
        if gp_aligned is not None:
            cf = min(f_act, bun["cmu_gp"].shape[0] - 1)
            top = _render_cmu_stick(gp_aligned, bun["cmu_gr"][cf], bun["cmu_names"], bun["cmu_parents"], view, proj, pw, ph)
        else:
            top = np.broadcast_to(BG_COLOR, (ph, pw, 3)).copy()
            _draw_floor_grid(top, view, proj, np.array([center_xz[0], 0.0, center_xz[1]]))
        if c3d_p is not None and c3d_m is not None:
            _overlay_markers(top, c3d_p, c3d_m, view, proj, pw, ph, radius=3)
        top = _draw_panel_label(top, f"{cid} f={f_act} | {note}", bg_rgb=(26, 34, 48), fg_rgb=(255, 214, 152), font=f12)

        # Bottom panel: Solved SOMA-X 55-bone mesh + same green C3D optical markers
        bot = _render_soma_mesh(bun["verts"][0], faces, center_xz, view, proj, pw, ph)
        if c3d_p is not None and c3d_m is not None:
            _overlay_markers(bot, c3d_p, c3d_m, view, proj, pw, ph, radius=3)
        rmse = rec.get("marker_rmse_inlier_mm")
        tier = rec["quality_tier"].upper()
        rmse_s = f"{rmse:.1f} mm {tier}" if rmse is not None else tier
        bot = _draw_panel_label(bot, f"{cid} f={f_act} | {rmse_s}", bg_rgb=(16, 46, 38), fg_rgb=(176, 248, 214), font=f12)

        x0 = left_w + pad + ci * (pw + pad)
        img_np[row_top_y : row_top_y + ph, x0 : x0 + pw] = top
        img_np[row_bot_y : row_bot_y + ph, x0 : x0 + pw] = bot

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_np).save(out_path, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Refresh static QA sheets and hero comparison PNGs for CMU-Mocap-SOMA")
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--cmu-asf-dir", default="")
    ap.add_argument("--cmu-c3d-dir", default="")
    ap.add_argument("--rig", default="")
    ap.add_argument("--skip-qa-sheets", action="store_true")
    ap.add_argument("--skip-heroes", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root).resolve()
    if args.rig:
        rig_path = Path(args.rig).resolve()
    else:
        mid_rig = root / "viewer_assets" / "soma_mid_rig.npz"
        low_rig = root / "viewer_assets" / "soma_low_rig.npz"
        rig_path = mid_rig if mid_rig.exists() else low_rig

    rig = np.load(rig_path, allow_pickle=False)
    rig_data = {k: rig[k] for k in rig.files}
    faces = rig["faces"].astype(np.int32)
    b23_idx = {str(n): i for i, n in enumerate(rig["body23_names"])}

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    clip_map = {r["clip_id"]: r for r in manifest["clips"] if r.get("status") == "ok" and r.get("npz_path")}

    asf_found = find_asf_root(root, args.cmu_asf_dir)
    c3d_found = find_c3d_root(root, args.cmu_c3d_dir)
    asf_root = str(asf_found) if asf_found is not None else ""
    c3d_root = str(c3d_found) if c3d_found is not None else ""
    asf_map, amc_map, c3d_map, has_c3d = _scan_raw_maps(asf_root, c3d_root)
    print(f"Rig: {rig_path.name} ({rig['faces'].shape[0]} faces) | ASF: {asf_root or '(none)'} | C3D: {c3d_root or '(none)'} ({len(c3d_map)} files)", flush=True)

    if not args.skip_qa_sheets:
        qa_dir = root / "qa_sheets"
        qa_dir.mkdir(parents=True, exist_ok=True)
        for i, cid in enumerate(QA_SHEET_CLIPS, 1):
            out_p = qa_dir / f"qa_{cid}.png"
            _render_qa_sheet(clip_map[cid], root, rig_data, faces, b23_idx, asf_map, amc_map, c3d_map, has_c3d, out_p)
            print(f"  [QA {i}/{len(QA_SHEET_CLIPS)}] {out_p.name} ({out_p.stat().st_size / 1024:.0f} KB)", flush=True)

    if not args.skip_heroes:
        img_dir = root / "docs" / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        p1 = img_dir / "example_amc_vs_c3d_neural.png"
        _render_hero_comparison(
            title="Raw CMU ASF/AMC vs. CMU-Mocap-SOMA (C3D + SOMA-DAMO v5 + Solving)",
            subtitle="Identical camera & green C3D optical markers | Top: Raw CMU ASF/AMC skeleton | Bottom: Solved NVlabs/SOMA-X 55-bone mesh",
            items=HERO_AMC_VS_SOMA,
            clip_map=clip_map,
            root=root,
            rig_data=rig_data,
            faces=faces,
            b23_idx=b23_idx,
            asf_map=asf_map,
            amc_map=amc_map,
            c3d_map=c3d_map,
            has_c3d=has_c3d,
            out_path=p1,
        )
        print(f"  [HERO 1/2] {p1.name} ({p1.stat().st_size / 1024:.0f} KB)", flush=True)

        p2 = img_dir / "example_curated_arm_rescue_v5.png"
        _render_hero_comparison(
            title="Curated Pure-C3D Arm, Wrist & Ladder-Jitter Rescue (CMU-Mocap-SOMA v5)",
            subtitle="Identical camera & green C3D optical markers | Top: Raw CMU ASF/AMC skeleton | Bottom: Solved NVlabs/SOMA-X 55-bone mesh",
            items=HERO_CURATED_ARM_RESCUE,
            clip_map=clip_map,
            root=root,
            rig_data=rig_data,
            faces=faces,
            b23_idx=b23_idx,
            asf_map=asf_map,
            amc_map=amc_map,
            c3d_map=c3d_map,
            has_c3d=has_c3d,
            out_path=p2,
        )
        print(f"  [HERO 2/2] {p2.name} ({p2.stat().st_size / 1024:.0f} KB)", flush=True)

    print(f"DONE in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
