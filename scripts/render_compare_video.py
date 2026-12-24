#!/usr/bin/env python3
"""Render side-by-side H.264 MP4 comparison videos (CMU Original | C3D Markers | SOMA-X 3D Mesh).

Works on ANY machine with `numpy`, `scipy`, `opencv-python-headless`, `pillow`, and `ffmpeg`
(zero CUDA / py-soma-x required when using `viewer_assets/soma_mid_rig.npz` or `soma_low_rig.npz`).

Examples:
    python scripts/render_compare_video.py --showcase --workers 12 --fps 30
    python scripts/render_compare_video.py --clips 02_01 24_01 144_01 --fps 60
    python scripts/render_compare_video.py --tier bronze --workers 8
    python scripts/render_compare_video.py --all --workers 16 --fps 30
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from soma_skin_rig import compute_soma_skin_matrices, skin_vertices_lbs  # noqa: E402
from viewer_common import (  # noqa: E402
    find_asf_root,
    find_c3d_root,
    load_aligned_c3d_clip,
)

SHOWCASE_CLIPS = [
    "02_01", "18_08", "126_01", "24_01",
    "127_32", "143_21", "144_01", "144_05",
    "138_54", "117_05", "69_35", "60_06",
]

BG_COLOR = np.array([15, 20, 29], dtype=np.uint8)
KEY_LIGHT = np.array([-0.55, 0.65, 0.52], dtype=np.float64)
KEY_LIGHT /= np.linalg.norm(KEY_LIGHT)
FILL_LIGHT = np.array([0.55, 0.25, -0.45], dtype=np.float64)
FILL_LIGHT /= np.linalg.norm(FILL_LIGHT)
CMU_LEFT = {"lhipjoint", "lfemur", "ltibia", "lfoot", "ltoes", "lclavicle", "lhumerus", "lradius", "lwrist", "lhand", "lfingers", "lthumb"}
CMU_RIGHT = {"rhipjoint", "rfemur", "rtibia", "rfoot", "rtoes", "rclavicle", "rhumerus", "rradius", "rwrist", "rhand", "rfingers", "rthumb"}


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-8, v / np.maximum(n, 1e-8), 0.0)


def _look_at(eye: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    up = np.array([0.0, 1.0, 0.0])
    f = _unit(tgt - eye)
    s = _unit(np.cross(f, up))
    u = np.cross(s, f)
    M = np.eye(4, dtype=np.float64)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[0, 3], M[1, 3], M[2, 3] = -np.dot(s, eye), -np.dot(u, eye), np.dot(f, eye)
    return M


def _persp(fov_deg: float, aspect: float, zn: float = 0.1, zf: float = 50.0) -> np.ndarray:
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


def _draw_floor_grid(img: np.ndarray, view: np.ndarray, proj: np.ndarray, tgt: np.ndarray) -> np.ndarray:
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
            p0 = (int(round(uv[i, 0])), int(round(uv[i, 1])))
            p1 = (int(round(uv[i + 1, 0])), int(round(uv[i + 1, 1])))
            cv2.line(img, p0, p1, (38, 52, 70), 1, cv2.LINE_AA)
    return img


def _render_cmu_stick(
    gp: np.ndarray, gr: np.ndarray, names: list[str], parents: list[int],
    view: np.ndarray, proj: np.ndarray, w: int, h: int,
) -> np.ndarray:
    img = np.broadcast_to(BG_COLOR, (h, w, 3)).copy()
    tgt_mid = np.array([gp[0, 0], 0.0, gp[0, 2]])
    _draw_floor_grid(img, view, proj, tgt_mid)
    uv, z = _proj(gp, view, proj, w, h)
    idx = {n: i for i, n in enumerate(names)}
    prims = []
    for i, nm in enumerate(names):
        p = parents[i]
        if p < 0 or np.linalg.norm(gp[i] - gp[p]) < 1e-4:
            continue
        col = (70, 220, 255) if nm in CMU_LEFT else ((255, 130, 75) if nm in CMU_RIGHT else (220, 240, 232))
        prims.append((0.5 * (float(z[i]) + float(z[p])), "b", (p, i, col)))
    hi = idx["head"]
    nose = gp[hi] + gr[hi] @ np.array([0.0, 0.0, 0.17])
    up_tip = gp[hi] + gr[hi] @ np.array([0.0, 0.17, 0.0])
    uv_n, z_n = _proj(np.stack([nose, up_tip]), view, proj, w, h)
    prims.append((float(z_n[0]), "n", (hi, uv_n[0], (255, 235, 90))))
    prims.append((float(z_n[1]), "n", (hi, uv_n[1], (95, 255, 130))))
    prims.sort(key=lambda x: x[0], reverse=True)
    for _, kind, pl in prims:
        if kind == "b":
            p, i, col = pl
            cv2.line(img, (int(round(uv[p, 0])), int(round(uv[p, 1]))), (int(round(uv[i, 0])), int(round(uv[i, 1]))), col, 4, cv2.LINE_AA)
            cv2.circle(img, (int(round(uv[i, 0])), int(round(uv[i, 1]))), 3, (240, 248, 255), -1, cv2.LINE_AA)
        else:
            hi, uvn, col = pl
            cv2.line(img, (int(round(uv[hi, 0])), int(round(uv[hi, 1]))), (int(round(uvn[0])), int(round(uvn[1]))), col, 3, cv2.LINE_AA)
    return img


def _render_c3d_markers(pts: np.ndarray, msk: np.ndarray, center_xz: np.ndarray, view: np.ndarray, proj: np.ndarray, w: int, h: int) -> np.ndarray:
    img = np.broadcast_to(BG_COLOR, (h, w, 3)).copy()
    _draw_floor_grid(img, view, proj, np.array([center_xz[0], 0.0, center_xz[1]]))
    if msk.any():
        uv, z = _proj(pts[msk], view, proj, w, h)
        for oi in np.argsort(-z):
            x, y = int(round(uv[oi, 0])), int(round(uv[oi, 1]))
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(img, (x, y), 4, (15, 20, 29), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 3, (78, 245, 178), -1, cv2.LINE_AA)
    return img


def _render_soma_mesh(verts: np.ndarray, faces: np.ndarray, center_xz: np.ndarray, view: np.ndarray, proj: np.ndarray, w: int, h: int) -> np.ndarray:
    img = np.broadcast_to(BG_COLOR, (h, w, 3)).astype(np.float32).copy()
    img_u8 = img.astype(np.uint8)
    _draw_floor_grid(img_u8, view, proj, np.array([center_xz[0], 0.0, center_xz[1]]))
    img = img_u8.astype(np.float32)

    uv, z_ndc = _proj(verts, view, proj, w, h)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn = _unit(vn)
    cam_pos = -view[:3, :3].T @ view[:3, 3]
    vd = _unit(cam_pos[None, :] - verts)
    nk = np.clip(vn @ KEY_LIGHT, 0.0, 1.0)
    nf = np.clip(vn @ FILL_LIGHT, 0.0, 1.0)
    rim = np.clip(1.0 - np.abs(np.sum(vn * vd, axis=1)), 0.0, 1.0) ** 3
    vcol = np.clip((
        np.array([0.75, 0.81, 0.88])[None, :] * (0.24 + 0.72 * nk[:, None])
        + np.array([0.28, 0.36, 0.50])[None, :] * (0.35 * nf[:, None])
        + np.array([0.38, 0.68, 0.92])[None, :] * (0.22 * rim[:, None])
    ) * 255.0, 0.0, 255.0).astype(np.float32)

    p0, p1, p2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    z0, z1, z2 = z_ndc[faces[:, 0]].astype(np.float32), z_ndc[faces[:, 1]].astype(np.float32), z_ndc[faces[:, 2]].astype(np.float32)
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    valid = (area < -1e-3) & (z0 > 0) & (z1 > 0) & (z2 > 0) & (z0 < 1) & (z1 < 1) & (z2 < 1)
    fv = faces[valid]
    if fv.shape[0] == 0:
        return img_u8
    # Painter-ordered filled triangles for ultra-fast crisp rendering (avg flat+smooth vertex color)
    f_depth = (z0[valid] + z1[valid] + z2[valid]) * (1.0 / 3.0)
    order = np.argsort(-f_depth)
    f_col = (vcol[fv[:, 0]] + vcol[fv[:, 1]] + vcol[fv[:, 2]]) * (1.0 / 3.0)
    pts_all = np.stack([p0[valid], p1[valid], p2[valid]], axis=1).astype(np.int32)
    img_out = img_u8.copy()
    for oi in order:
        c = f_col[oi]
        cv2.fillConvexPoly(img_out, pts_all[oi], (int(c[0]), int(c[1]), int(c[2])), cv2.LINE_AA)
    return img_out


def _load_font(sz: int):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Worker Globals & Single-Clip Renderer
# ---------------------------------------------------------------------------

_CTX: dict[str, Any] = {}


def _init_worker(root_str: str, rig_str: str, asf_root_str: str, c3d_root_str: str) -> None:
    rig = np.load(rig_str, allow_pickle=False)
    asf_map: dict[str, str] = {}
    amc_map: dict[str, str] = {}
    if asf_root_str:
        for dp, _, files in os.walk(asf_root_str):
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
    if c3d_root_str:
        try:
            import c3d  # noqa: F401
            has_c3d = True
            for dp, _, files in os.walk(c3d_root_str):
                for fn in files:
                    if fn.lower().endswith(".c3d"):
                        c3d_map[os.path.splitext(fn)[0]] = os.path.join(dp, fn)
        except ImportError:
            pass

    _CTX.update({
        "root": Path(root_str),
        "rig_data": {k: rig[k] for k in rig.files},
        "faces": rig["faces"].astype(np.int32),
        "b23_idx": {str(n): i for i, n in enumerate(rig["body23_names"])},
        "asf_map": asf_map,
        "amc_map": amc_map,
        "c3d_map": c3d_map,
        "has_c3d": has_c3d,
    })


def _skin_soma_clip(npz_path: Path, frame_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(npz_path, allow_pickle=False)
    poses77_all = d["poses"].astype(np.float32)
    transl_all = d["transl"].astype(np.float32)
    sp = d["scale_params"].astype(np.float32).reshape(-1)
    M_all, wp_all = compute_soma_skin_matrices(_CTX["rig_data"], poses77_all, transl_all, sp)
    fids_c = np.minimum(frame_ids, M_all.shape[0] - 1)
    verts = skin_vertices_lbs(_CTX["rig_data"], M_all[fids_c])
    return verts, wp_all[fids_c], wp_all


def _render_one(task: tuple[dict[str, Any], str, int, float]) -> dict[str, Any]:
    rec, out_dir_str, fps, max_sec = task
    cid = rec["clip_id"]
    out_mp4 = Path(out_dir_str) / f"{cid}.mp4"
    npz_path = _CTX["root"] / rec["npz_path"]
    T_tot = int(rec["n_frames_60fps"])
    step = max(1, round(60 / max(fps, 1)))
    fids = np.arange(0, T_tot, step, dtype=np.int64)
    if max_sec > 0:
        fids = fids[: int(max_sec * fps)]
    K = len(fids)

    verts_k, soma_jp, soma_jp_60 = _skin_soma_clip(npz_path, fids)

    # Load aligned CMU ASF/AMC if available
    cmu_gp = cmu_gr = cmu_names = cmu_parents = None
    ts = te = 0
    stride_src = 2 if rec.get("source_fps", 120.0) >= 100.0 else 1
    amc_p = _CTX["amc_map"].get(cid)
    asf_p = _CTX["asf_map"].get(rec["subject"]) or _CTX["asf_map"].get(rec["subject"].lstrip("0") or "0")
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

    # Load aligned C3D if available (honors trimmed_leading_frames, IRLS alignment, static pelvis swap fix)
    c3d_pts = c3d_msk = None
    if rec.get("has_c3d") and _CTX["has_c3d"] and cid in _CTX["c3d_map"]:
        c3d_full = load_aligned_c3d_clip(
            _CTX["c3d_map"][cid],
            rec,
            soma_jp_60,
            _CTX["b23_idx"],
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

    cols = []
    if cmu_gp is not None:
        cols.append("CMU Original (+Y green, +Z yellow)")
    if c3d_pts is not None:
        cols.append("C3D Real Optical Markers")
    cols.append(f"SOMA-X ({rec['solver_mode']})")

    pw, ph = 384, 384
    hdr_h, col_h, ftr_h, pad = 68, 26, 26, 6
    W = len(cols) * pw + (len(cols) + 1) * pad
    H = hdr_h + col_h + ph + ftr_h + 2 * pad
    # Ensure even dimensions for libx264 yuv420p
    W += W % 2
    H += H % 2

    # Pre-render static background header
    base_bg = Image.new("RGB", (W, H), (20, 26, 36))
    dr = ImageDraw.Draw(base_bg)
    f16, f12 = _load_font(16), _load_font(12)
    desc = (rec.get("activity_description") or "")[:64]
    dr.text((12, 8), f"CMU {cid}  |  {desc}  |  tier={rec['quality_tier'].upper()}{' [DUP]' if rec.get('is_duplicate') else ''}", fill=(240, 246, 255), font=f16)
    hd_s = f"{rec.get('head_dot_up_raw')}->{rec.get('head_dot_up')}" if rec.get("head_dot_up_raw") is not None else f"{rec.get('head_dot_up')}"
    av_s = f"{rec.get('raw_max_ee_ang_vel_deg_s')}->{rec.get('max_ee_ang_vel_deg_s')}°/s" if rec.get("raw_max_ee_ang_vel_deg_s") is not None else f"{rec.get('max_ee_ang_vel_deg_s')}°/s"
    jk_s = f"{rec.get('raw_max_ee_pos_jerk_m_s3')}->{rec.get('max_ee_pos_jerk_m_s3')}" if rec.get("raw_max_ee_pos_jerk_m_s3") is not None else f"{rec.get('max_ee_pos_jerk_m_s3')}"
    m_s = f"m_rmse={rec.get('marker_rmse_inlier_mm')}mm" if rec.get("marker_rmse_inlier_mm") is not None else f"limb={rec.get('limb_dir_err_deg')}°"
    dr.text((12, 36), f"{m_s}  |  hd={hd_s}  |  ee_av={av_s}  |  jerk={jk_s} m/s³", fill=(162, 224, 198), font=f12)
    for ci, ct in enumerate(cols):
        x0 = pad + ci * (pw + pad)
        dr.rectangle([x0, hdr_h, x0 + pw, hdr_h + col_h - 2], fill=(32, 42, 60))
        dr.text((x0 + 8, hdr_h + 6), ct, fill=(228, 236, 248), font=f12)
    base_np = np.array(base_bg)

    proj = _persp(42.0, pw / ph)
    faces = _CTX["faces"]
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    y0 = hdr_h + col_h + pad
    try:
        for k in range(K):
            frame = base_np.copy()
            hips = soma_jp[k, 0].astype(np.float64)
            tgt = np.array([hips[0], 0.90, hips[2]])
            eye = tgt + np.array([2.25, 0.28, 1.95])
            view = _look_at(eye, tgt)

            panels = []
            if cmu_gp is not None:
                cf = min(int(fids[k]), cmu_gp.shape[0] - 1)
                gp = cmu_gp[cf].copy()
                gp[:, 0] += hips[0] - gp[0, 0]
                gp[:, 2] += hips[2] - gp[0, 2]
                panels.append(_render_cmu_stick(gp, cmu_gr[cf], cmu_names, cmu_parents, view, proj, pw, ph))
            if c3d_pts is not None:
                panels.append(_render_c3d_markers(c3d_pts[k], c3d_msk[k], hips[[0, 2]], view, proj, pw, ph))
            panels.append(_render_soma_mesh(verts_k[k], faces, hips[[0, 2]], view, proj, pw, ph))

            for ci, pan in enumerate(panels):
                x0 = pad + ci * (pw + pad)
                frame[y0 : y0 + ph, x0 : x0 + pw] = pan

            # Footer progress bar & timecode
            fy = y0 + ph + 8
            bar_x0, bar_x1 = 12, W - 180
            frac = (k + 1) / max(K, 1)
            cv2.rectangle(frame, (bar_x0, fy + 2), (bar_x1, fy + 10), (42, 54, 74), -1)
            cv2.rectangle(frame, (bar_x0, fy + 2), (bar_x0 + int((bar_x1 - bar_x0) * frac), fy + 10), (56, 189, 248), -1)
            tc = f"{int(fids[k]):4d}/{T_tot - 1:<4d}  {fids[k] / 60.0:5.2f}s"
            cv2.putText(frame, tc, (W - 168, fy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (205, 220, 238), 1, cv2.LINE_AA)

            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit {rc} on {cid}")
    except BaseException:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        tmp_mp4.unlink(missing_ok=True)
        raise
    os.replace(tmp_mp4, out_mp4)
    return {"clip_id": cid, "mp4": str(out_mp4), "frames": K, "bytes": out_mp4.stat().st_size}


def _build_showcase_reel_and_grid(mp4_paths: list[Path], out_dir: Path, fps: int) -> None:
    # 1. Concatenated showcase highlight reel (each clip normalized to 1280x500, capped at 10s)
    reel_parts = []
    part_dir = out_dir / "_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    for mp in mp4_paths:
        dst = part_dir / mp.name
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(mp), "-t", "10",
            "-vf", "scale=1280:500:force_original_aspect_ratio=decrease,pad=1280:500:(ow-iw)/2:(oh-ih)/2:color=#141a24,setsar=1",
            "-r", str(fps), "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
            str(dst),
        ]
        subprocess.run(cmd, check=True)
        reel_parts.append(dst)

    list_txt = part_dir / "concat.txt"
    list_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in reel_parts) + "\n", encoding="utf-8")
    showcase_mp4 = out_dir / "cmu_soma_showcase.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
        "-i", str(list_txt), "-c", "copy", "-movflags", "+faststart", str(showcase_mp4),
    ], check=True)

    # 2. Synchronized 4x3 mosaic grid (1280x720, 10s)
    if len(reel_parts) >= 12:
        grid_mp4 = out_dir / "cmu_soma_grid.mp4"
        inputs = []
        for p in reel_parts[:12]:
            inputs.extend(["-stream_loop", "-1", "-i", str(p)])
        filt_parts = [f"[{i}:v]scale=320:240:force_original_aspect_ratio=decrease,pad=320:240:(ow-iw)/2:(oh-ih)/2:color=#141a24[v{i}]" for i in range(12)]
        layout = "|".join(f"{(i % 4) * 320}_{(i // 4) * 240}" for i in range(12))
        filt = ";".join(filt_parts) + ";" + "".join(f"[v{i}]" for i in range(12)) + f"xstack=inputs=12:layout={layout}[out]"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", *inputs,
            "-filter_complex", filt, "-map", "[out]", "-t", "10",
            "-r", str(fps), "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(grid_mp4),
        ], check=True)

    for p in reel_parts:
        p.unlink(missing_ok=True)
    list_txt.unlink(missing_ok=True)
    part_dir.rmdir()


def main() -> int:
    ap = argparse.ArgumentParser(description="Render side-by-side MP4 comparison videos for CMU-Mocap-SOMA")
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--cmu-asf-dir", default="")
    ap.add_argument("--cmu-c3d-dir", default="")
    ap.add_argument("--rig", default="", help="Path to viewer rig .npz (default: soma_mid_rig.npz, fallback soma_low_rig.npz)")
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--showcase", action="store_true")
    ap.add_argument("--tier", default="")
    ap.add_argument("--subject", default="")
    ap.add_argument("--top-worst", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-sec", type=float, default=0.0, help="0 = full clip duration")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir) if args.out_dir else (root / "qa_videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.rig:
        rig_path = Path(args.rig).resolve()
    else:
        mid_rig = root / "viewer_assets" / "soma_mid_rig.npz"
        low_rig = root / "viewer_assets" / "soma_low_rig.npz"
        rig_path = mid_rig if mid_rig.exists() else low_rig
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ok_clips = [r for r in manifest["clips"] if r.get("status") == "ok" and r.get("npz_path")]
    clip_map = {r["clip_id"]: r for r in ok_clips}

    # Auto-detect raw ASF/AMC & C3D dirs (search recursively so any extraction layout works)
    asf_p_found = find_asf_root(root, args.cmu_asf_dir)
    asf_root = str(asf_p_found) if asf_p_found is not None else ""
    c3d_p_found = find_c3d_root(root, args.cmu_c3d_dir)
    c3d_root = str(c3d_p_found) if c3d_p_found is not None else ""

    selected: list[dict[str, Any]] = []
    if args.showcase:
        selected = [clip_map[c] for c in SHOWCASE_CLIPS if c in clip_map]
    elif args.clips:
        selected = [clip_map[c] for c in args.clips if c in clip_map]
    elif args.tier:
        selected = [r for r in ok_clips if r.get("quality_tier") == args.tier]
    elif args.subject:
        selected = [r for r in ok_clips if r["subject"] == args.subject]
    elif args.top_worst > 0:
        selected = sorted(
            [r for r in ok_clips if r.get("marker_rmse_inlier_mm") is not None],
            key=lambda x: -x["marker_rmse_inlier_mm"],
        )[: args.top_worst]
    elif args.all:
        selected = ok_clips
    else:
        ap.error("Specify one of --showcase, --clips, --tier, --subject, --top-worst, or --all")

    print(f"Rendering {len(selected)} comparison MP4s @ {args.fps}fps ({args.workers} workers) -> {out_dir}", flush=True)
    print(f"  ASF root: {asf_root or '(none)'} | C3D root: {c3d_root or '(none)'}", flush=True)

    t0 = time.time()
    tasks = [(r, str(out_dir), args.fps, args.max_sec) for r in selected]
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(root), str(rig_path), asf_root, c3d_root),
    ) as pool:
        for i, res in enumerate(pool.map(_render_one, tasks), 1):
            results.append(res)
            print(f"  [{i}/{len(tasks)}] {res['clip_id']}.mp4 ({res['frames']}f, {res['bytes']/1024:.0f} KB)", flush=True)

    if args.showcase and len(results) >= 2:
        print("Building cmu_soma_showcase.mp4 & cmu_soma_grid.mp4...", flush=True)
        _build_showcase_reel_and_grid([Path(r["mp4"]) for r in results], out_dir, args.fps)

    print(f"Video rendering DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
