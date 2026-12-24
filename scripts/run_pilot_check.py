#!/usr/bin/env python3
"""21-clip Pilot Verification & Visual QA Sheet Renderer for SOMA-DAMO + Hybrid Solver.

Tests:
  - Normal/Calibration: 02_01, 05_02, 108_01, 113_01, 41_02, 126_01, 18_08 (multi-actor)
  - Head-inverted C3D recovery: 24_01, 127_32, 143_21 (60Hz), 31_04
  - C3D-only subject: 144_01, 144_05
  - Teleport + C3D: 104_01 (low-valid C3D -> AMC temporal), 138_54 (high-valid C3D -> pure neural)
  - AMC-only glitches: 60_06 (head flip), 117_05 (hand spin), 75_10 (wrist 180 flip),
                       80_10 (wrist spin), 54_16 (ankle flip), 69_35 (ankle 180 flip)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmu_io import load_cmu_asf_amc, load_cmu_c3d  # noqa: E402
from soma_fk import build_soma_rest_spec, save_soma_clip_npz  # noqa: E402
from soma_hybrid_solver import (  # noqa: E402
    LIMB_BONE_PAIRS_B23,
    load_soma_damo,
    solve_asf_amc_temporal,
    solve_c3d_neural_hybrid,
)

PILOT_CLIPS = [
    "02_01", "05_02", "108_01", "113_01", "41_02", "126_01", "18_08",
    "24_01", "127_32", "143_21", "31_04",
    "144_01", "144_05",
    "104_01", "138_54",
    "60_06", "117_05", "75_10", "80_10", "54_16", "69_35",
]
VISUAL_CLIPS = ["02_01", "24_01", "126_01", "127_32", "143_21", "144_01", "144_05", "117_05", "69_35", "138_54"]

# ---------------------------------------------------------------------------
# Lightweight Camera-Matched Software Renderer (CMU stick | C3D markers | SOMA mesh)
# ---------------------------------------------------------------------------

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
    P[0, 0] = 1.0 / (aspect * t)
    P[1, 1] = 1.0 / t
    P[2, 2] = zf / (zn - zf)
    P[2, 3] = -(zf * zn) / (zf - zn)
    P[3, 2] = -1.0
    return P


def _proj(pts: np.ndarray, view: np.ndarray, proj: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    hom = np.concatenate([pts.astype(np.float64), np.ones((pts.shape[0], 1))], axis=1)
    clip = (hom @ view.T) @ proj.T
    denom = np.where(np.abs(clip[:, 3:4]) > 1e-6, clip[:, 3:4], 1e-6)
    ndc = clip[:, :3] / denom
    px = (ndc[:, 0] * 0.5 + 0.5) * w
    py = (0.5 - ndc[:, 1] * 0.5) * h
    return np.stack([px, py], axis=1), ndc[:, 2]


def _draw_floor(img: np.ndarray, view: np.ndarray, proj: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    p0 = np.array([[tgt[0], 0.0, tgt[2] - 1.0], [tgt[0], 0.0, tgt[2] + 1.0]])
    uv, _ = _proj(p0, view, proj, w, h)
    row = int(round(0.5 * (uv[0, 1] + uv[1, 1])))
    if 0 <= row < h:
        cv2.line(img, (0, row), (w - 1, row), (80, 105, 130), 1, cv2.LINE_AA)
    return img


def _render_cmu_stick(gp: np.ndarray, gr: np.ndarray, names: list[str], parents: list[int], view: np.ndarray, proj: np.ndarray, w: int, h: int) -> np.ndarray:
    img = np.broadcast_to(BG_COLOR, (h, w, 3)).copy()
    uv, z = _proj(gp, view, proj, w, h)
    idx = {n: i for i, n in enumerate(names)}
    prims = []
    for i, nm in enumerate(names):
        p = parents[i]
        if p < 0 or np.linalg.norm(gp[i] - gp[p]) < 1e-4:
            continue
        col = (70, 220, 255) if nm in CMU_LEFT else ((255, 130, 75) if nm in CMU_RIGHT else (220, 240, 232))
        prims.append((0.5 * (float(z[i]) + float(z[p])), "b", (p, i, col)))
    # Head forward nose arrow from global rot
    hi = idx["head"]
    nose = gp[hi] + gr[hi] @ np.array([0.0, 0.0, 0.16])
    up_tip = gp[hi] + gr[hi] @ np.array([0.0, 0.16, 0.0])
    uv_n, z_n = _proj(np.stack([nose, up_tip]), view, proj, w, h)
    prims.append((float(z_n[0]), "n", (hi, uv_n[0], (255, 235, 90))))
    prims.append((float(z_n[1]), "n", (hi, uv_n[1], (95, 255, 130))))
    prims.sort(key=lambda x: x[0], reverse=True)
    for _, kind, pl in prims:
        if kind == "b":
            p, i, col = pl
            p0, p1 = (int(round(uv[p, 0])), int(round(uv[p, 1]))), (int(round(uv[i, 0])), int(round(uv[i, 1])))
            cv2.line(img, p0, p1, col, 4, cv2.LINE_AA)
            cv2.circle(img, p1, 3, (240, 248, 255), -1, cv2.LINE_AA)
        else:
            hi, uvn, col = pl
            cv2.line(img, (int(round(uv[hi, 0])), int(round(uv[hi, 1]))), (int(round(uvn[0])), int(round(uvn[1]))), col, 3, cv2.LINE_AA)
    return img


def _render_c3d_markers(pts: np.ndarray, msk: np.ndarray, out_p: np.ndarray, view: np.ndarray, proj: np.ndarray, w: int, h: int) -> np.ndarray:
    img = np.broadcast_to(BG_COLOR, (h, w, 3)).copy()
    if msk.any():
        uv, z = _proj(pts[msk], view, proj, w, h)
        op = out_p[msk]
        order = np.argsort(-z)
        for oi in order:
            x, y = int(round(uv[oi, 0])), int(round(uv[oi, 1]))
            if 0 <= x < w and 0 <= y < h:
                col = (255, 70, 70) if op[oi] > 0.5 else (80, 245, 180)
                cv2.circle(img, (x, y), 4, (15, 20, 29), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 3, col, -1, cv2.LINE_AA)
    return img


def _render_soma_mesh(verts: np.ndarray, faces: np.ndarray, view: np.ndarray, proj: np.ndarray, w: int, h: int) -> np.ndarray:
    img = np.broadcast_to(BG_COLOR, (h, w, 3)).astype(np.float32).copy()
    zbuf = np.full((h, w), 1e9, dtype=np.float32)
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
        np.array([0.74, 0.80, 0.86])[None, :] * (0.22 + 0.72 * nk[:, None])
        + np.array([0.28, 0.36, 0.50])[None, :] * (0.35 * nf[:, None])
        + np.array([0.38, 0.65, 0.88])[None, :] * (0.20 * rim[:, None])
    ) * 255.0, 0.0, 255.0).astype(np.float32)

    p0, p1, p2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    z0, z1, z2 = z_ndc[faces[:, 0]].astype(np.float32), z_ndc[faces[:, 1]].astype(np.float32), z_ndc[faces[:, 2]].astype(np.float32)
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    valid = (area < -1e-3) & (z0 > 0) & (z1 > 0) & (z2 > 0) & (z0 < 1) & (z1 < 1) & (z2 < 1)
    fv = faces[valid]
    if fv.shape[0] == 0:
        return img.astype(np.uint8)
    p0, p1, p2 = p0[valid].astype(np.float32), p1[valid].astype(np.float32), p2[valid].astype(np.float32)
    z0, z1, z2 = z0[valid], z1[valid], z2[valid]
    ia = (1.0 / area[valid]).astype(np.float32)
    c0, c1, c2 = vcol[fv[:, 0]], vcol[fv[:, 1]], vcol[fv[:, 2]]
    xmin = np.clip(np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
    xmax = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])).astype(np.int32), 0, w - 1)
    ymin = np.clip(np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
    ymax = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])).astype(np.int32), 0, h - 1)
    for i in range(fv.shape[0]):
        x0, x1, y0, y1 = int(xmin[i]), int(xmax[i]), int(ymin[i]), int(ymax[i])
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32) + 0.5, np.arange(y0, y1 + 1, dtype=np.float32) + 0.5)
        w0 = ((p1[i, 0] - gx) * (p2[i, 1] - gy) - (p2[i, 0] - gx) * (p1[i, 1] - gy)) * ia[i]
        w1 = ((p2[i, 0] - gx) * (p0[i, 1] - gy) - (p0[i, 0] - gx) * (p2[i, 1] - gy)) * ia[i]
        w2 = 1.0 - w0 - w1
        ins = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(ins):
            continue
        zp = w0 * z0[i] + w1 * z1[i] + w2 * z2[i]
        zs = zbuf[y0 : y1 + 1, x0 : x1 + 1]
        upd = ins & (zp < zs)
        if np.any(upd):
            zs[upd] = zp[upd]
            img[y0 : y1 + 1, x0 : x1 + 1][upd] = w0[upd, None] * c0[i] + w1[upd, None] * c1[i] + w2[upd, None] * c2[i]
    return img.astype(np.uint8)


def _load_font(sz: int):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def render_qa_sheet(
    cid: str,
    sol: dict[str, Any],
    soma_layer,
    out_png: Path,
    cmu_raw: dict[str, Any] | None = None,
    yaw_rad: float = 0.0,
    hip0_xz: np.ndarray | None = None,
    min_y_shift: float = 0.0,
    trim_s: int = 0,
    stride: int = 2,
    device: str = "cuda:0",
) -> None:
    T = sol["poses_77_aa"].shape[0]
    fids = np.linspace(0, max(T - 1, 0), min(5, T), dtype=int).tolist()
    pw, ph = 320, 320
    proj = _persp(42.0, 1.0)

    # Evaluate real SOMA mesh vertices
    with torch.no_grad():
        soma_layer.prepare_identity(
            torch.zeros(1, 128, device=device),
            torch.from_numpy(sol["scale_params"]).to(device).unsqueeze(0),
        )
        out_m = soma_layer.pose(
            poses=torch.from_numpy(sol["poses_77_aa"][fids]).to(device),
            transl=torch.from_numpy(sol["transl"][fids]).to(device),
            apply_correctives=False,
        )
        verts_k = out_m["vertices"].cpu().numpy()
        faces = soma_layer.faces.cpu().numpy().astype(np.int32)

    has_c3d = "pts_aligned_grounded" in sol
    has_cmu = cmu_raw is not None
    cols = []
    if has_cmu:
        cols.append("CMU Orig (green=+Y, yellow=+Z)")
    if has_c3d:
        cols.append("C3D Real Markers (red=outlier)")
    cols.append(f"SOMA-X ({sol['solver_mode']})")

    n_cols = len(cols)
    hdr_h = 84
    col_h = 28
    pad = 6
    canvas = Image.new("RGB", (n_cols * pw + (n_cols + 1) * pad, hdr_h + col_h + len(fids) * ph + (len(fids) + 1) * pad), (22, 28, 38))
    dr = ImageDraw.Draw(canvas)
    m = sol["metrics"]
    dr.text((12, 10), f"CMU {cid}  |  mode={sol['solver_mode']}  |  T60={T}  |  hd_dot_up={m.get('head_dot_up')}", fill=(240, 246, 255), font=_load_font(18))
    dr.text((12, 38), f"m_rmse={m.get('marker_rmse_inlier_mm', 'N/A')}mm  limb_err={m.get('limb_dir_err_deg', 'N/A')}°  max_ee_av={m.get('max_ee_ang_vel_deg_s')}°/s  max_jerk={m.get('max_ee_pos_jerk_m_s3')}m/s³", fill=(175, 220, 200), font=_load_font(14))
    dr.text((12, 60), f"frames(60fps): {fids}", fill=(160, 185, 215), font=_load_font(13))
    for ci, ct in enumerate(cols):
        x0 = pad + ci * (pw + pad)
        dr.rectangle([x0, hdr_h, x0 + pw, hdr_h + col_h - 2], fill=(34, 44, 62))
        dr.text((x0 + 8, hdr_h + 6), ct, fill=(230, 238, 250), font=_load_font(13))

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    for ri, fid in enumerate(fids):
        y0 = hdr_h + col_h + pad + ri * (ph + pad)
        hips = sol["joints_b23"][fid, 0].astype(np.float64)
        tgt = np.array([hips[0], 0.90, hips[2]])
        # Slight 3/4 side-front view so head/wrists/feet orientation are unmistakable!
        eye = tgt + np.array([2.25, 0.25, 1.95])
        view = _look_at(eye, tgt)

        panels = []
        if has_cmu:
            sf = min(trim_s + fid * stride, cmu_raw["global_positions"].shape[0] - 1)
            gp = np.einsum("ij,nj->ni", Ry, cmu_raw["global_positions"][sf])
            gr = np.einsum("ij,njk->nik", Ry, cmu_raw["global_rotations"][sf])
            if hip0_xz is not None:
                gp[:, 0] -= hip0_xz[0]
                gp[:, 2] -= hip0_xz[1]
            gp[:, 1] -= min_y_shift
            # Align CMU frame root XZ with SOMA frame root XZ for clean centered framing
            gp[:, 0] += hips[0] - gp[0, 0]
            gp[:, 2] += hips[2] - gp[0, 2]
            im_c = _render_cmu_stick(gp, gr, cmu_raw["names"], cmu_raw["parents"], view, proj, pw, ph)
            panels.append(_draw_floor(im_c, view, proj, tgt))
        if has_c3d:
            im_m = _render_c3d_markers(sol["pts_aligned_grounded"][fid], sol["mask"][fid], sol["outlier_prob"][fid], view, proj, pw, ph)
            panels.append(_draw_floor(im_m, view, proj, tgt))
        im_s = _render_soma_mesh(verts_k[ri], faces, view, proj, pw, ph)
        panels.append(_draw_floor(im_s, view, proj, tgt))

        for ci, pan in enumerate(panels):
            x0 = pad + ci * (pw + pad)
            canvas.paste(Image.fromarray(pan), (x0, y0))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> int:
    import argparse
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(repo_root / "checkpoints/soma_damo_v4_best.pt"))
    ap.add_argument("--out-root", default=str(repo_root / "outputs/pilot_qa"))
    ap.add_argument("--index-json", default=str(repo_root / "outputs/dataset_index.json"))
    ap.add_argument("--boot-audit", default=str(repo_root / "outputs/bootstrap_audit.json"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    from soma import SOMALayer
    from soma.io import load_soma_npz

    device = args.device
    ckpt = Path(args.ckpt)
    out_root = Path(args.out_root)
    out_npz_dir = out_root / "npz"
    out_npz_dir.mkdir(parents=True, exist_ok=True)

    idx_data = json.loads(Path(args.index_json).read_text(encoding="utf-8"))
    boot_data = json.loads(Path(args.boot_audit).read_text(encoding="utf-8"))
    idx_map = {r["clip_id"]: r for r in idx_data["clips"]}
    boot_map = {r["clip_id"]: r for r in boot_data["clips"]}

    spec = build_soma_rest_spec(device)
    damo_model, damo_cfg = load_soma_damo(ckpt, device=device)
    soma_layer = SOMALayer(identity_model_type="soma", device=device, lod="xlo", correctives_model_path=None)
    render_layer = SOMALayer(identity_model_type="soma", device=device, lod="low", correctives_model_path=None)

    results = []
    t_all = time.time()
    print(f"=== Running 21-Clip Pilot Verification ({device}) ===")
    for cid in PILOT_CLIPS:
        rec = idx_map[cid]
        br = boot_map.get(cid, {})
        has_boot = br.get("status") == "ok"
        bd = np.load(br["bootstrap_npz"], allow_pickle=False) if has_boot else None
        qa_b = br.get("qa", {})

        c3d_valid = rec.get("c3d_valid_frac") or 0.0
        use_c3d_paired = bool(rec["has_c3d"] and has_boot and rec["frame_match"] and c3d_valid >= 0.50)
        use_c3d_pure = bool(rec["has_c3d"] and (not has_boot or (not rec["frame_match"] and c3d_valid >= 0.70)))

        cmu_raw = None
        yaw_rad = 0.0
        hip0_xz = None
        min_y_shift = 0.0
        trim_s = 0
        stride = 2 if rec["source_fps"] >= 100.0 else 1

        if use_c3d_paired:
            poses_b = bd["poses_b23_aa"]
            transl_b = bd["transl_init"]
            sp_b = bd["scale_params"]
            hm_b = bd["hand_glitch_mask"]
            lm_b = bd["limb_glitch_mask"] if "limb_glitch_mask" in bd.files else None
            pm_b = bd["pelvis_glitch_mask"] if "pelvis_glitch_mask" in bd.files else None
            trim_s, trim_e = int(bd["trim_start"]), int(bd["trim_end"])
            stride = int(bd["stride"])
            yaw_rad = float(bd["yaw_align_rad"])
            hip0_xz = bd["hip0_xz"]
            min_y_shift = float(bd["min_foot_y_shifted"])
            c3d_d = load_cmu_c3d(
                rec["c3d_path"],
                amc_root_pos_yup=bd["cmu_target_pos"][:, 0] if (rec.get("c3d_raw_n_markers") or 41) > 45 else None,
                trim_start=trim_s,
                trim_end=trim_e,
                stride=stride,
            )
            pts60 = c3d_d["points"][trim_s:trim_e][::stride]
            msk60 = c3d_d["mask"][trim_s:trim_e][::stride]
            # Handle rare edge length mismatch after trim
            L = min(len(pts60), len(poses_b))
            sol = solve_c3d_neural_hybrid(
                pts60[:L], msk60[:L], damo_model, damo_cfg, spec, soma_layer,
                init_poses_b23_aa=poses_b[:L], init_transl=transl_b[:L],
                init_scale_params=sp_b, hand_glitch_mask=hm_b[:L],
                limb_glitch_mask=(lm_b[:L] if lm_b is not None else None),
                pelvis_glitch_mask=(pm_b[:L] if pm_b is not None else None),
                head_inverted=bool(qa_b.get("head_inverted", False)),
                optimize_scales=False, align_marker_names=c3d_d["marker_names"],
                n_steps=180, device=device,
            )
            # Compute limb direction error against CMU target positions on paired clips too
            cmu_t = bd["cmu_target_pos"][:L]
            lp_ids = [p for p, _ in LIMB_BONE_PAIRS_B23]
            lc_ids = [c for _, c in LIMB_BONE_PAIRS_B23]
            vp = sol["joints_b23"][:, lc_ids] - sol["joints_b23"][:, lp_ids]
            vt = cmu_t[:, lc_ids] - cmu_t[:, lp_ids]
            dp = vp / np.maximum(np.linalg.norm(vp, axis=-1, keepdims=True), 1e-8)
            dt_v = vt / np.maximum(np.linalg.norm(vt, axis=-1, keepdims=True), 1e-8)
            sol["metrics"]["limb_dir_err_deg"] = round(float(np.degrees(np.arccos(np.clip((dp * dt_v).sum(axis=-1), -1.0, 1.0))).mean()), 2)
            if cid in VISUAL_CLIPS:
                cmu_raw = load_cmu_asf_amc(rec["asf_path"], rec["amc_path"])
        elif use_c3d_pure:
            c3d_d = load_cmu_c3d(rec["c3d_path"], amc_root_pos_yup=None)
            pts60 = c3d_d["points"][::stride]
            msk60 = c3d_d["mask"][::stride]
            sp_init = bd["scale_params"] if has_boot else None
            sol = solve_c3d_neural_hybrid(
                pts60, msk60, damo_model, damo_cfg, spec, soma_layer,
                init_poses_b23_aa=None, init_transl=None, init_scale_params=sp_init,
                head_inverted=False, optimize_scales=(not has_boot),
                align_marker_names=c3d_d["marker_names"],
                n_steps=240, device=device,
            )
        else:
            yaw_rad = float(bd["yaw_align_rad"])
            hip0_xz = bd["hip0_xz"]
            min_y_shift = float(bd["min_foot_y_shifted"])
            trim_s = int(bd["trim_start"])
            stride = int(bd["stride"])
            lm_b = bd["limb_glitch_mask"] if "limb_glitch_mask" in bd.files else None
            pm_b = bd["pelvis_glitch_mask"] if "pelvis_glitch_mask" in bd.files else None
            sol = solve_asf_amc_temporal(
                bd["poses_b23_aa"], bd["transl_init"], bd["target_rg_b23"],
                bd["cmu_target_pos"], bd["scale_params"], spec, soma_layer,
                hand_glitch_mask=bd["hand_glitch_mask"], limb_glitch_mask=lm_b,
                pelvis_glitch_mask=pm_b, n_steps=120, device=device,
            )
            if cid in VISUAL_CLIPS:
                cmu_raw = load_cmu_asf_amc(rec["asf_path"], rec["amc_path"])

        # Save official SOMA NPZ & verify round-trip load + replay!
        out_p = out_npz_dir / f"{cid}.npz"
        save_soma_clip_npz(
            out_p, sol["poses_77_aa"], sol["transl"], sol["scale_params"], spec,
            extra_arrays={
                "fps": np.float32(60.0),
                "source_fps": np.float32(rec["source_fps"]),
                "clip_id": np.array(cid),
                "subject_id": np.array(rec["subject"]),
                "solver_mode": np.array(sol["solver_mode"]),
            },
        )
        # Round-trip replay check
        ld = load_soma_npz(out_p)
        assert np.isfinite(ld.poses).all() and np.isfinite(ld.transl).all()
        with torch.no_grad():
            soma_layer.prepare_identity(
                torch.from_numpy(ld.identity_coeffs).to(device),
                torch.from_numpy(ld.scale_params).to(device),
            )
            rep = soma_layer.pose(
                poses=torch.from_numpy(ld.poses[:5]).to(device),
                transl=torch.from_numpy(ld.transl[:5]).to(device),
                apply_correctives=False,
            )
            assert torch.isfinite(rep["vertices"]).all()

        if cid in VISUAL_CLIPS:
            render_qa_sheet(
                cid, sol, render_layer, out_root / f"qa_{cid}.png",
                cmu_raw=cmu_raw, yaw_rad=yaw_rad, hip0_xz=hip0_xz,
                min_y_shift=min_y_shift, trim_s=trim_s, stride=stride, device=device,
            )

        m = sol["metrics"]
        row = {
            "clip_id": cid,
            "mode": sol["solver_mode"],
            "T60": int(sol["poses_77_aa"].shape[0]),
            "raw_hd_dot": qa_b.get("head_dot_up_raw"),
            "fin_hd_dot": m["head_dot_up"],
            "raw_ee_av": qa_b.get("raw_max_ee_ang_vel_deg_s"),
            "fin_ee_av": m["max_ee_ang_vel_deg_s"],
            "raw_jerk": qa_b.get("raw_max_ee_pos_jerk_m_s3"),
            "fin_jerk": m["max_ee_pos_jerk_m_s3"],
            "fin_p995_jerk": m["p995_ee_pos_jerk_m_s3"],
            "m_rmse_mm": m.get("marker_rmse_inlier_mm"),
            "limb_deg": m.get("limb_dir_err_deg"),
            "out_frac": m.get("outlier_frac"),
            "geom_fb": m.get("geom_lbs_fallback", False),
            "rts2": m.get("rts_pass2_guard", False),
            "trim_l": m.get("trimmed_leading_frames", 0),
            "trim_t": m.get("trimmed_trailing_frames", 0),
            "sec": m["solve_time_sec"],
            "npz_kb": round(out_p.stat().st_size / 1024.0, 1),
        }
        results.append(row)
        print(
            f"  {cid:>7s} | {row['mode']:19s} | T={row['T60']:4d} | "
            f"hd={str(row['raw_hd_dot']):>6s}->{row['fin_hd_dot']:>6.3f} | "
            f"av={str(row['raw_ee_av']):>7s}->{row['fin_ee_av']:>6.1f}°/s | "
            f"jerk={str(row['raw_jerk']):>9s}->{row['fin_jerk']:>7.1f} | "
            f"m_rmse={str(row['m_rmse_mm']):>5s}mm | limb={str(row['limb_deg']):>4s}° | "
            f"{row['sec']:4.2f}s | {row['npz_kb']:5.1f}KB",
            flush=True,
        )

    out_sum = out_root / "pilot_summary.json"
    out_sum.write_text(json.dumps({"elapsed_sec": round(time.time() - t_all, 2), "clips": results}, indent=2), encoding="utf-8")
    print(f"\nPilot verification DONE in {time.time()-t_all:.1f}s -> {out_sum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
