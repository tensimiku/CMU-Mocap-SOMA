#!/usr/bin/env python3
"""Render side-by-side visual QA sheet: Original MPG (PiP+BBox+KPs) | GEM-X SOMA | CMU-Mocap-SOMA.

Runs inside `~/Documents/2026/cmu_soma/.venv` using official NVlabs/SOMA-X
`SOMALayer(lod='low', apply_correctives=True)` (with CPU matplotlib/Agg rasterization).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from soma import SOMALayer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _yaw_align_verts(v: np.ndarray, pelvis_R: np.ndarray) -> np.ndarray:
    """Place pelvis XZ at origin, floor min-Y at 0, and face pelvis +Z for fair side-by-side view."""
    fwd = pelvis_R[:, 2].astype(np.float64)
    fwd[1] = 0.0
    n = np.linalg.norm(fwd)
    if n > 1e-6:
        fwd /= n
        yaw = -np.arctan2(fwd[0], fwd[2])
        cy, sy = np.cos(yaw), np.sin(yaw)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        v = v @ Ry.T
    v = v.copy()
    v[:, 0] -= v[:, 0].mean()
    v[:, 2] -= v[:, 2].mean()
    v[:, 1] -= v[:, 1].min()
    return v


def _render_mesh_panel(verts: np.ndarray, faces: np.ndarray, color: str, title: str, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    fig = plt.figure(figsize=(size[0] / 100.0, size[1] / 100.0), dpi=100, facecolor="#111620")
    ax = fig.add_subplot(111, projection="3d", facecolor="#111620")
    # Convert Y-up (x, y, z) -> mpl (x, z, y)
    pts = np.stack([verts[:, 0], verts[:, 2], verts[:, 1]], axis=-1)
    tri = pts[faces]
    # Simple Lambert shading from front-top-right light
    v1 = tri[:, 1] - tri[:, 0]
    v2 = tri[:, 2] - tri[:, 0]
    fn = np.cross(v1, v2)
    fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-8)
    light = np.array([0.35, 0.75, 0.55], dtype=np.float32)
    light /= np.linalg.norm(light)
    shade = np.clip(0.32 + 0.68 * np.abs(fn @ light), 0.25, 1.0)
    base = np.array(matplotlib.colors.to_rgb(color), dtype=np.float32)
    fcols = np.clip(shade[:, None] * base[None, :], 0.0, 1.0)
    poly = Poly3DCollection(tri, facecolors=fcols, edgecolors="none", linewidths=0.0)
    ax.add_collection3d(poly)
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.85, 0.85)
    ax.set_zlim(0.0, 1.95)
    ax.view_init(elev=14, azim=65)
    ax.set_box_aspect((1.7, 1.7, 1.95))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=0.90, bottom=0)
    fig.text(0.5, 0.94, title, color="#e6edf7", fontsize=8.5, ha="center", va="center", fontweight="bold")
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    img = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()
    plt.close(fig)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proto-dir", default="outputs/gemx_proto")
    ap.add_argument("--proto-dirs", nargs="*", default=[], help="Optional multiple GEM-X output dirs to search in order")
    ap.add_argument("--soma-root", default="release")
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out-png", default="outputs/gemx_proto/proto_qa_sheet.png")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.device == "auto" or args.device.startswith("cuda"):
        try:
            from gpu_health import pick_best_device
            device = pick_best_device(args.device)
        except Exception as exc:
            print(f"[warn] gpu_health probe failed ({exc}); using default CUDA check", flush=True)
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    search_dirs = [Path(d) for d in args.proto_dirs] if args.proto_dirs else [Path(args.proto_dir)]
    soma_root = Path(args.soma_root)
    layer = SOMALayer(identity_model_type="soma", device=device, lod="low")
    faces = layer.faces.cpu().numpy() if hasattr(layer, "faces") else layer.f.cpu().numpy()

    cell_w, cell_h = 300, 225
    valid_entries: list[tuple[str, Path]] = []
    for cid in args.clips:
        for d in search_dirs:
            if (d / f"{cid}_compare.json").exists() and (d / f"{cid}_gemx.npz").exists() and (d / f"{cid}_dbg_frames.npy").exists():
                valid_entries.append((cid, d))
                break

    if not valid_entries:
        print("No valid clips found in", [str(d) for d in search_dirs])
        return 1

    # 3 timestamps per clip, each timestamp shows [MPG | GEM-X | CMU-SOMA] -> 9 columns wide, 1 row per clip
    canvas = Image.new("RGB", (cell_w * 9, cell_h * len(valid_entries)), (17, 22, 32))
    draw = ImageDraw.Draw(canvas)

    for ri, (cid, proto_dir) in enumerate(valid_entries):
        cmp_p = proto_dir / f"{cid}_compare.json"
        if not cmp_p.exists():
            continue
        rep = json.loads(cmp_p.read_text(encoding="utf-8"))
        if "error" in rep.get("comparison", rep):
            continue
        gd = np.load(str(proto_dir / f"{cid}_gemx.npz"), allow_pickle=True)
        sd = np.load(str(soma_root / "motions" / cid.split("_")[0] / f"{cid}.npz"), allow_pickle=True)
        dbg = np.load(str(proto_dir / f"{cid}_dbg_frames.npy"))
        pairs = rep["comparison"]["aligned_pairs_sample"]

        # Pose GEM-X and CMU-Mocap-SOMA at the 3 aligned frames
        g_ids = [p[0] for p in pairs]
        s_ids = [p[1] for p in pairs]
        with torch.no_grad():
            layer.prepare_identity(
                torch.from_numpy(gd["identity_coeffs"]).to(device),
                torch.from_numpy(gd["scale_params"]).to(device),
            )
            gv = layer.pose(
                poses=torch.from_numpy(np.ascontiguousarray(gd["poses"][g_ids])).to(device),
                transl=torch.from_numpy(np.ascontiguousarray(gd["transl"][g_ids])).to(device),
            )["vertices"].cpu().numpy()
            layer.prepare_identity(
                torch.from_numpy(sd["identity_coeffs"]).to(device),
                torch.from_numpy(sd["scale_params"]).to(device),
            )
            sv = layer.pose(
                poses=torch.from_numpy(np.ascontiguousarray(sd["poses"][s_ids])).to(device),
                transl=torch.from_numpy(np.ascontiguousarray(sd["transl"][s_ids])).to(device),
            )["vertices"].cpu().numpy()

        for ti, (gf, sf) in enumerate(pairs):
            x_base = ti * 3 * cell_w
            y_base = ri * cell_h
            # 1. Raw MPG frame with PiP + BBox + 2D keypoints
            im_mpg = Image.fromarray(dbg[ti]).resize((cell_w, cell_h), Image.BILINEAR)
            canvas.paste(im_mpg, (x_base, y_base))
            draw.rectangle([x_base, y_base, x_base + 230, y_base + 18], fill=(0, 0, 0))
            pip_tag = "PiP" if rep.get("pip_detected") else "noPiP"
            draw.text((x_base + 4, y_base + 3), f"{cid} MPG f={gf} {pip_tag} trk={rep['selected_track_id']}({rep['n_tracks_detected']})", fill=(255, 230, 80))

            # 2. GEM-X mesh
            Rg = Rotation.from_rotvec(gd["poses"][gf, 0].astype(np.float64)).as_matrix()
            v_g = _yaw_align_verts(gv[ti], Rg)
            img_g = _render_mesh_panel(v_g, faces, "#38bdf8", f"{cid} GEM-X f={gf} (a={rep['comparison']['alpha_60_per_30']:.2f})", (cell_w, cell_h))
            canvas.paste(Image.fromarray(img_g), (x_base + cell_w, y_base))

            # 3. CMU-Mocap-SOMA mesh
            Rs = Rotation.from_rotvec(sd["poses"][sf, 0].astype(np.float64)).as_matrix()
            v_s = _yaw_align_verts(sv[ti], Rs)
            img_s = _render_mesh_panel(v_s, faces, "#34d399", f"{cid} SOMA f={sf} (limb={rep['comparison']['mean_limb_err_deg']:.1f}deg)", (cell_w, cell_h))
            canvas.paste(Image.fromarray(img_s), (x_base + 2 * cell_w, y_base))

    out_p = Path(args.out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_p))
    print("Saved QA sheet:", out_p, canvas.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
