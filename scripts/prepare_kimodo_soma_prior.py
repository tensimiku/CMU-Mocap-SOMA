#!/usr/bin/env python3
"""Download a clean subset of SegerEnd/SprongMotion-100K (CC BY 4.0, NVIDIA Kimodo-SOMA-RP-v1.1)
and fit an L/R mirror-symmetric scapulohumeral rhythm & upper-body joint statistics prior.

Attribution: SprongMotion-100K by Seger Endendijk (segerend.nl), licensed under CC BY 4.0.
Used solely to train the SomaDamo v3/v4 neural marker prior and fit shoulder/clavicle prior stats.
No SprongMotion clips are redistributed inside CMU-Mocap-SOMA `motions/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SHARDS = [
    "data/train-00000-of-00061.parquet",
    "data/train-00001-of-00061.parquet",
    "data/train-00002-of-00061.parquet",
]
HF_BASE_URL = "https://huggingface.co/datasets/SegerEnd/SprongMotion-100K/resolve/main"


def download_shard(shard_rel: str, dst_dir: Path) -> Path:
    dst = dst_dir / Path(shard_rel).name
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"  [skip] {dst.name} already exists ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
    url = f"{HF_BASE_URL}/{shard_rel}"
    tmp = dst.with_suffix(".parquet.tmp")
    print(f"  [download] {url} -> {dst.name} ...", flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "python-cmu-soma/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dst)
    print(f"  [done] {dst.name} ({dst.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s)", flush=True)
    return dst


def upsample_clip_30_to_60(q_wxyz: np.ndarray, root_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upsample (T30, 23, 4) wxyz quats and (T30, 3) root_pos to 60 fps via exact SLERP / linear interp."""
    T = q_wxyz.shape[0]
    q_xyzw = np.concatenate([q_wxyz[..., 1:], q_wxyz[..., :1]], axis=-1).astype(np.float64)
    # Normalize quaternions safely
    nrm = np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
    q_xyzw = np.where(nrm > 1e-8, q_xyzw / np.maximum(nrm, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    # Enforce temporal sign continuity per joint for clean SLERP & midpoints
    for j in range(q_xyzw.shape[1]):
        dots = np.sum(q_xyzw[1:, j] * q_xyzw[:-1, j], axis=-1)
        flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
        q_xyzw[1:, j] *= flips[:, None]

    # Exact midpoint nlerp/slerp for 2x upsampling: output length = 2*T - 1
    # Vectorized exact SLERP at t=0.5 between consecutive unit quaternions q0, q1:
    q0 = q_xyzw[:-1]
    q1 = q_xyzw[1:]
    dot = np.clip(np.sum(q0 * q1, axis=-1, keepdims=True), -1.0, 1.0)
    # For t=0.5, slerp(q0, q1, 0.5) = normalize(q0 + q1) is mathematically EXACT for unit quats with dot >= 0!
    q_mid = q0 + q1
    q_mid_n = np.linalg.norm(q_mid, axis=-1, keepdims=True)
    q_mid = np.where(q_mid_n > 1e-8, q_mid / np.maximum(q_mid_n, 1e-8), q0)

    T60 = 2 * T - 1
    q60 = np.empty((T60, q_xyzw.shape[1], 4), dtype=np.float64)
    q60[0::2] = q_xyzw
    q60[1::2] = q_mid

    rp60 = np.empty((T60, 3), dtype=np.float32)
    rp60[0::2] = root_pos.astype(np.float32)
    rp60[1::2] = 0.5 * (root_pos[:-1] + root_pos[1:]).astype(np.float32)

    aa60 = Rotation.from_quat(q60.reshape(-1, 4)).as_rotvec().reshape(T60, q_xyzw.shape[1], 3).astype(np.float32)
    return aa60, rp60


def decompose_twist_swing_np(R_mats: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose R = R_swing @ R_twist around unit axis; returns (twist_deg, swing_deg)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    Ra = R_mats @ a
    sw_rad = np.arccos(np.clip((Ra * a).sum(-1), -1.0, 1.0))
    cr = np.cross(np.broadcast_to(a, Ra.shape), Ra)
    cn = np.linalg.norm(cr, axis=-1, keepdims=True)
    rv_sw = np.where(cn > 1e-8, cr / np.maximum(cn, 1e-8) * sw_rad[:, None], 0.0)
    R_sw = Rotation.from_rotvec(rv_sw).as_matrix()
    R_tw = np.einsum("nij,njk->nik", np.swapaxes(R_sw, -1, -2), R_mats)
    tw_rad = (Rotation.from_matrix(R_tw).as_rotvec() * a).sum(-1)
    return np.degrees(tw_rad), np.degrees(sw_rad)


def _qstats(arr: np.ndarray) -> dict[str, float]:
    qs = [1, 5, 25, 50, 75, 95, 99]
    vals = np.percentile(arr, qs)
    out = {f"p{q:02d}": round(float(v), 3) for q, v in zip(qs, vals)}
    out["min"] = round(float(arr.min()), 3)
    out["max"] = round(float(arr.max()), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="*", default=DEFAULT_SHARDS)
    ap.add_argument("--data-dir", default="data/kimodo_soma")
    ap.add_argument("--rig-npz", default=str(REPO_ROOT / "viewer_assets/soma_low_rig.npz"))
    ap.add_argument("--out-cache", default="data/kimodo_soma/kimodo_b23_60fps.npz")
    ap.add_argument("--out-prior", default="configs/kimodo_soma_prior.json")
    ap.add_argument("--max-clips", type=int, default=6000)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_cache = Path(args.out_cache)
    out_prior = Path(args.out_prior)
    out_prior.parent.mkdir(parents=True, exist_ok=True)

    with np.load(args.rig_npz, allow_pickle=False) as rig:
        b23_to_77 = rig["body23_to_poses77"].astype(np.int64)
    print(f"Loaded body23_to_poses77 ({len(b23_to_77)} joints) from {args.rig_npz}", flush=True)

    shard_paths = [download_shard(s, data_dir) for s in args.shards]

    t0 = time.time()
    aa_chunks: list[np.ndarray] = []
    tr_chunks: list[np.ndarray] = []
    offsets = [0]
    n_skipped = 0
    n_clips = 0

    for sp in shard_paths:
        print(f"Reading {sp.name} ...", flush=True)
        table = pq.read_table(sp, columns=["local_quats", "root_pos", "fps"])
        lqs = table["local_quats"]
        rps = table["root_pos"]
        fps_col = table["fps"]
        n_rows = table.num_rows
        for i in range(n_rows):
            if n_clips >= args.max_clips:
                break
            q_raw = np.asarray(lqs[i].as_py(), dtype=np.float32)
            rp_raw = np.asarray(rps[i].as_py(), dtype=np.float32)
            fps_val = float(fps_col[i].as_py())
            if q_raw.ndim != 3 or q_raw.shape[1] != 77 or q_raw.shape[2] != 4:
                n_skipped += 1
                continue
            if rp_raw.ndim != 2 or rp_raw.shape[0] != q_raw.shape[0] or rp_raw.shape[1] != 3:
                n_skipped += 1
                continue
            if q_raw.shape[0] < 16 or not (np.isfinite(q_raw).all() and np.isfinite(rp_raw).all()):
                n_skipped += 1
                continue
            q_b23 = q_raw[:, b23_to_77, :]
            if abs(fps_val - 30.0) < 2.0:
                aa60, rp60 = upsample_clip_30_to_60(q_b23, rp_raw)
            else:
                q_xyzw = np.concatenate([q_b23[..., 1:], q_b23[..., :1]], axis=-1).astype(np.float64)
                nrm = np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
                q_xyzw = np.where(nrm > 1e-8, q_xyzw / np.maximum(nrm, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
                aa60 = Rotation.from_quat(q_xyzw.reshape(-1, 4)).as_rotvec().reshape(q_raw.shape[0], 23, 3).astype(np.float32)
                rp60 = rp_raw.astype(np.float32)
            if not (np.isfinite(aa60).all() and np.isfinite(rp60).all()):
                n_skipped += 1
                continue
            aa_chunks.append(aa60)
            tr_chunks.append(rp60)
            offsets.append(offsets[-1] + aa60.shape[0])
            n_clips += 1
        print(f"  Accumulated {n_clips} clips ({offsets[-1]:,} 60fps frames, skipped={n_skipped})", flush=True)
        if n_clips >= args.max_clips:
            break

    if not aa_chunks:
        raise RuntimeError(f"No valid Kimodo-SOMA clips loaded from {args.shards}")
    poses_all = np.concatenate(aa_chunks, axis=0).astype(np.float32)
    transl_all = np.concatenate(tr_chunks, axis=0).astype(np.float32)
    offsets_arr = np.asarray(offsets, dtype=np.int64)
    print(f"Saving cache {out_cache}: poses={poses_all.shape}, transl={transl_all.shape} ...", flush=True)
    np.savez(
        out_cache,
        poses_b23_aa=poses_all.astype(np.float16),
        transl=transl_all.astype(np.float32),
        clip_offsets=offsets_arr,
    )
    print(f"Saved {out_cache} ({out_cache.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)

    # Subsample uniformly for fitting the exact L/R mirror-symmetric scapulohumeral rhythm
    n_fit = min(poses_all.shape[0], 120000)
    fit_ids = np.linspace(0, poses_all.shape[0] - 1, n_fit, dtype=np.int64)
    P = poses_all[fit_ids].astype(np.float64)

    # Pool Left and mirrored Right: RightShoulder rotvec (rx, ry, rz) -> (rx, -ry, -rz)
    # Wait: check exact mirror sign in SOMA rest frame!
    # LeftShoulder=+X axis, RightShoulder=-X axis -> mirroring X->-X in SO(3) conjugates by diag(-1,1,1):
    # diag(-1,1,1) @ R(rx, ry, rz) @ diag(-1,1,1) = R(rx, -ry, -rz)!
    R_lsh = Rotation.from_rotvec(P[:, 7]).as_matrix()
    R_larm = Rotation.from_rotvec(P[:, 8]).as_matrix()
    R_larm_chest = np.einsum("nij,njk->nik", R_lsh, R_larm)
    arm_dir_L = R_larm_chest @ np.array([1.0, 0.0, 0.0])  # (+X=out, +Y=up, +Z=fwd)
    lsh_rv = Rotation.from_matrix(R_lsh).as_rotvec()      # radians

    R_rsh = Rotation.from_rotvec(P[:, 11]).as_matrix()
    R_rarm = Rotation.from_rotvec(P[:, 12]).as_matrix()
    R_rarm_chest = np.einsum("nij,njk->nik", R_rsh, R_rarm)
    arm_dir_R = R_rarm_chest @ np.array([-1.0, 0.0, 0.0])  # (-X=out, +Y=up, +Z=fwd)
    rsh_rv = Rotation.from_matrix(R_rsh).as_rotvec()
    # Mirror RightShoulder to LeftShoulder convention: (rx, -ry, -rz)
    rsh_rv_m = rsh_rv * np.array([1.0, -1.0, -1.0])[None, :]

    # Diagnostic check: verify L and R medians match after mirroring!
    print("L median (deg):", np.degrees(np.median(lsh_rv, axis=0)).round(2))
    print("R mirrored median (deg):", np.degrees(np.median(rsh_rv_m, axis=0)).round(2))

    # Pool features X = [1, arm_y, arm_z, relu(arm_y)]
    arm_dir_pool = np.concatenate([arm_dir_L, arm_dir_R], axis=0)
    sh_rv_pool = np.concatenate([lsh_rv, rsh_rv_m], axis=0)
    X = np.stack([
        np.ones(len(arm_dir_pool)),
        arm_dir_pool[:, 1],
        arm_dir_pool[:, 2],
        np.maximum(0.0, arm_dir_pool[:, 1]),
    ], axis=-1)
    W_L_rad, _, _, _ = np.linalg.lstsq(X, sh_rv_pool, rcond=None)
    pred_L = X @ W_L_rad
    res_L_deg = np.degrees(sh_rv_pool - pred_L)
    raw_L_deg = np.degrees(sh_rv_pool)
    W_R_rad = W_L_rad * np.array([1.0, -1.0, -1.0])[None, :]

    # Compute exact joint twist/swing stats on Left & Right pooled (using Left sign)
    axes_spec = [
        ("Shoulder", 7, 11, [1, 0, 0], [-1, 0, 0]),
        ("Arm", 8, 12, [1, 0, 0], [-1, 0, 0]),
        ("ForeArm", 9, 13, [1, 0, 0], [-1, 0, 0]),
        ("Hand", 10, 14, [1, 0, 0], [-1, 0, 0]),
        ("Leg", 15, 19, [0, -1, 0], [0, -1, 0]),
        ("Shin", 16, 20, [0, -1, 0], [0, -1, 0]),
    ]
    joint_stats: dict[str, Any] = {}
    for nm, li, ri, axl, axr in axes_spec:
        Rl = Rotation.from_rotvec(P[:, li]).as_matrix()
        Rr = Rotation.from_rotvec(P[:, ri]).as_matrix()
        twl, swl = decompose_twist_swing_np(Rl, axl)
        twr, swr = decompose_twist_swing_np(Rr, axr)
        # Mirror Right twist sign (-twr) for Left-equivalent pooling on arms/shoulders
        tw_pool = np.concatenate([twl, -twr])
        sw_pool = np.concatenate([swl, swr])
        joint_stats[nm] = {
            "twist_deg": _qstats(tw_pool),
            "abs_twist_deg": _qstats(np.abs(tw_pool)),
            "swing_deg": _qstats(sw_pool),
        }
        print(
            f"  {nm:10s}: tw[p01,p50,p99]=[{joint_stats[nm]['twist_deg']['p01']:6.1f}, "
            f"{joint_stats[nm]['twist_deg']['p50']:5.1f}, {joint_stats[nm]['twist_deg']['p99']:6.1f}] | "
            f"|tw|p99={joint_stats[nm]['abs_twist_deg']['p99']:5.1f} | "
            f"sw[p50,p95,p99]=[{joint_stats[nm]['swing_deg']['p50']:4.1f}, {joint_stats[nm]['swing_deg']['p95']:5.1f}, {joint_stats[nm]['swing_deg']['p99']:5.1f}]",
            flush=True,
        )

    # Also record overhead vs down checks
    ov_mask = arm_dir_pool[:, 1] > 0.4
    dn_mask = arm_dir_pool[:, 1] < -0.5
    ov_med = np.degrees(np.median(sh_rv_pool[ov_mask], axis=0)).round(2).tolist() if ov_mask.sum() > 10 else None
    dn_med = np.degrees(np.median(sh_rv_pool[dn_mask], axis=0)).round(2).tolist() if dn_mask.sum() > 10 else None

    prior = {
        "source_dataset": "SegerEnd/SprongMotion-100K",
        "source_license": "CC BY 4.0",
        "attribution": "Seger Endendijk (segerend.nl) — SprongMotion-100K generated by nvidia/Kimodo-SOMA-RP-v1.1",
        "shards": args.shards,
        "n_clips": n_clips,
        "n_frames_60fps": int(offsets[-1]),
        "n_frames_fitted": int(n_fit),
        "feature_names": ["1", "arm_dir_y", "arm_dir_z", "relu_arm_dir_y"],
        "W_shoulder_left_rad": np.round(W_L_rad, 6).tolist(),
        "W_shoulder_right_rad": np.round(W_R_rad, 6).tolist(),
        "W_shoulder_left_deg": np.round(np.degrees(W_L_rad), 3).tolist(),
        "W_shoulder_right_deg": np.round(np.degrees(W_R_rad), 3).tolist(),
        "shoulder_raw_std_deg": np.round(raw_L_deg.std(axis=0), 3).tolist(),
        "shoulder_residual_std_deg": np.round(res_L_deg.std(axis=0), 3).tolist(),
        "shoulder_left_rest_twist_deg": round(float(joint_stats["Shoulder"]["twist_deg"]["p50"]), 3),
        "shoulder_right_rest_twist_deg": round(float(-joint_stats["Shoulder"]["twist_deg"]["p50"]), 3),
        "overhead_arm_count": int(ov_mask.sum()),
        "overhead_shoulder_left_med_deg": ov_med,
        "down_arm_count": int(dn_mask.sum()),
        "down_shoulder_left_med_deg": dn_med,
        "joint_stats_left_equiv": joint_stats,
    }
    out_prior.write_text(json.dumps(prior, indent=2), encoding="utf-8")
    print(f"\nSaved Kimodo-SOMA prior -> {out_prior}", flush=True)
    print("W_shoulder_left_deg (rows=[1,y,z,relu(y)], cols=[rx,ry,rz]):\n", np.round(np.degrees(W_L_rad), 2), flush=True)
    print("Residual std (deg):", np.round(res_L_deg.std(axis=0), 2), "vs raw std:", np.round(raw_L_deg.std(axis=0), 2), flush=True)
    print(f"Overhead (y>0.4, n={ov_mask.sum()}): med_L={ov_med} | Down (y<-0.5, n={dn_mask.sum()}): med_L={dn_med}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
