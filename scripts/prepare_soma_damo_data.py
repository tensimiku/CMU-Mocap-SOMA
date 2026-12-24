#!/usr/bin/env python3
"""Prepare real paired (C3D optical markers <-> SOMA Body-23) training store for SOMA-DAMO.

Strictly label-agnostic supervision:
  1. Uses C3D marker names ONLY to rigidly align the clip's global coordinate frame (yaw + 3D shift)
     to the SOMA bootstrap trajectory and to filter out virtual skeleton markers / pick the right actor.
  2. Computes GT LBS joint assignments, weights (M, 3), and local offsets (M, 3, 3) purely from 3D
     rigid-frame temporal variance against SOMA Body-23 joint transforms (NO marker names!).
  3. Filters out any clip with LBS reprojection RMSE > 30 mm, keeping only clean real supervision.
  4. Splits 90% train / 10% val grouped by subject & duplicate cluster (zero data leakage).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmu_io import load_cmu_c3d  # noqa: E402
from soma_fk import (  # noqa: E402
    SOMA_BODY_23,
    SOMA_BODY_23_PARENTS,
    axis_angle_to_mat,
    body23_fk_torch,
    build_soma_rest_spec,
)


def _build_b23_kinematic_neighbors(max_hops: int = 2) -> list[list[int]]:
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

# Landmark bare-name -> SOMA_BODY_23 index (ONLY used for initial per-clip rigid frame alignment!)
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

B23_IDX = {n: i for i, n in enumerate(SOMA_BODY_23)}


HEAD_ALIGN_MARKERS = {"LFHD", "RFHD", "LBHD", "RBHD", "NOSE", "ANT"}


def align_c3d_to_soma_rigid_yaw_t(
    pts_c3d: np.ndarray,
    mask_c3d: np.ndarray,
    marker_names: list[str],
    soma_jp: np.ndarray,
    exclude_head: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute a single constant proper horizontal rigid transform (Ry, t) mapping C3D -> SOMA frame.

    Uses landmark pairs (pelvis, chest, shoulders, knees, ankles, toes, head) across subsampled frames.
    Returns (pts_aligned, R_yaw (3,3), t (3,), median_pair_err_m).
    """
    T = pts_c3d.shape[0]
    step = max(1, T // 120)
    f_ids = np.arange(0, T, step)

    src_list = []
    dst_list = []
    for mi, mn in enumerate(marker_names):
        if exclude_head and mn in HEAD_ALIGN_MARKERS:
            continue
        sname = ALIGN_LANDMARKS.get(mn)
        if sname is None:
            continue
        si = B23_IDX[sname]
        valid = mask_c3d[f_ids, mi]
        if valid.sum() < 3:
            continue
        vf = f_ids[valid]
        src_list.append(pts_c3d[vf, mi].astype(np.float64))
        dst_list.append(soma_jp[vf, si].astype(np.float64))

    if not src_list:
        return pts_c3d.copy(), np.eye(3), np.zeros(3), 9.9

    src = np.concatenate(src_list, axis=0)  # (N, 3)
    dst = np.concatenate(dst_list, axis=0)  # (N, 3)

    # Solve 2D XZ yaw rotation + 3D translation cleanly (preserves exact gravity +Y!)
    src_m = src.mean(axis=0)
    dst_m = dst.mean(axis=0)
    sc = src - src_m
    dc = dst - dst_m
    H = sc[:, [0, 2]].T @ dc[:, [0, 2]]
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(2)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[1, 1] = -1.0
    R2 = Vt.T @ D @ U.T
    R_y = np.eye(3, dtype=np.float64)
    R_y[0, 0] = R2[0, 0]
    R_y[0, 2] = R2[0, 1]
    R_y[2, 0] = R2[1, 0]
    R_y[2, 2] = R2[1, 1]
    t = dst_m - R_y @ src_m

    # Robust 1-step IRLS refinement on horizontal pairs within 0.35m (drops swapped/outlier markers)
    pred = src @ R_y.T + t
    errs = np.linalg.norm(pred - dst, axis=-1)
    inl = errs < max(0.35, float(np.median(errs)) * 2.5)
    if inl.sum() >= 20:
        s2 = src[inl]
        d2 = dst[inl]
        sm2, dm2 = s2.mean(axis=0), d2.mean(axis=0)
        H2 = (s2 - sm2)[:, [0, 2]].T @ (d2 - dm2)[:, [0, 2]]
        U2, _, Vt2 = np.linalg.svd(H2)
        D2 = np.eye(2)
        if np.linalg.det(Vt2.T @ U2.T) < 0:
            D2[1, 1] = -1.0
        R2b = Vt2.T @ D2 @ U2.T
        R_y = np.eye(3, dtype=np.float64)
        R_y[0, 0] = R2b[0, 0]
        R_y[0, 2] = R2b[0, 1]
        R_y[2, 0] = R2b[1, 0]
        R_y[2, 2] = R2b[1, 1]
        t = dm2 - R_y @ sm2
        errs = np.linalg.norm(src @ R_y.T + t - dst, axis=-1)

    pts_al = (pts_c3d.astype(np.float64) @ R_y.T + t).astype(np.float32)
    pts_al = np.where(mask_c3d[..., None], pts_al, 0.0)
    return pts_al, R_y, t, float(np.median(errs))


def fit_lbs_gt_label_agnostic(
    pts_al: np.ndarray,
    mask: np.ndarray,
    soma_R: np.ndarray,
    soma_p: np.ndarray,
) -> dict[str, Any]:
    """Fit label-agnostic LBS marker configuration (top-3 joints, weights, local offsets) from geometry!

    Uses minimum temporal variance in each joint's local frame (rigid-body consistency) combined with
    proximity, so shoulder/elbow/wrist/ankle markers attach to the TRUE moving bone.
    """
    T, M, _ = pts_al.shape
    J = soma_R.shape[1]  # 23
    # Subsample frames for speed on very long clips
    step = max(1, T // 300)
    fid = np.arange(0, T, step)
    P = pts_al[fid].astype(np.float64)    # (K, M, 3)
    V = mask[fid]                         # (K, M)
    R = soma_R[fid].astype(np.float64)    # (K, 23, 3, 3)
    t = soma_p[fid].astype(np.float64)    # (K, 23, 3)

    # Transform every marker into every joint's local frame: L[k, m, j] = R[k, j]^T @ (P[k, m] - t[k, j])
    diff = P[:, :, None, :] - t[:, None, :, :]            # (K, M, J, 3)
    loc = np.einsum("kjab,kmja->kmjb", R, diff)           # (K, M, J, 3)

    top3_j = np.zeros((M, 3), dtype=np.int64)
    top3_w = np.zeros((M, 3), dtype=np.float32)
    top3_z = np.zeros((M, 3, 3), dtype=np.float32)
    marker_rmse_m = np.full((M,), 9.9, dtype=np.float32)
    marker_ok = np.zeros((M,), dtype=bool)
    gt_inlier_full = np.zeros((T, M), dtype=bool)

    for m in range(M):
        vm = V[:, m]
        if vm.sum() < 5:
            continue
        lm = loc[vm, m]  # (Kv, J, 3)
        med = np.median(lm, axis=0)                      # (J, 3)
        dev = np.linalg.norm(lm - med[None], axis=-1)    # (Kv, J)
        # Robust attachment score: 75th percentile deviation + tiny proximity tie-breaker
        rob_err = np.percentile(dev, 75, axis=0)         # (J,)
        med_dist = np.linalg.norm(med, axis=-1)          # (J,)
        score = rob_err + 0.08 * med_dist

        # Pick primary joint + 2 best 2-hop kinematic neighbors (prevents cross-limb blending)
        j0 = int(np.argmin(score))
        nbr_sorted = sorted(_B23_NEIGHBORS_2HOP[j0], key=lambda j: float(score[j]))
        j1 = nbr_sorted[0] if len(nbr_sorted) >= 1 else j0
        j2 = nbr_sorted[1] if len(nbr_sorted) >= 2 else j0
        cand = np.array([j0, j1, j2], dtype=np.int64)
        # Inverse-variance weights
        inv_s = 1.0 / np.maximum(rob_err[cand] ** 2, 0.015 ** 2)
        if j1 == j0:
            inv_s[1] = 0.0
        if j2 == j0:
            inv_s[2] = 0.0
        w = inv_s / max(inv_s.sum(), 1e-12)

        # Fit exact local offsets Z (3, 3) via ridge least squares holding w fixed (fast & well-conditioned!)
        # p_pred[k] = sum_c w[c] * (R[k, cand[c]] @ z[c] + t[k, cand[c]])
        # => A * z = b, where A is (3*Kv, 9)
        Kv = int(vm.sum())
        Rc = R[vm][:, cand]  # (Kv, 3, 3, 3)
        tc = t[vm][:, cand]  # (Kv, 3, 3)
        pm = P[vm, m]        # (Kv, 3)
        b = (pm - np.sum(w[None, :, None] * tc, axis=1)).reshape(-1)  # (3*Kv,)
        A = (Rc * w[None, :, None, None]).transpose(0, 2, 1, 3).reshape(3 * Kv, 9)
        # Ridge toward single-joint median offset `med[cand]` for stability on static clips
        z0 = med[cand].reshape(-1)
        lam = 1e-2 * Kv
        AtA = A.T @ A + lam * np.eye(9)
        Atb = A.T @ b + lam * z0
        z_sol = np.linalg.solve(AtA, Atb).reshape(3, 3)

        # Evaluate 1-round outlier-resistant refit
        pred_k = np.sum(w[None, :, None] * (np.einsum("kcab,cb->kca", Rc, z_sol) + tc), axis=1)
        err_k = np.linalg.norm(pred_k - pm, axis=-1)
        inl = err_k < max(0.04, float(np.median(err_k)) * 2.5)
        if inl.sum() >= 5 and inl.sum() < Kv:
            Ki = int(inl.sum())
            Ai = A.reshape(Kv, 3, 9)[inl].reshape(3 * Ki, 9)
            bi = b.reshape(Kv, 3)[inl].reshape(3 * Ki)
            z_sol = np.linalg.solve(Ai.T @ Ai + 1e-2 * Ki * np.eye(9), Ai.T @ bi + 1e-2 * Ki * z0).reshape(3, 3)
            pred_k = np.sum(w[None, :, None] * (np.einsum("kcab,cb->kca", Rc, z_sol) + tc), axis=1)
            err_k = np.linalg.norm(pred_k - pm, axis=-1)

        # Also evaluate pure single-joint rigid offset: sometimes w=1 on best joint is cleaner!
        best_j = cand[0]
        pred_1 = np.einsum("kab,b->ka", R[vm, best_j], med[best_j]) + t[vm, best_j]
        err_1 = np.linalg.norm(pred_1 - pm, axis=-1)
        if float(np.median(err_1)) <= float(np.median(err_k)) + 0.002:
            # Prefer clean sparse attachment on the single rigid bone
            w = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            z_sol = np.zeros((3, 3), dtype=np.float64)
            z_sol[0] = med[best_j]
            z_sol[1] = med[cand[1]]
            z_sol[2] = med[cand[2]]
            err_k = err_1

        # Compute full-clip residual for GT outlier mask
        Rc_f = soma_R[:, cand].astype(np.float64)
        tc_f = soma_p[:, cand].astype(np.float64)
        pred_f = np.sum(w[None, :, None] * (np.einsum("tcab,cb->tca", Rc_f, z_sol) + tc_f), axis=1)
        err_f = np.linalg.norm(pred_f - pts_al[:, m].astype(np.float64), axis=-1)
        valid_m = mask[:, m]
        rmse = float(np.sqrt(np.mean(err_f[valid_m] ** 2))) if valid_m.any() else 9.9
        gt_inlier_full[:, m] = valid_m & (err_f < 0.05)

        top3_j[m] = cand
        top3_w[m] = w.astype(np.float32)
        top3_z[m] = z_sol.astype(np.float32)
        marker_rmse_m[m] = rmse
        marker_ok[m] = rmse < 0.045

    ok_rmse = marker_rmse_m[marker_ok]
    clip_rmse_mm = float(np.sqrt(np.mean(ok_rmse ** 2)) * 1000.0) if ok_rmse.size else 999.0
    return {
        "top3_joints": top3_j.astype(np.int32),     # (M, 3)
        "lbs_weights": top3_w.astype(np.float32),    # (M, 3)
        "local_offsets": top3_z.astype(np.float32),  # (M, 3, 3)
        "marker_rmse_mm": (marker_rmse_m * 1000.0).astype(np.float32),
        "marker_ok": marker_ok,
        "gt_inlier_mask": gt_inlier_full,
        "clip_rmse_mm": clip_rmse_mm,
        "n_ok_markers": int(marker_ok.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-json", default=str(REPO_ROOT / "outputs/dataset_index.json"))
    ap.add_argument("--boot-audit", default=str(REPO_ROOT / "outputs/bootstrap_audit.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data/soma_damo_store"))
    args = ap.parse_args()

    t0 = time.time()
    index_json = Path(args.index_json)
    boot_audit = Path(args.boot_audit)
    out_dir = Path(args.out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    idx_data = json.loads(index_json.read_text(encoding="utf-8"))
    boot_data = json.loads(boot_audit.read_text(encoding="utf-8"))
    boot_map = {r["clip_id"]: r for r in boot_data["clips"]}
    dup_groups = idx_data.get("duplicate_groups", [])

    # Build duplicate cluster ID so twin subjects never split across train/val
    parent_map: dict[str, str] = {}

    def find(x: str) -> str:
        while parent_map.get(x, x) != x:
            parent_map[x] = parent_map.get(parent_map[x], parent_map[x])
            x = parent_map[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent_map[rb] = ra

    for g in dup_groups:
        subs = sorted({m.split("_")[0] for m in g["members"]})
        for s in subs[1:]:
            union(subs[0], s)

    # Candidate clips: paired, exact frame match, non-duplicate (keep canonical only for training!),
    # valid_frac >= 0.85, Tier-A or clean Tier-B, not head_inverted, not asf_outlier
    candidates = []
    for rec in idx_data["clips"]:
        if not (rec["has_amc"] and rec["has_c3d"] and rec["frame_match"]):
            continue
        if rec["is_duplicate"]:
            continue
        if (rec.get("c3d_valid_frac") or 0.0) < 0.85:
            continue
        br = boot_map.get(rec["clip_id"])
        if not br or br.get("status") != "ok":
            continue
        qa = br.get("qa", {})
        if qa.get("head_inverted") or qa.get("asf_outlier"):
            continue
        if qa.get("n_pelvis_flips", 0) > 0 or qa.get("n_proximal_limb_flips", 0) > 0:
            continue
        if br.get("F_60", 0) < 16:
            continue
        # Require minimal EE glitching for clean supervision
        if qa.get("n_wrist_flips", 0) > 10 or qa.get("n_teleports_unrepaired", 0) > 0:
            continue
        candidates.append((rec, br))

    print(f"Found {len(candidates)} candidate clean paired (AMC+C3D) clips for SOMA-DAMO training store...")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    spec = build_soma_rest_spec(device)

    kept: list[dict[str, Any]] = []
    rejected_rmse = 0
    rejected_err = 0

    for ci, (rec, br) in enumerate(candidates, 1):
        cid = rec["clip_id"]
        try:
            with np.load(br["bootstrap_npz"], allow_pickle=False) as bd:
                poses_aa = bd["poses_b23_aa"].astype(np.float32)       # (T60, 23, 3)
                transl = bd["transl_init"].astype(np.float32)          # (T60, 3)
                scale_p = bd["scale_params"].astype(np.float32)        # (60,)
                cmu_pos = bd["cmu_target_pos"].astype(np.float32)      # (T60, 23, 3)
                trim_s = int(bd["trim_start"])
                trim_e = int(bd["trim_end"])
                stride = int(bd["stride"])

            c3d_d = load_cmu_c3d(rec["c3d_path"], amc_root_pos_yup=None)
            pts_full = c3d_d["points"]
            msk_full = c3d_d["mask"]
            if trim_e > pts_full.shape[0]:
                rejected_err += 1
                continue
            pts60 = pts_full[trim_s:trim_e][::stride]
            msk60 = msk_full[trim_s:trim_e][::stride]
            if pts60.shape[0] != poses_aa.shape[0] or pts60.shape[1] < 25 or pts60.shape[1] > 64:
                rejected_err += 1
                continue

            # Compute SOMA Body-23 FK on CUDA
            with torch.no_grad():
                R_rel = axis_angle_to_mat(torch.from_numpy(poses_aa).to(device))
                tr_t = torch.from_numpy(transl).to(device)
                sp_t = torch.from_numpy(scale_p).to(device)
                soma_R_t, soma_p_t, _ = body23_fk_torch(R_rel, tr_t, spec, scale_params=sp_t)
                soma_R = soma_R_t.cpu().numpy()
                soma_p = soma_p_t.cpu().numpy()

            # Re-check multi-actor selection if >1 actor
            if c3d_d["n_actors"] > 1:
                c3d_d = load_cmu_c3d(
                    rec["c3d_path"],
                    amc_root_pos_yup=cmu_pos[:, 0],
                    trim_start=trim_s,
                    trim_end=trim_e,
                    stride=stride,
                )
                pts60 = c3d_d["points"][trim_s:trim_e][::stride]
                msk60 = c3d_d["mask"][trim_s:trim_e][::stride]
                if pts60.shape[1] < 25 or pts60.shape[1] > 64:
                    rejected_err += 1
                    continue

            pts_al, R_yaw, t_al, align_err = align_c3d_to_soma_rigid_yaw_t(
                pts60, msk60, c3d_d["marker_names"], soma_p
            )
            fit = fit_lbs_gt_label_agnostic(pts_al, msk60, soma_R, soma_p)

            if fit["clip_rmse_mm"] > 30.0 or fit["n_ok_markers"] < 30:
                rejected_rmse += 1
                continue

            out_p = clips_dir / f"{cid}.npz"
            np.savez_compressed(
                out_p,
                points=pts_al.astype(np.float32),                   # (T, M, 3)
                mask=msk60.astype(bool),                            # (T, M)
                gt_inlier_mask=fit["gt_inlier_mask"].astype(bool),  # (T, M)
                top3_joints=fit["top3_joints"],                     # (M, 3) int32
                lbs_weights=fit["lbs_weights"],                     # (M, 3) float32
                local_offsets=fit["local_offsets"],                 # (M, 3, 3) float32
                marker_ok=fit["marker_ok"].astype(bool),            # (M,)
                poses_b23_aa=poses_aa,                              # (T, 23, 3) float32
                transl=transl,                                      # (T, 3) float32
                scale_params=scale_p,                               # (60,) float32
            )
            kept.append({
                "clip_id": cid,
                "subject": rec["subject"],
                "cluster": find(rec["subject"]),
                "T": int(pts60.shape[0]),
                "M": int(pts60.shape[1]),
                "n_ok_markers": fit["n_ok_markers"],
                "clip_rmse_mm": round(fit["clip_rmse_mm"], 2),
                "align_med_err_mm": round(align_err * 1000.0, 2),
                "path": str(out_p),
            })
        except Exception as e:
            rejected_err += 1
            if rejected_err <= 5:
                print(f"  [WARN {cid}] {type(e).__name__}: {e}")

        if ci % 150 == 0 or ci == len(candidates):
            rmses = [k["clip_rmse_mm"] for k in kept]
            med_r = float(np.median(rmses)) if rmses else 0.0
            print(
                f"  Processed {ci}/{len(candidates)} | kept={len(kept)} "
                f"rej_rmse={rejected_rmse} rej_err={rejected_err} "
                f"med_lbs_rmse={med_r:.2f}mm ({time.time()-t0:.1f}s)"
            )

    # Split 90% train / 10% val by duplicate-cluster (ensures zero subject/twin leakage!)
    clusters = sorted({k["cluster"] for k in kept})
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(clusters))
    n_val = max(3, int(round(0.10 * len(clusters))))
    val_clusters = {clusters[i] for i in perm[:n_val]}
    for k in kept:
        k["split"] = "val" if k["cluster"] in val_clusters else "train"

    n_train = sum(1 for k in kept if k["split"] == "train")
    n_val_clips = sum(1 for k in kept if k["split"] == "val")
    tot_frames = sum(k["T"] for k in kept)
    all_rmses = np.array([k["clip_rmse_mm"] for k in kept], dtype=np.float64) if kept else np.array([])
    all_align = np.array([k["align_med_err_mm"] for k in kept], dtype=np.float64) if kept else np.array([])

    manifest = {
        "total_candidates": len(candidates),
        "total_kept": len(kept),
        "train_clips": n_train,
        "val_clips": n_val_clips,
        "train_frames_60fps": sum(k["T"] for k in kept if k["split"] == "train"),
        "val_frames_60fps": sum(k["T"] for k in kept if k["split"] == "val"),
        "total_frames_60fps": tot_frames,
        "rejected_rmse": rejected_rmse,
        "rejected_err": rejected_err,
        "lbs_rmse_mm_stats": (
            {q: round(float(np.quantile(all_rmses, q)), 2) for q in [0.05, 0.25, 0.5, 0.75, 0.95]}
            if len(all_rmses) else {}
        ),
        "align_err_mm_stats": (
            {q: round(float(np.quantile(all_align, q)), 2) for q in [0.05, 0.25, 0.5, 0.75, 0.95]}
            if len(all_align) else {}
        ),
        "elapsed_sec": round(time.time() - t0, 2),
        "clips": kept,
    }
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== SOMA-DAMO TRAINING STORE READY ===")
    print(f"Kept={len(kept)} (train={n_train}, val={n_val_clips}), total_frames={tot_frames:,} ({tot_frames/60/3600:.2f}h)")
    print(f"LBS RMSE (mm) quantiles: {manifest['lbs_rmse_mm_stats']}")
    print(f"Align err (mm) quantiles: {manifest['align_err_mm_stats']}")
    print(f"Saved: {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
