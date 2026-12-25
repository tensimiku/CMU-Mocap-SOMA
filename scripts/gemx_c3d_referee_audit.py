#!/usr/bin/env python3
"""3-way C3D Referee Audit: Initial ASF/AMC (`BOOT`) vs. Video `GEM-X` vs. Final `SOMA`.

Evaluates all high-confidence GEM-X-verified clips that have matched optical C3D and
valid Stage-1 ASF/AMC bootstrap `.npz` files using:
  1. Protocol 1 (PA-C3D): Symmetric per-frame proper SE(3) Kabsch alignment with shared
     clip-level marker local offset `z_m` (capped at <= 0.25 m) using identical subject
     `scale_params` and identical outlier-filtered Vicon-41 markers for all 3 models.
     Reports whole-body and per-part RMSE, median, p95, and <25/30/50 mm match rates.
  2. Protocol 2 (Anatomical Vectors): Zero-free-parameter angular error (deg) between
     real C3D anatomical vectors (pelvis up, head fwd, L/R palm radial-ulnar, L/R foot
     fwd, and 8 limb chords) and canonical model axes (`world_rg_delta`), immune to
     static `z_m` absorption.
  3. Statistical comparisons: paired medians, 95% bootstrap CIs (2,000 resamples),
     win-rates, two-sided Wilcoxon signed-rank p-values, and stratifications by
     flagged status and solver mode.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmu_io import load_cmu_c3d
from soma_fk import axis_angle_to_mat, body23_fk_torch, build_soma_rest_spec
from soma_hybrid_solver import (
    B23_IDX,
    VICON41_TO_B23_PRIMARY,
    filter_c3d_outliers_kinematic,
)

PART_GROUPS: dict[str, tuple[str, ...]] = {
    "head": ("LFHD", "RFHD", "LBHD", "RBHD", "NOSE", "ANT"),
    "torso": ("C7", "T10", "CLAV", "STRN", "RBAC"),
    "pelvis": ("LFWT", "RFWT", "LBWT", "RBWT", "LASI", "RASI", "LPSI", "RPSI"),
    "l_arm": ("LSHO", "LUPA", "LELB", "LFRM"),
    "r_arm": ("RSHO", "RUPA", "RELB", "RFRM"),
    "l_hand": ("LWRA", "LWRB", "LFIN"),
    "r_hand": ("RWRA", "RWRB", "RFIN"),
    "l_leg": ("LTHI", "LKNE", "LSHN"),
    "r_leg": ("RTHI", "RKNE", "RSHN"),
    "l_foot": ("LANK", "LHEE", "LTOE", "LMT5"),
    "r_foot": ("RANK", "RHEE", "RTOE", "RMT5"),
}
MARKER_TO_PART: dict[str, str] = {
    mn: part for part, names in PART_GROUPS.items() for mn in names
}
PART_NAMES: list[str] = list(PART_GROUPS.keys())
LIMB_CHORD_SPECS: list[tuple[str, tuple[str, ...], tuple[str, ...], str, np.ndarray]] = [
    ("l_up_arm", ("LSHO",), ("LELB", "LFRM"), "LeftArm", np.array([1.0, 0.0, 0.0])),
    ("l_forearm", ("LELB",), ("LWRA", "LWRB"), "LeftForeArm", np.array([1.0, 0.0, 0.0])),
    ("r_up_arm", ("RSHO",), ("RELB", "RFRM"), "RightArm", np.array([-1.0, 0.0, 0.0])),
    ("r_forearm", ("RELB",), ("RWRA", "RWRB"), "RightForeArm", np.array([-1.0, 0.0, 0.0])),
    ("l_thigh", ("LFWT", "LASI"), ("LKNE",), "LeftLeg", np.array([0.0, -1.0, 0.0])),
    ("l_shin", ("LKNE",), ("LANK",), "LeftShin", np.array([0.0, -1.0, 0.0])),
    ("r_thigh", ("RFWT", "RASI"), ("RKNE",), "RightLeg", np.array([0.0, -1.0, 0.0])),
    ("r_shin", ("RKNE",), ("RANK",), "RightShin", np.array([0.0, -1.0, 0.0])),
]
ANAT_KEYS = [
    "pelvis_up",
    "head_fwd",
    "l_palm_axis",
    "r_palm_axis",
    "l_foot_fwd",
    "r_foot_fwd",
    "limb_chord_mean",
]


def _kabsch_se3(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute proper SE(3) rigid transform `(R, t)` minimizing `||R @ X_i + t - Y_i||`."""
    cx = X.mean(axis=0)
    cy = Y.mean(axis=0)
    H = (X - cx).T @ (Y - cy)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt = Vt.copy()
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cy - R @ cx
    return R, t


def _align_c3d_pa_and_fit_z(
    pts: np.ndarray,
    mask: np.ndarray,
    wp: np.ndarray,
    rg: np.ndarray,
    prim_j: np.ndarray,
    *,
    z_cap_m: float = 0.25,
    n_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pts_aligned (N,M,3), pred_m (N,M,3), z_m (M,3))` via symmetric alternating PA-C3D."""
    N, M, _ = pts.shape
    pts64 = pts.astype(np.float64)
    wp64 = wp.astype(np.float64)
    rg64 = rg.astype(np.float64)

    pts_al = np.zeros_like(pts64)
    z_m = np.zeros((M, 3), dtype=np.float64)
    has_z = np.zeros((M,), dtype=bool)

    def _fit_kabsch_all(targets: np.ndarray) -> np.ndarray:
        out = np.zeros_like(pts64)
        for k in range(N):
            vm = mask[k]
            if int(vm.sum()) < 4:
                continue
            R, t = _kabsch_se3(pts64[k, vm], targets[k, vm])
            out[k] = (pts64[k] @ R.T) + t
        return out

    # Init Kabsch directly to primary joint positions
    pred = wp64[:, prim_j]  # (N, M, 3)
    pts_al = _fit_kabsch_all(pred)

    for _ in range(n_iters):
        # Closed-form static clip-shared local offset z_m in canonical rg frame
        diff_w = pts_al - wp64[:, prim_j]  # (N, M, 3)
        for m in range(M):
            vm = mask[:, m]
            if int(vm.sum()) < 3:
                has_z[m] = False
                z_m[m] = 0.0
                continue
            j = int(prim_j[m])
            loc = np.einsum("nji,nj->ni", rg64[vm, j], diff_w[vm, m])  # rg^T @ diff_w
            zm = loc.mean(axis=0)
            zn = float(np.linalg.norm(zm))
            if zn > z_cap_m:
                zm = zm * (z_cap_m / zn)
            z_m[m] = zm
            has_z[m] = True
        # Predict marker positions & refit per-frame Kabsch
        pred = wp64[:, prim_j].copy()
        for m in range(M):
            if has_z[m]:
                j = int(prim_j[m])
                pred[:, m] += np.einsum("nij,j->ni", rg64[:, j], z_m[m])
        pts_al = _fit_kabsch_all(pred)

    return pts_al, pred, z_m


def _err_stats(errs_mm: np.ndarray) -> dict[str, float]:
    if errs_mm.size == 0:
        return {"n": 0}
    return {
        "n": int(errs_mm.size),
        "rmse_mm": round(float(np.sqrt(np.mean(errs_mm ** 2))), 2),
        "med_mm": round(float(np.median(errs_mm)), 2),
        "p95_mm": round(float(np.percentile(errs_mm, 95)), 2),
        "match25": round(float(np.mean(errs_mm <= 25.0) * 100.0), 2),
        "match30": round(float(np.mean(errs_mm <= 30.0) * 100.0), 2),
        "match50": round(float(np.mean(errs_mm <= 50.0) * 100.0), 2),
    }


def _vec_ang_deg(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(va, axis=-1, keepdims=True)
    nb = np.linalg.norm(vb, axis=-1, keepdims=True)
    ok = (na[:, 0] > 1e-4) & (nb[:, 0] > 1e-4)
    if not ok.any():
        return np.zeros((0,), dtype=np.float64)
    ua = va[ok] / na[ok]
    ub = vb[ok] / nb[ok]
    return np.degrees(np.arccos(np.clip((ua * ub).sum(axis=-1), -1.0, 1.0)))


def _compute_anatomical_errors(
    pts_al: np.ndarray,
    mask: np.ndarray,
    mnames: list[str],
    rg: np.ndarray,
) -> dict[str, float]:
    """Protocol 2: zero-free-parameter C3D anatomical vector angular errors (deg)."""
    N = pts_al.shape[0]
    imap = {mn: i for i, mn in enumerate(mnames)}
    rg64 = rg.astype(np.float64)

    def _mean_pos(names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        ids = [imap[n] for n in names if n in imap]
        if not ids:
            return np.zeros((N, 3)), np.zeros((N,), dtype=bool)
        sub_m = mask[:, ids]
        cnt = sub_m.sum(axis=1)
        ok = cnt > 0
        out = np.zeros((N, 3), dtype=np.float64)
        for idx in ids:
            out += np.where(mask[:, idx : idx + 1], pts_al[:, idx], 0.0)
        out[ok] /= cnt[ok, None]
        return out, ok

    res: dict[str, float] = {}

    # Pelvis up normal: cross(fwd_vec, left_vec) -> wait! In SOMA right-handed frame (+X left, +Y up, +Z fwd):
    # cross(+Z, +X) = +Y! Verify: (0,0,1) x (1,0,0) = (0, 1, 0).
    pf, ok_f = _mean_pos(("LFWT", "RFWT", "LASI", "RASI"))
    pb, ok_b = _mean_pos(("LBWT", "RBWT", "LPSI", "RPSI"))
    pl, ok_l = _mean_pos(("LFWT", "LBWT", "LASI", "LPSI"))
    pr, ok_r = _mean_pos(("RFWT", "RBWT", "RASI", "RPSI"))
    ok_p = ok_f & ok_b & ok_l & ok_r
    if ok_p.any():
        v_fwd = pf[ok_p] - pb[ok_p]
        v_left = pl[ok_p] - pr[ok_p]
        v_up = np.cross(v_fwd, v_left)
        m_up = rg64[ok_p, B23_IDX["Hips"], :, 1]
        ang = _vec_ang_deg(v_up, m_up)
        if ang.size:
            res["pelvis_up"] = round(float(np.median(ang)), 2)

    # Head forward
    hf, ok_hf = _mean_pos(("LFHD", "RFHD"))
    hb, ok_hb = _mean_pos(("LBHD", "RBHD"))
    ok_h = ok_hf & ok_hb
    if ok_h.any():
        ang = _vec_ang_deg(hf[ok_h] - hb[ok_h], rg64[ok_h, B23_IDX["Head"], :, 2])
        if ang.size:
            res["head_fwd"] = round(float(np.median(ang)), 2)

    # L/R Palm radial-ulnar: (LWRA - LWRB) vs +LeftHand_Y, (RWRA - RWRB) vs -RightHand_Y
    for key, a_nm, b_nm, j_nm, sgn in (
        ("l_palm_axis", "LWRA", "LWRB", "LeftHand", 1.0),
        ("r_palm_axis", "RWRA", "RWRB", "RightHand", -1.0),
    ):
        if a_nm in imap and b_nm in imap:
            ia, ib = imap[a_nm], imap[b_nm]
            ok = mask[:, ia] & mask[:, ib]
            if ok.any():
                ang = _vec_ang_deg(pts_al[ok, ia] - pts_al[ok, ib], sgn * rg64[ok, B23_IDX[j_nm], :, 1])
                if ang.size:
                    res[key] = round(float(np.median(ang)), 2)

    # L/R Foot forward: (LTOE - LHEE) vs +LeftFoot_Z (and right)
    for key, t_nm, h_nm, j_nm in (
        ("l_foot_fwd", "LTOE", "LHEE", "LeftFoot"),
        ("r_foot_fwd", "RTOE", "RHEE", "RightFoot"),
    ):
        if t_nm in imap and h_nm in imap:
            it, ih = imap[t_nm], imap[h_nm]
            ok = mask[:, it] & mask[:, ih]
            if ok.any():
                ang = _vec_ang_deg(pts_al[ok, it] - pts_al[ok, ih], rg64[ok, B23_IDX[j_nm], :, 2])
                if ang.size:
                    res[key] = round(float(np.median(ang)), 2)

    # 8 Limb chords
    chord_meds: list[float] = []
    for _, src_nms, dst_nms, j_nm, ax in LIMB_CHORD_SPECS:
        ps, oks = _mean_pos(src_nms)
        pd, okd = _mean_pos(dst_nms)
        ok = oks & okd
        if ok.any():
            mv = np.einsum("nij,j->ni", rg64[ok, B23_IDX[j_nm]], ax)
            ang = _vec_ang_deg(pd[ok] - ps[ok], mv)
            if ang.size:
                chord_meds.append(float(np.median(ang)))
    if chord_meds:
        res["limb_chord_mean"] = round(float(np.mean(chord_meds)), 2)
    return res


def _evaluate_model_on_clip(
    aa23: np.ndarray,
    sp: np.ndarray,
    spec,
    pts_sub: np.ndarray,
    mask_sub: np.ndarray,
    mnames: list[str],
    prim_j: np.ndarray,
) -> dict[str, Any]:
    N = aa23.shape[0]
    tr_zero = torch.zeros((N, 3), dtype=torch.float32)
    with torch.no_grad():
        _, wp_t, rg_t = body23_fk_torch(
            axis_angle_to_mat(torch.from_numpy(aa23.astype(np.float32))),
            tr_zero,
            spec,
            scale_params=torch.from_numpy(sp.astype(np.float32)),
        )
    wp = wp_t.numpy()
    rg = rg_t.numpy()

    pts_al, pred, _ = _align_c3d_pa_and_fit_z(pts_sub, mask_sub, wp, rg, prim_j)
    err_mm = np.linalg.norm(pts_al - pred, axis=-1) * 1000.0
    valid_errs = err_mm[mask_sub]
    overall = _err_stats(valid_errs)

    parts: dict[str, dict[str, float]] = {}
    for part in PART_NAMES:
        p_ids = [i for i, mn in enumerate(mnames) if MARKER_TO_PART.get(mn) == part]
        if not p_ids:
            continue
        pm = mask_sub[:, p_ids]
        pe = err_mm[:, p_ids][pm]
        if pe.size:
            parts[part] = _err_stats(pe)

    anat = _compute_anatomical_errors(pts_al, mask_sub, mnames, rg)
    return {"overall": overall, "parts": parts, "anat_deg": anat}


def _bootstrap_ci_median(diff: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = diff.size
    if n == 0:
        return 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(diff[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def _paired_summary(a: np.ndarray, b: np.ndarray, lower_is_better: bool = True) -> dict[str, Any]:
    """Compare `a` vs `b`: delta = `a - b`; win_rate = fraction where `a` beats `b`."""
    ok = np.isfinite(a) & np.isfinite(b)
    av, bv = a[ok], b[ok]
    if av.size == 0:
        return {"n": 0}
    diff = av - bv
    lo, hi = _bootstrap_ci_median(diff)
    wins = (diff < 0.0) if lower_is_better else (diff > 0.0)
    ties = np.isclose(diff, 0.0, atol=1e-9)
    try:
        if np.all(ties):
            p_val = 1.0
        else:
            p_val = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    except Exception:
        p_val = float("nan")
    return {
        "n": int(av.size),
        "med_a": round(float(np.median(av)), 3),
        "med_b": round(float(np.median(bv)), 3),
        "med_diff_a_minus_b": round(float(np.median(diff)), 3),
        "mean_diff_a_minus_b": round(float(np.mean(diff)), 3),
        "ci95_med_diff": [round(lo, 3), round(hi, 3)],
        "win_rate_a_pct": round(float(np.mean(wins) * 100.0), 2),
        "wilcoxon_p": float(f"{p_val:.3e}") if np.isfinite(p_val) else None,
    }


def _quantiles(vals: np.ndarray) -> dict[str, float]:
    v = vals[np.isfinite(vals)]
    if v.size == 0:
        return {}
    return {
        "n": int(v.size),
        "p25": round(float(np.percentile(v, 25)), 2),
        "p50": round(float(np.percentile(v, 50)), 2),
        "p75": round(float(np.percentile(v, 75)), 2),
        "p90": round(float(np.percentile(v, 90)), 2),
        "p95": round(float(np.percentile(v, 95)), 2),
        "mean": round(float(np.mean(v)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-json", default="outputs/gemx_allmpg/full_gemx_audit.json")
    ap.add_argument("--index-json", default="outputs/dataset_index.json")
    ap.add_argument("--boot-audit", default="outputs/bootstrap_audit.json")
    ap.add_argument("--log-dir", default="outputs/batch_logs_v5")
    ap.add_argument("--release-root", default="release")
    ap.add_argument("--out-json", default="outputs/gemx_allmpg/gemx_c3d_referee_audit.json")
    ap.add_argument("--max-frames-per-clip", type=int, default=240, help="Uniformly subsample very long clips for speed/balance")
    args = ap.parse_args()

    t0 = time.time()
    audit = json.loads(Path(args.audit_json).read_text(encoding="utf-8"))
    idx_map = {r["clip_id"]: r for r in json.loads(Path(args.index_json).read_text(encoding="utf-8"))["clips"]}
    boot_map = {r["clip_id"]: r for r in json.loads(Path(args.boot_audit).read_text(encoding="utf-8"))["clips"]}
    log_dir = Path(args.log_dir)
    release_root = Path(args.release_root)

    flagged_set = {x["clip_id"]: x["flags"] for x in audit.get("flagged_high_conf", [])}

    # Collect newest valid high-conf compare JSON per clip
    seen: dict[str, tuple[float, Path]] = {}
    for d_str in audit["scanned_dirs"]:
        d = Path(d_str)
        if not d.is_dir():
            continue
        for cp in d.glob("*_compare.json"):
            mt = cp.stat().st_mtime
            cid = cp.name.replace("_compare.json", "")
            if cid not in seen or mt > seen[cid][0]:
                seen[cid] = (mt, cp)

    spec = build_soma_rest_spec("cpu")
    b23_to_77 = np.array([p - 1 for p in spec.body23_to_pub], dtype=np.int32)

    clip_results: list[dict[str, Any]] = []
    skipped: dict[str, int] = defaultdict(int)

    for ci, cid in enumerate(sorted(seen.keys()), 1):
        cp = seen[cid][1]
        rep = json.loads(cp.read_text(encoding="utf-8"))
        if "error" in rep or "error" in rep.get("comparison", {}):
            skipped["compare_error"] += 1
            continue
        if rep["comparison"].get("confidence_tier") != "high":
            skipped["not_high_conf"] += 1
            continue

        irec = idx_map.get(cid)
        brec = boot_map.get(cid)
        lp = log_dir / f"{cid}.json"
        if not irec or not irec.get("has_c3d") or not irec.get("frame_match"):
            skipped["no_matched_c3d"] += 1
            continue
        if not brec or brec.get("status") != "ok" or not Path(brec["bootstrap_npz"]).exists():
            skipped["no_bootstrap"] += 1
            continue
        if not lp.exists():
            skipped["no_batch_log"] += 1
            continue

        g_npz = cp.parent / f"{cid}_gemx.npz"
        s_npz = release_root / "motions" / cid.split("_")[0] / f"{cid}.npz"
        if not g_npz.exists() or not s_npz.exists():
            skipped["missing_npz"] += 1
            continue

        try:
            lg = json.loads(lp.read_text(encoding="utf-8"))
            if lg.get("status") != "ok":
                skipped["log_not_ok"] += 1
                continue
            trim_lead = int(lg.get("metrics", {}).get("trimmed_leading_frames", 0) or 0)
            solver_mode = str(lg.get("solver_mode", ""))

            bd = np.load(brec["bootstrap_npz"], allow_pickle=False)
            trim_s, trim_e, stride = int(bd["trim_start"]), int(bd["trim_end"]), int(bd["stride"])
            boot_aa23 = bd["poses_b23_aa"].astype(np.float32)

            c3d = load_cmu_c3d(
                irec["c3d_path"],
                amc_root_pos_yup=bd["cmu_target_pos"][:, 0] if (irec.get("c3d_raw_n_markers") or 41) > 45 else None,
                trim_start=trim_s,
                trim_end=trim_e,
                stride=stride,
            )
            pts_full = c3d["points"][trim_s:trim_e][::stride]
            msk_full = c3d["mask"][trim_s:trim_e][::stride]
            mnames_full = list(c3d["marker_names"])
            keep_ids = [mi for mi, mn in enumerate(mnames_full) if mn in VICON41_TO_B23_PRIMARY]
            if len(keep_ids) < 12:
                skipped["too_few_vicon_markers"] += 1
                continue
            pts_v = pts_full[:, keep_ids].astype(np.float32)
            msk_v = msk_full[:, keep_ids].astype(bool)
            mnames = [mnames_full[mi] for mi in keep_ids]
            prim_j = np.array([VICON41_TO_B23_PRIMARY[mn] for mn in mnames], dtype=np.int64)

            # Filter physical C3D outliers identically once for all 3 models
            msk_v, _ = filter_c3d_outliers_kinematic(pts_v, msk_v)

            gd = np.load(str(g_npz), allow_pickle=True)
            sd = np.load(str(s_npz), allow_pickle=True)
            g_poses77 = gd["poses"].astype(np.float32)
            s_poses77 = sd["poses"].astype(np.float32)
            sp = sd["scale_params"].reshape(-1).astype(np.float32)
            obs = gd["observed_primary"].astype(bool) if "observed_primary" in gd.files else np.ones((len(g_poses77),), dtype=bool)

            cmp_d = rep["comparison"]
            alpha = float(cmp_d["alpha_60_per_30"])
            lag = int(cmp_d["lag_frames_60hz"])

            g_all = np.arange(len(g_poses77))
            s_all = np.rint(lag + alpha * g_all).astype(np.int32)
            c_all = s_all + trim_lead
            valid = (
                (s_all >= 0)
                & (s_all < len(s_poses77))
                & (c_all >= 0)
                & (c_all < len(pts_v))
                & (c_all < len(boot_aa23))
                & obs
            )
            g_v, s_v, c_v = g_all[valid], s_all[valid], c_all[valid]
            if len(g_v) < 10:
                skipped["too_few_aligned_frames"] += 1
                continue

            if args.max_frames_per_clip > 0 and len(g_v) > args.max_frames_per_clip:
                pick = np.linspace(0, len(g_v) - 1, args.max_frames_per_clip, dtype=int)
                g_v, s_v, c_v = g_v[pick], s_v[pick], c_v[pick]

            # Require >= 4 valid markers on selected frames
            good_m = msk_v[c_v].sum(axis=1) >= 4
            g_v, s_v, c_v = g_v[good_m], s_v[good_m], c_v[good_m]
            if len(g_v) < 10:
                skipped["too_few_good_c3d_frames"] += 1
                continue

            pts_sub = pts_v[c_v]
            msk_sub = msk_v[c_v]
            aa_boot = boot_aa23[c_v]
            aa_gemx = g_poses77[g_v][:, b23_to_77]
            aa_soma = s_poses77[s_v][:, b23_to_77]

            res_boot = _evaluate_model_on_clip(aa_boot, sp, spec, pts_sub, msk_sub, mnames, prim_j)
            res_gemx = _evaluate_model_on_clip(aa_gemx, sp, spec, pts_sub, msk_sub, mnames, prim_j)
            res_soma = _evaluate_model_on_clip(aa_soma, sp, spec, pts_sub, msk_sub, mnames, prim_j)

            clip_results.append({
                "clip_id": cid,
                "subject": cid.split("_")[0],
                "solver_mode": solver_mode,
                "is_flagged": cid in flagged_set,
                "flags": flagged_set.get(cid, []),
                "n_frames_eval": int(len(g_v)),
                "n_markers_vicon": int(len(mnames)),
                "alpha_60_per_30": alpha,
                "lag_frames_60hz": lag,
                "trim_lead": trim_lead,
                "boot": res_boot,
                "gemx": res_gemx,
                "soma": res_soma,
            })
        except Exception as exc:
            skipped[f"exc:{type(exc).__name__}"] += 1
            print(f"  [warn] {cid}: {type(exc).__name__}: {exc}", flush=True)

        if len(clip_results) > 0 and len(clip_results) % 100 == 0:
            print(f"  Processed {len(clip_results)} clips ({time.time() - t0:.1f}s)...", flush=True)

    print(f"Done evaluating {len(clip_results)} clips in {time.time() - t0:.1f}s | skipped={dict(skipped)}", flush=True)

    def _summarize_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_clips": 0}
        out: dict[str, Any] = {"n_clips": len(sub)}
        for metric, low_better in (
            ("rmse_mm", True),
            ("med_mm", True),
            ("p95_mm", True),
            ("match25", False),
            ("match30", False),
            ("match50", False),
        ):
            vb = np.array([c["boot"]["overall"].get(metric, np.nan) for c in sub], dtype=np.float64)
            vg = np.array([c["gemx"]["overall"].get(metric, np.nan) for c in sub], dtype=np.float64)
            vs = np.array([c["soma"]["overall"].get(metric, np.nan) for c in sub], dtype=np.float64)
            out[metric] = {
                "boot": _quantiles(vb),
                "gemx": _quantiles(vg),
                "soma": _quantiles(vs),
                "gemx_vs_boot": _paired_summary(vg, vb, lower_is_better=low_better),
                "soma_vs_gemx": _paired_summary(vs, vg, lower_is_better=low_better),
                "soma_vs_boot": _paired_summary(vs, vb, lower_is_better=low_better),
            }
        # Per-part RMSE (mm) & match30 (%)
        parts_out: dict[str, Any] = {}
        for part in PART_NAMES:
            vb_r = np.array([c["boot"]["parts"].get(part, {}).get("rmse_mm", np.nan) for c in sub], dtype=np.float64)
            vg_r = np.array([c["gemx"]["parts"].get(part, {}).get("rmse_mm", np.nan) for c in sub], dtype=np.float64)
            vs_r = np.array([c["soma"]["parts"].get(part, {}).get("rmse_mm", np.nan) for c in sub], dtype=np.float64)
            vb_m = np.array([c["boot"]["parts"].get(part, {}).get("match30", np.nan) for c in sub], dtype=np.float64)
            vg_m = np.array([c["gemx"]["parts"].get(part, {}).get("match30", np.nan) for c in sub], dtype=np.float64)
            vs_m = np.array([c["soma"]["parts"].get(part, {}).get("match30", np.nan) for c in sub], dtype=np.float64)
            parts_out[part] = {
                "rmse_mm": {
                    "boot_med": round(float(np.nanmedian(vb_r)), 2) if np.isfinite(vb_r).any() else None,
                    "gemx_med": round(float(np.nanmedian(vg_r)), 2) if np.isfinite(vg_r).any() else None,
                    "soma_med": round(float(np.nanmedian(vs_r)), 2) if np.isfinite(vs_r).any() else None,
                    "gemx_vs_boot": _paired_summary(vg_r, vb_r, lower_is_better=True),
                    "soma_vs_gemx": _paired_summary(vs_r, vg_r, lower_is_better=True),
                },
                "match30": {
                    "boot_med": round(float(np.nanmedian(vb_m)), 2) if np.isfinite(vb_m).any() else None,
                    "gemx_med": round(float(np.nanmedian(vg_m)), 2) if np.isfinite(vg_m).any() else None,
                    "soma_med": round(float(np.nanmedian(vs_m)), 2) if np.isfinite(vs_m).any() else None,
                    "gemx_vs_boot": _paired_summary(vg_m, vb_m, lower_is_better=False),
                    "soma_vs_gemx": _paired_summary(vs_m, vg_m, lower_is_better=False),
                },
            }
        out["parts"] = parts_out

        # Protocol 2 anatomical vectors (deg)
        anat_out: dict[str, Any] = {}
        for ak in ANAT_KEYS:
            vb_a = np.array([c["boot"]["anat_deg"].get(ak, np.nan) for c in sub], dtype=np.float64)
            vg_a = np.array([c["gemx"]["anat_deg"].get(ak, np.nan) for c in sub], dtype=np.float64)
            vs_a = np.array([c["soma"]["anat_deg"].get(ak, np.nan) for c in sub], dtype=np.float64)
            anat_out[ak] = {
                "boot": _quantiles(vb_a),
                "gemx": _quantiles(vg_a),
                "soma": _quantiles(vs_a),
                "gemx_vs_boot": _paired_summary(vg_a, vb_a, lower_is_better=True),
                "soma_vs_gemx": _paired_summary(vs_a, vg_a, lower_is_better=True),
                "soma_vs_boot": _paired_summary(vs_a, vb_a, lower_is_better=True),
            }
        out["anat_deg"] = anat_out
        return out

    # Stratifications
    summaries = {
        "all": _summarize_subset(clip_results),
        "flagged": _summarize_subset([c for c in clip_results if c["is_flagged"]]),
        "non_flagged": _summarize_subset([c for c in clip_results if not c["is_flagged"]]),
        "c3d_neural_hybrid": _summarize_subset([c for c in clip_results if c["solver_mode"] == "c3d_neural_hybrid"]),
        "c3d_neural_pure": _summarize_subset([c for c in clip_results if c["solver_mode"] == "c3d_neural_pure"]),
    }

    # Ranked clips where GEM-X beats BOOT and where GEM-X beats final SOMA
    gemx_beats_boot = sorted(
        [
            {
                "clip_id": c["clip_id"],
                "mode": c["solver_mode"],
                "flagged": c["is_flagged"],
                "boot_rmse": c["boot"]["overall"]["rmse_mm"],
                "gemx_rmse": c["gemx"]["overall"]["rmse_mm"],
                "soma_rmse": c["soma"]["overall"]["rmse_mm"],
                "delta_gemx_minus_boot": round(c["gemx"]["overall"]["rmse_mm"] - c["boot"]["overall"]["rmse_mm"], 2),
                "boot_m30": c["boot"]["overall"]["match30"],
                "gemx_m30": c["gemx"]["overall"]["match30"],
                "soma_m30": c["soma"]["overall"]["match30"],
            }
            for c in clip_results
            if c["gemx"]["overall"]["rmse_mm"] < c["boot"]["overall"]["rmse_mm"]
        ],
        key=lambda x: x["delta_gemx_minus_boot"],
    )
    gemx_beats_soma = sorted(
        [
            {
                "clip_id": c["clip_id"],
                "mode": c["solver_mode"],
                "flagged": c["is_flagged"],
                "flags": c["flags"],
                "boot_rmse": c["boot"]["overall"]["rmse_mm"],
                "gemx_rmse": c["gemx"]["overall"]["rmse_mm"],
                "soma_rmse": c["soma"]["overall"]["rmse_mm"],
                "delta_gemx_minus_soma": round(c["gemx"]["overall"]["rmse_mm"] - c["soma"]["overall"]["rmse_mm"], 2),
                "soma_m30": c["soma"]["overall"]["match30"],
                "gemx_m30": c["gemx"]["overall"]["match30"],
            }
            for c in clip_results
            if c["gemx"]["overall"]["rmse_mm"] < c["soma"]["overall"]["rmse_mm"]
        ],
        key=lambda x: x["delta_gemx_minus_soma"],
    )

    # Per-part clips where GEM-X beats SOMA by > 10 mm
    part_wins_gt10: dict[str, list[dict[str, Any]]] = {}
    part_wins_counts: dict[str, int] = {}
    for part in PART_NAMES:
        wins = []
        for c in clip_results:
            gp = c["gemx"]["parts"].get(part, {}).get("rmse_mm")
            sp_r = c["soma"]["parts"].get(part, {}).get("rmse_mm")
            bp = c["boot"]["parts"].get(part, {}).get("rmse_mm")
            if gp is not None and sp_r is not None and gp < sp_r - 10.0:
                wins.append({
                    "clip_id": c["clip_id"],
                    "mode": c["solver_mode"],
                    "boot": bp,
                    "gemx": gp,
                    "soma": sp_r,
                    "delta": round(gp - sp_r, 2),
                })
        wins.sort(key=lambda x: x["delta"])
        part_wins_counts[part] = len(wins)
        part_wins_gt10[part] = wins[:10]

    # Per-subject summary (median RMSE across clips)
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in clip_results:
        by_sub[c["subject"]].append(c)
    per_subject = []
    for sub, items in sorted(by_sub.items()):
        b_m = float(np.median([x["boot"]["overall"]["rmse_mm"] for x in items]))
        g_m = float(np.median([x["gemx"]["overall"]["rmse_mm"] for x in items]))
        s_m = float(np.median([x["soma"]["overall"]["rmse_mm"] for x in items]))
        per_subject.append({
            "subject": sub,
            "n_clips": len(items),
            "boot_rmse_med": round(b_m, 2),
            "gemx_rmse_med": round(g_m, 2),
            "soma_rmse_med": round(s_m, 2),
            "gemx_minus_boot": round(g_m - b_m, 2),
            "gemx_minus_soma": round(g_m - s_m, 2),
        })
    per_subject.sort(key=lambda x: x["gemx_minus_boot"])

    payload = {
        "n_evaluated": len(clip_results),
        "skipped": dict(skipped),
        "elapsed_sec": round(time.time() - t0, 1),
        "summaries": summaries,
        "gemx_beats_boot_count": len(gemx_beats_boot),
        "gemx_beats_boot_top20": gemx_beats_boot[:20],
        "gemx_beats_soma_count": len(gemx_beats_soma),
        "gemx_beats_soma_top20": gemx_beats_soma[:20],
        "part_gemx_beats_soma_gt10mm_counts": part_wins_counts,
        "part_gemx_beats_soma_gt10mm_top10": part_wins_gt10,
        "per_subject_sorted_by_gemx_minus_boot": per_subject,
        "clips": clip_results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_name(out_p.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_p)
    print(f"Saved {out_p} ({len(clip_results)} clips)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
