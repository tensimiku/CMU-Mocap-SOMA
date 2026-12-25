#!/usr/bin/env python3
"""Full 2,548-clip CMU MoCap -> NVlabs/SOMA-X batch converter (multi-GPU shard launcher & worker).

Features:
  - `--launch-multi-gpu --gpus 0,1 --workers-per-gpu 2`: spawns load-balanced shard workers
    (sorted by frame count descending, round-robin sharded).
  - Resume-safe: skips clips whose final .npz and JSON log already exist.
  - Atomic writes via `.tmp.npz` / `.tmp.json` -> `os.replace`.
  - Safety fallback: on non-head-inverted paired clips, if C3D neural hybrid degrades
    (multi-branch RMSE/limb-direction thresholds) without qualifying for pure-C3D auto-promotion,
    also runs `asf_amc_temporal` and keeps whichever has lower limb direction error.
  - Auto-promotes clean divergent Vicon-41 paired clips (lightly trimmed via `_trim_c3d_low_vis_ends`)
    to `c3d_neural_pure` and trims low-visibility volume-exit tails on non-`144` pure-C3D clips.
  - Saves official NVlabs/SOMA-X .npz (`keep_root=False`) with duplicate metadata embedded.
  - Runs `load_soma_npz` + `SOMALayer.pose` replay check every 25th clip.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Prevent OpenMP / MKL / OpenBLAS thread-pool spinlock thrashing during CPU RTS smoothing across multi-worker shards
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Clips visually verified to benefit from pure-C3D solving (counter-twist, wand jitter, or AMC divergence)
CURATED_PURE_C3D_CLIPS: set[str] = {
    "13_34", "26_11", "28_03", "28_05", "28_07", "29_20",
    "54_11", "54_16", "79_28", "79_84",
    "80_19", "80_30", "80_57", "80_66",
    "88_02", "88_05", "104_48", "111_06", "126_02",
}
# Clips visually verified to need neutral wrist swing (removes static AMC/DAMO wrist crook at start/run)
CURATED_NEUTRAL_HAND_CLIPS: set[str] = {"80_30", "91_50", "105_50", "104_48"}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_hips_tilt_map(path_str: str) -> dict[str, float]:
    """Load subject->hips_tilt_comp_deg map from nested or flat JSON config."""
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    src = raw.get("subjects", raw) if isinstance(raw, dict) else {}
    out: dict[str, float] = {}
    for k, v in src.items():
        if isinstance(v, dict):
            if "hips_tilt_comp_deg" in v:
                out[str(k)] = float(v["hips_tilt_comp_deg"])
        else:
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
    return out


def _limb_dir_err_deg(joints_b23: np.ndarray, cmu_target_pos: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    lp_ids = [p for p, _ in pairs]
    lc_ids = [c for _, c in pairs]
    vp = joints_b23[:, lc_ids] - joints_b23[:, lp_ids]
    vt = cmu_target_pos[:, lc_ids] - cmu_target_pos[:, lp_ids]
    dp = vp / np.maximum(np.linalg.norm(vp, axis=-1, keepdims=True), 1e-8)
    dt = vt / np.maximum(np.linalg.norm(vt, axis=-1, keepdims=True), 1e-8)
    return float(np.degrees(np.arccos(np.clip((dp * dt).sum(axis=-1), -1.0, 1.0))).mean())


def _trim_c3d_low_vis_ends(
    pts: np.ndarray,
    mask: np.ndarray,
    min_vis_ratio: float = 0.73,
    min_abs_vis: int = 30,
    max_trim_frac: float = 0.35,
) -> tuple[int, int]:
    """Return the longest contiguous high-visibility run (bridging <=3-frame flicker dips)."""
    T, M = mask.shape
    if T < 30 or M == 0:
        return 0, T
    thr = max(min_abs_vis, int(min_vis_ratio * M))
    ok = (mask.sum(axis=1) >= thr).copy()
    if not ok.any():
        return 0, T
    # Bridge tiny <= 3-frame flicker dips inside ok
    k = 0
    while k < T:
        if ok[k]:
            k += 1
            continue
        j = k
        while j < T and not ok[j]:
            j += 1
        if k > 0 and j < T and (j - k) <= 3:
            ok[k:j] = True
        k = j
    # Find longest contiguous True run
    best_s = best_e = 0
    k = 0
    while k < T:
        if not ok[k]:
            k += 1
            continue
        j = k
        while j < T and ok[j]:
            j += 1
        if (j - k) > (best_e - best_s):
            best_s, best_e = k, j
        k = j
    if (best_e - best_s) < 30 or (best_s + (T - best_e)) > int(max_trim_frac * T):
        return 0, T
    return best_s, best_e


def _check_kinematic_sanity_77(poses_77: np.ndarray, b23_to_77: np.ndarray) -> tuple[float, float]:
    """Return `(max_knee_step_deg, max_spine_yaw_deg)` on a solved `(T, 77, 3)` axis-angle clip."""
    from scipy.spatial.transform import Rotation

    aa = poses_77[:, b23_to_77].astype(np.float64)
    k_st = 0.0
    if aa.shape[0] >= 2:
        for ki in (16, 20):
            Rk = Rotation.from_rotvec(aa[:, ki]).as_matrix()
            rel = np.einsum("fji,fjk->fik", Rk[:-1], Rk[1:])
            ang = np.degrees(np.arccos(np.clip((rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)))
            k_st = max(k_st, float(ang.max()))
    R1 = Rotation.from_rotvec(aa[:, 1]).as_matrix()
    R2 = Rotation.from_rotvec(aa[:, 2]).as_matrix()
    R3 = Rotation.from_rotvec(aa[:, 3]).as_matrix()
    sy = float(np.abs(Rotation.from_matrix(R1 @ R2 @ R3).as_euler("yxz", degrees=True)[:, 0]).max())
    return k_st, sy


def _count_arm_hand_counter_twist_77(poses_77: np.ndarray, b23_to_77: np.ndarray) -> int:
    """Return max L/R frames with severe opposite arm-vs-hand twist (|arm|>115°, |hand|>55°, opposite sign)."""
    from scipy.spatial.transform import Rotation
    from soma_hybrid_solver import _swing_twist_np

    aa = poses_77[:, b23_to_77].astype(np.float64)
    worst = 0
    for ai, hi, ax in ((8, 10, [1.0, 0.0, 0.0]), (12, 14, [-1.0, 0.0, 0.0])):
        Ra = Rotation.from_rotvec(aa[:, ai]).as_matrix()
        Rh = Rotation.from_rotvec(aa[:, hi]).as_matrix()
        _, ta, _ = _swing_twist_np(Ra, ax)
        _, th, _ = _swing_twist_np(Rh, ax)
        ta_d, th_d = np.degrees(ta), np.degrees(th)
        n_bad = int(((np.abs(ta_d) > 115.0) & (np.abs(th_d) > 55.0) & (ta_d * th_d < 0.0)).sum())
        worst = max(worst, n_bad)
    return worst


def _est_len_60(rec: dict[str, Any], boot_map: dict[str, dict[str, Any]]) -> int:
    br = boot_map.get(rec["clip_id"], {})
    if br.get("status") == "ok" and br.get("F_60"):
        return int(br["F_60"])
    if rec.get("c3d_frames"):
        stride = 2 if rec.get("source_fps", 120.0) >= 100.0 else 1
        return int(rec["c3d_frames"]) // stride
    return 0


def run_shard(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from soma import SOMALayer
    from soma.io import load_soma_npz

    from cmu_io import load_cmu_c3d
    from soma_fk import build_soma_rest_spec, save_soma_clip_npz
    from soma_hybrid_solver import (
        LIMB_BONE_PAIRS_B23,
        VICON41_TO_B23_PRIMARY,
        load_soma_damo,
        solve_asf_amc_temporal,
        solve_c3d_neural_hybrid,
    )

    out_root = Path(args.out_root)
    motions_dir = out_root / "motions"
    log_dir = Path(args.log_dir)
    motions_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    idx_data = json.loads(Path(args.index_json).read_text(encoding="utf-8"))
    boot_data = json.loads(Path(args.boot_audit).read_text(encoding="utf-8"))
    boot_map = {r["clip_id"]: r for r in boot_data["clips"]}

    all_clips = sorted(
        idx_data["clips"],
        key=lambda r: (-_est_len_60(r, boot_map), r["clip_id"]),
    )
    only_set: set[str] | None = None
    if args.only_clips_file:
        only_set = {ln.strip() for ln in Path(args.only_clips_file).read_text(encoding="utf-8").splitlines() if ln.strip()}
        all_clips = [r for r in all_clips if r["clip_id"] in only_set]

    s144_scale: np.ndarray | None = None
    if args.subject_144_scale:
        s144_scale = np.load(args.subject_144_scale, allow_pickle=False).reshape(-1).astype(np.float32)

    hips_tilt_map = _load_hips_tilt_map(args.hips_tilt_json)
    if hips_tilt_map:
        print(f"[shard {args.shard}] Loaded hips_tilt_comp_deg for {len(hips_tilt_map)} subject(s): {hips_tilt_map}", flush=True)

    shard_clips = all_clips[args.shard :: args.num_shards]
    print(
        f"[shard {args.shard}/{args.num_shards} @ {args.device}] Assigned {len(shard_clips)} / {len(all_clips)} clips",
        flush=True,
    )

    device = args.device
    spec = build_soma_rest_spec(device)
    b23_to_77 = np.array([p - 1 for p in spec.body23_to_pub], dtype=np.int32)
    damo_model, damo_cfg = load_soma_damo(args.ckpt, device=device)
    soma_layer = SOMALayer(identity_model_type="soma", device=device, lod="xlo", correctives_model_path=None)

    t0 = time.time()
    n_done = 0
    n_skip = 0
    n_err = 0
    n_excl = 0
    n_fb_amc = 0
    n_replay_ok = 0

    for ci, rec in enumerate(shard_clips, 1):
        cid = rec["clip_id"]
        sub = rec["subject"]
        hips_comp = float(hips_tilt_map.get(sub, 0.0))
        sub_dir = motions_dir / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        out_npz = sub_dir / f"{cid}.npz"
        out_log = log_dir / f"{cid}.json"

        br = boot_map.get(cid, {})
        has_boot = br.get("status") == "ok"
        c3d_valid = rec.get("c3d_valid_frac") or 0.0
        use_c3d_paired = bool(rec["has_c3d"] and has_boot and rec["frame_match"] and c3d_valid >= 0.50)
        use_c3d_pure = bool(rec["has_c3d"] and (not has_boot or (not rec["frame_match"] and c3d_valid >= 0.70)))
        is_excluded = (not has_boot) and (not use_c3d_pure)

        # Resume safety (skipped when --only-clips-file explicitly requests overwriting)
        if only_set is None:
            if is_excluded and out_log.exists():
                n_skip += 1
                continue
            if (not is_excluded) and out_npz.exists() and out_log.exists():
                n_skip += 1
                continue

        if is_excluded:
            n_excl += 1
            payload = {
                "clip_id": cid,
                "subject": sub,
                "status": "excluded",
                "reason": br.get("reason") or br.get("error") or "no_valid_amc_or_c3d",
                "solver_mode": "excluded",
                "is_duplicate": bool(rec.get("is_duplicate", False)),
                "duplicate_group_id": rec.get("duplicate_group_id"),
                "canonical_clip_id": rec.get("canonical_clip_id") or cid,
            }
            _atomic_write_json(out_log, payload)
            continue

        try:
            bd = np.load(br["bootstrap_npz"], allow_pickle=False) if has_boot else None
            qa_b = br.get("qa", {}) if has_boot else {}
            head_inv = bool(qa_b.get("head_inverted", False))
            stride = int(bd["stride"]) if has_boot else (2 if rec["source_fps"] >= 100.0 else 1)

            fallback_to_amc = False
            promoted_to_pure_c3d = False
            fallback_reason = ""
            c3d_paired_err_deg = None
            c3d_paired_rmse_mm = None

            if use_c3d_paired:
                poses_b = bd["poses_b23_aa"]
                transl_b = bd["transl_init"]
                sp_b = bd["scale_params"]
                hm_b = bd["hand_glitch_mask"]
                lm_b = bd["limb_glitch_mask"] if "limb_glitch_mask" in bd.files else None
                pm_b = bd["pelvis_glitch_mask"] if "pelvis_glitch_mask" in bd.files else None
                trim_s, trim_e = int(bd["trim_start"]), int(bd["trim_end"])
                c3d_d = load_cmu_c3d(
                    rec["c3d_path"],
                    amc_root_pos_yup=bd["cmu_target_pos"][:, 0] if (rec.get("c3d_raw_n_markers") or 41) > 45 else None,
                    trim_start=trim_s,
                    trim_end=trim_e,
                    stride=stride,
                )
                pts60 = c3d_d["points"][trim_s:trim_e][::stride]
                msk60 = c3d_d["mask"][trim_s:trim_e][::stride]
                L = min(len(pts60), len(poses_b))
                if pts60.shape[1] > damo_cfg.n_max_markers or pts60.shape[1] < 10 or L < 6:
                    fallback_reason = f"marker_or_len_guard(M={pts60.shape[1]},L={L})"
                    sol = solve_asf_amc_temporal(
                        poses_b, transl_b, bd["target_rg_b23"], bd["cmu_target_pos"],
                        sp_b, spec, soma_layer, hand_glitch_mask=hm_b, limb_glitch_mask=lm_b,
                        pelvis_glitch_mask=pm_b, n_steps=120,
                        hips_tilt_comp_deg=hips_comp, device=device,
                    )
                    fallback_to_amc = True
                elif cid in CURATED_PURE_C3D_CLIPS:
                    s_tr, e_tr = _trim_c3d_low_vis_ends(pts60[:L], msk60[:L])
                    if (e_tr - s_tr) >= 30 and float(msk60[s_tr:e_tr].mean()) >= 0.88:
                        pts_p = pts60[s_tr:e_tr]
                        msk_p = msk60[s_tr:e_tr]
                    else:
                        s_tr, e_tr = 0, L
                        pts_p = pts60[:L]
                        msk_p = msk60[:L]
                    sol_pure = solve_c3d_neural_hybrid(
                        pts_p.copy(), msk_p.copy(), damo_model, damo_cfg, spec, soma_layer,
                        init_poses_b23_aa=None, init_transl=None, init_scale_params=sp_b.copy(),
                        head_inverted=False, optimize_scales=True,
                        align_marker_names=c3d_d["marker_names"], n_steps=240,
                        neutral_hand_swing=(cid in CURATED_NEUTRAL_HAND_CLIPS),
                        device=device,
                    )
                    sol_pure["metrics"]["trimmed_leading_frames"] = int(sol_pure["metrics"].get("trimmed_leading_frames", 0)) + int(s_tr)
                    sol_pure["metrics"]["trimmed_trailing_frames"] = int(sol_pure["metrics"].get("trimmed_trailing_frames", 0)) + int(L - e_tr)
                    sol = sol_pure
                    promoted_to_pure_c3d = True
                else:
                    sol_c3d = solve_c3d_neural_hybrid(
                        pts60[:L], msk60[:L], damo_model, damo_cfg, spec, soma_layer,
                        init_poses_b23_aa=poses_b[:L], init_transl=transl_b[:L],
                        init_scale_params=sp_b, hand_glitch_mask=hm_b[:L],
                        limb_glitch_mask=(lm_b[:L] if lm_b is not None else None),
                        pelvis_glitch_mask=(pm_b[:L] if pm_b is not None else None),
                        head_inverted=head_inv, optimize_scales=False,
                        align_marker_names=c3d_d["marker_names"],
                        n_steps=180,
                        neutral_hand_swing=(cid in CURATED_NEUTRAL_HAND_CLIPS),
                        hips_tilt_comp_deg=hips_comp,
                        device=device,
                    )
                    limb_c3d = _limb_dir_err_deg(sol_c3d["joints_b23"], bd["cmu_target_pos"][:L], LIMB_BONE_PAIRS_B23)
                    sol_c3d["metrics"]["limb_dir_err_deg"] = round(limb_c3d, 2)
                    c3d_paired_err_deg = round(limb_c3d, 2)
                    c3d_paired_rmse_mm = sol_c3d["metrics"]["marker_rmse_inlier_mm"]
                    sol = sol_c3d

                    # Clean Vicon-41 lightly-trimmed pure-C3D auto-promotion for divergent ASF/AMC clips
                    # (e.g., 104_26, 104_23, 03_02, 14_10, 19_04, 111_02, 138_33, 138_39) or severe
                    # arm-hand counter-twist clips (e.g., 01_14)
                    n_vic = sum(1 for mn in c3d_d["marker_names"] if mn in VICON41_TO_B23_PRIMARY)
                    paired_ct = _count_arm_hand_counter_twist_77(sol_c3d["poses_77_aa"], b23_to_77)
                    if (not head_inv) and (n_vic >= 25) and (c3d_paired_rmse_mm > 32.0 or paired_ct >= 100):
                        s_tr, e_tr = _trim_c3d_low_vis_ends(pts60[:L], msk60[:L])
                        pts_p = pts60[s_tr:e_tr]
                        msk_p = msk60[s_tr:e_tr]
                        n_jump_markers = 0
                        if pts_p.shape[0] >= 2:
                            for m_i in range(pts_p.shape[1]):
                                vm = msk_p[:, m_i]
                                vb = vm[:-1] & vm[1:]
                                if vb.any() and float(np.linalg.norm(np.diff(pts_p[:, m_i], axis=0), axis=-1)[vb].max()) > 0.25:
                                    n_jump_markers += 1
                        if (
                            pts_p.shape[0] >= 30
                            and float(msk_p.mean()) >= 0.90
                            and int(msk_p.sum(axis=1).min()) >= 22
                            and n_jump_markers <= 4
                        ):
                            sol_pure = solve_c3d_neural_hybrid(
                                pts_p.copy(), msk_p.copy(), damo_model, damo_cfg, spec, soma_layer,
                                init_poses_b23_aa=None, init_transl=None, init_scale_params=sp_b.copy(),
                                head_inverted=False, optimize_scales=True,
                                align_marker_names=c3d_d["marker_names"], n_steps=240,
                                neutral_hand_swing=(cid in CURATED_NEUTRAL_HAND_CLIPS),
                                device=device,
                            )
                            pm = sol_pure["metrics"]
                            p_rmse = float(pm["marker_rmse_inlier_mm"])
                            p_jk = float(pm["max_ee_pos_jerk_m_s3"])
                            p_av = float(pm["max_ee_ang_vel_deg_s"])
                            p_hd = float(pm["head_dot_up"])
                            p_kfl = float(pm.get("min_knee_flex_deg", 0.0))
                            p_efl = float(pm.get("min_elbow_flex_deg", 0.0))
                            p_kst, p_sy = _check_kinematic_sanity_77(sol_pure["poses_77_aa"], b23_to_77)
                            pure_ct = _count_arm_hand_counter_twist_77(sol_pure["poses_77_aa"], b23_to_77)
                            ok_rmse_imp = (
                                (p_rmse <= 28.0 or (p_rmse <= 32.0 and p_rmse < c3d_paired_rmse_mm - 15.0))
                                and p_rmse < c3d_paired_rmse_mm - 8.0
                            )
                            ok_ct_rescue = (
                                paired_ct >= 100
                                and pure_ct <= int(0.2 * paired_ct)
                                and p_rmse <= 35.0
                            )
                            if (
                                (ok_rmse_imp or ok_ct_rescue)
                                and p_jk <= 3500.0
                                and p_av <= 950.0
                                and p_hd >= 0.50
                                and p_kst <= 25.0
                                and p_sy <= 90.0
                                and p_kfl >= -10.0
                                and p_efl >= -10.0
                            ):
                                pm["trimmed_leading_frames"] = int(pm.get("trimmed_leading_frames", 0)) + int(s_tr)
                                pm["trimmed_trailing_frames"] = int(pm.get("trimmed_trailing_frames", 0)) + int(L - e_tr)
                                sol = sol_pure
                                promoted_to_pure_c3d = True

                    # Safety fallback safeguard (skipped if promoted to verified clean pure-C3D)
                    if (not promoted_to_pure_c3d) and (not head_inv) and (
                        ((c3d_paired_rmse_mm > 50.0) and (limb_c3d > 10.0))
                        or ((c3d_paired_rmse_mm > 70.0) and (limb_c3d > 7.5))
                        or ((c3d_paired_rmse_mm > 25.0) and (limb_c3d > 15.0))
                    ):
                        sol_amc = solve_asf_amc_temporal(
                            poses_b, transl_b, bd["target_rg_b23"], bd["cmu_target_pos"],
                            sp_b, spec, soma_layer, hand_glitch_mask=hm_b, limb_glitch_mask=lm_b,
                            pelvis_glitch_mask=pm_b, n_steps=120,
                            hips_tilt_comp_deg=hips_comp, device=device,
                        )
                        if sol_amc["metrics"]["limb_dir_err_deg"] < limb_c3d:
                            sol = sol_amc
                            fallback_to_amc = True
                            fallback_reason = f"c3d_safeguard(rmse={c3d_paired_rmse_mm:.1f}mm,limb={limb_c3d:.1f}deg)"
                            n_fb_amc += 1

            elif use_c3d_pure:
                c3d_d = load_cmu_c3d(rec["c3d_path"], amc_root_pos_yup=None)
                pts60 = c3d_d["points"][::stride]
                msk60 = c3d_d["mask"][::stride]
                mnames = list(c3d_d["marker_names"])
                if pts60.shape[1] > damo_cfg.n_max_markers:
                    vcount = msk60.sum(axis=0)
                    keep_ids = sorted(np.argsort(-vcount)[: damo_cfg.n_max_markers].tolist())
                    pts60 = pts60[:, keep_ids]
                    msk60 = msk60[:, keep_ids]
                    mnames = [mnames[k] for k in keep_ids]
                trim_lead_extra = 0
                trim_tail_extra = 0
                if sub != "144" and sum(1 for mn in mnames if mn in VICON41_TO_B23_PRIMARY) >= 25:
                    orig_len_p = len(pts60)
                    s_tr, e_tr = _trim_c3d_low_vis_ends(pts60, msk60, min_vis_ratio=0.88, min_abs_vis=37)
                    if (
                        (s_tr > 0 or e_tr < orig_len_p)
                        and (e_tr - s_tr) >= 30
                        and float(msk60[s_tr:e_tr].mean()) >= 0.90
                        and int(msk60[s_tr:e_tr].sum(axis=1).min()) >= 22
                    ):
                        pts60 = pts60[s_tr:e_tr]
                        msk60 = msk60[s_tr:e_tr]
                        trim_lead_extra = int(s_tr)
                        trim_tail_extra = int(orig_len_p - e_tr)
                if sub == "144" and s144_scale is not None:
                    sp_init = s144_scale.copy()
                    opt_sc = False
                else:
                    sp_init = bd["scale_params"] if has_boot else None
                    opt_sc = True
                sol = solve_c3d_neural_hybrid(
                    pts60, msk60, damo_model, damo_cfg, spec, soma_layer,
                    init_poses_b23_aa=None, init_transl=None, init_scale_params=sp_init,
                    head_inverted=False, optimize_scales=opt_sc,
                    align_marker_names=mnames, n_steps=240,
                    neutral_hand_swing=(cid in CURATED_NEUTRAL_HAND_CLIPS),
                    device=device,
                )
                if trim_lead_extra or trim_tail_extra:
                    sol["metrics"]["trimmed_leading_frames"] = int(sol["metrics"].get("trimmed_leading_frames", 0)) + trim_lead_extra
                    sol["metrics"]["trimmed_trailing_frames"] = int(sol["metrics"].get("trimmed_trailing_frames", 0)) + trim_tail_extra

            else:
                lm_b = bd["limb_glitch_mask"] if "limb_glitch_mask" in bd.files else None
                pm_b = bd["pelvis_glitch_mask"] if "pelvis_glitch_mask" in bd.files else None
                sol = solve_asf_amc_temporal(
                    bd["poses_b23_aa"], bd["transl_init"], bd["target_rg_b23"],
                    bd["cmu_target_pos"], bd["scale_params"], spec, soma_layer,
                    hand_glitch_mask=bd["hand_glitch_mask"], limb_glitch_mask=lm_b,
                    pelvis_glitch_mask=pm_b, n_steps=120,
                    hips_tilt_comp_deg=hips_comp, device=device,
                )

            poses_77 = sol["poses_77_aa"]
            transl = sol["transl"]
            sp_fin = sol["scale_params"]
            if not (np.isfinite(poses_77).all() and np.isfinite(transl).all() and np.isfinite(sp_fin).all()):
                raise ValueError("non-finite values in solved poses/transl/scale_params")
            if poses_77.shape[0] < 2:
                raise ValueError(f"degenerate output frame count T={poses_77.shape[0]}")

            tmp_npz = sub_dir / f"{cid}.tmp.npz"
            save_soma_clip_npz(
                tmp_npz, poses_77, transl, sp_fin, spec,
                extra_arrays={
                    "fps": np.float32(60.0),
                    "source_fps": np.float32(rec["source_fps"]),
                    "clip_id": np.array(cid),
                    "subject_id": np.array(sub),
                    "solver_mode": np.array(sol["solver_mode"]),
                    "is_duplicate": np.bool_(rec.get("is_duplicate", False)),
                    "duplicate_group_id": np.array(str(rec.get("duplicate_group_id") or "")),
                    "canonical_clip_id": np.array(str(rec.get("canonical_clip_id") or cid)),
                },
            )
            os.replace(tmp_npz, out_npz)

            # Periodic live SOMALayer replay check every 25th solved clip
            replay_checked = False
            if (n_done + 1) % 25 == 1:
                ld = load_soma_npz(out_npz)
                assert np.isfinite(ld.poses).all() and np.isfinite(ld.transl).all()
                with torch.no_grad():
                    soma_layer.prepare_identity(
                        torch.from_numpy(ld.identity_coeffs).to(device),
                        torch.from_numpy(ld.scale_params).to(device),
                    )
                    rep = soma_layer.pose(
                        poses=torch.from_numpy(np.ascontiguousarray(ld.poses[:5])).to(device),
                        transl=torch.from_numpy(np.ascontiguousarray(ld.transl[:5])).to(device),
                        apply_correctives=False,
                    )
                    assert torch.isfinite(rep["vertices"]).all()
                replay_checked = True
                n_replay_ok += 1

            m = sol["metrics"]
            payload = {
                "clip_id": cid,
                "subject": sub,
                "status": "ok",
                "solver_mode": sol["solver_mode"],
                "route": "c3d_pure_promoted" if promoted_to_pure_c3d else ("c3d_paired" if use_c3d_paired else ("c3d_pure" if use_c3d_pure else "amc_only")),
                "fallback_to_amc": fallback_to_amc,
                "promoted_to_pure_c3d": promoted_to_pure_c3d,
                "fallback_reason": fallback_reason,
                "hips_tilt_comp_deg": float(hips_comp if sol["solver_mode"] != "c3d_neural_pure" else 0.0),
                "c3d_paired_rmse_mm": c3d_paired_rmse_mm,
                "c3d_paired_limb_deg": c3d_paired_err_deg,
                "T60": int(poses_77.shape[0]),
                "source_fps": float(rec["source_fps"]),
                "npz_rel_path": f"motions/{sub}/{cid}.npz",
                "npz_bytes": int(out_npz.stat().st_size),
                "is_duplicate": bool(rec.get("is_duplicate", False)),
                "duplicate_group_id": rec.get("duplicate_group_id"),
                "canonical_clip_id": rec.get("canonical_clip_id") or cid,
                "head_inverted_raw": head_inv,
                "replay_checked": replay_checked,
                "metrics": m,
                "bootstrap_qa": {
                    "tier": br.get("tier"),
                    "head_dot_up_raw": qa_b.get("head_dot_up_raw"),
                    "raw_max_ee_ang_vel_deg_s": qa_b.get("raw_max_ee_ang_vel_deg_s"),
                    "raw_max_ee_pos_jerk_m_s3": qa_b.get("raw_max_ee_pos_jerk_m_s3"),
                    "n_foot_flips": qa_b.get("n_foot_flips", 0),
                    "n_wrist_flips": qa_b.get("n_wrist_flips", 0),
                    "n_spikes_repaired": qa_b.get("n_spikes_repaired", 0),
                    "n_teleports_repaired": qa_b.get("n_teleports_repaired", 0),
                    "n_head_flipped_frames": qa_b.get("n_head_flipped_frames", 0),
                    "n_pelvis_flips": qa_b.get("n_pelvis_flips", 0),
                    "n_proximal_limb_flips": qa_b.get("n_proximal_limb_flips", 0),
                },
            }
            _atomic_write_json(out_log, payload)
            n_done += 1

        except Exception as e:
            n_err += 1
            err_payload = {
                "clip_id": cid,
                "subject": sub,
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "is_duplicate": bool(rec.get("is_duplicate", False)),
                "duplicate_group_id": rec.get("duplicate_group_id"),
                "canonical_clip_id": rec.get("canonical_clip_id") or cid,
            }
            _atomic_write_json(out_log, err_payload)
            print(f"  [ERROR shard {args.shard} {cid}] {type(e).__name__}: {e}", flush=True)

        if ci % 10 == 0 or ci == len(shard_clips):
            elapsed = time.time() - t0
            rate = (n_done + n_excl + n_err) / max(elapsed, 1e-3)
            print(
                f"[shard {args.shard}] {ci}/{len(shard_clips)} | done={n_done} skip={n_skip} excl={n_excl} "
                f"err={n_err} fb_amc={n_fb_amc} replay={n_replay_ok} | {rate:.2f} clips/s ({elapsed/60:.1f}m)",
                flush=True,
            )

    print(
        f"[shard {args.shard}] COMPLETE in {(time.time()-t0)/60:.2f}m: "
        f"done={n_done} skip={n_skip} excl={n_excl} err={n_err} fb_amc={n_fb_amc} replay={n_replay_ok}",
        flush=True,
    )
    return 1 if n_err > 0 else 0


def launch_multi_gpu(args: argparse.Namespace) -> int:
    from gpu_health import is_gpu_smi_healthy, probe_healthy_gpus

    raw_gpus = args.gpus.strip().lower()
    if raw_gpus == "auto":
        healthy_ints = probe_healthy_gpus()
    else:
        req_ints = [int(g.strip().replace("cuda:", "")) for g in args.gpus.split(",") if g.strip()]
        healthy_ints = probe_healthy_gpus(requested=req_ints)
        if not healthy_ints:
            print(f"[warn] None of requested GPUs {req_ints} are healthy; probing all GPUs...", flush=True)
            healthy_ints = probe_healthy_gpus()
    if not healthy_ints:
        raise RuntimeError("No healthy CUDA GPUs detected by gpu_health.probe_healthy_gpus()")

    gpus = [str(g) for g in healthy_ints]
    num_shards = len(gpus) * args.workers_per_gpu
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    idx_data = json.loads(Path(args.index_json).read_text(encoding="utf-8"))
    boot_data = json.loads(Path(args.boot_audit).read_text(encoding="utf-8"))
    boot_map = {r["clip_id"]: r for r in boot_data["clips"]}
    all_clips = sorted(idx_data["clips"], key=lambda r: (-_est_len_60(r, boot_map), r["clip_id"]))
    only_set: set[str] | None = None
    if args.only_clips_file:
        only_set = {ln.strip() for ln in Path(args.only_clips_file).read_text(encoding="utf-8").splitlines() if ln.strip()}
        all_clips = [r for r in all_clips if r["clip_id"] in only_set]
    total_clips = len(all_clips)
    all_clip_ids = [r["clip_id"] for r in all_clips]

    procs: list[tuple[int, str, list[str], Path, subprocess.Popen, Any]] = []
    t0 = time.time()
    last_prog: dict[int, float] = {}
    killed_shards: set[int] = set()
    failed_gpu_ids: set[int] = set()
    print(f"Launching {num_shards} shard workers across healthy GPUs {gpus} ({args.workers_per_gpu}/GPU) for {total_clips} clips...", flush=True)
    for si in range(num_shards):
        gpu_id = gpus[si // args.workers_per_gpu]
        dev_label = f"cuda:{gpu_id}"
        shard_cids = all_clip_ids[si::num_shards]
        shard_log = log_dir / f"_shard_{si}.log"
        fh = open(shard_log, "w", encoding="utf-8")
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--device", "cuda:0",
            "--shard", str(si),
            "--num-shards", str(num_shards),
            "--out-root", args.out_root,
            "--log-dir", args.log_dir,
            "--ckpt", args.ckpt,
            "--index-json", args.index_json,
            "--boot-audit", args.boot_audit,
        ]
        if args.hips_tilt_json:
            cmd.extend(["--hips-tilt-json", args.hips_tilt_json])
        if args.only_clips_file:
            cmd.extend(["--only-clips-file", args.only_clips_file])
        if args.subject_144_scale:
            cmd.extend(["--subject-144-scale", args.subject_144_scale])
        worker_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": gpu_id,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=worker_env)
        procs.append((si, gpu_id, shard_cids, shard_log, p, fh))
        last_prog[si] = t0
        print(f"  Spawned shard {si} on {dev_label} (CUDA_VISIBLE_DEVICES={gpu_id}, pid={p.pid}) -> {shard_log}", flush=True)

    # Monitor until all workers exit (with GPU fault & stall watchdog)
    while True:
        now = time.time()
        for si, gpu_id, shard_cids, shard_log, p, fh in procs:
            if si in killed_shards or p.poll() is not None:
                continue
            try:
                if shard_log.exists():
                    mt = shard_log.stat().st_mtime
                    if mt > last_prog[si]:
                        last_prog[si] = mt
            except OSError:
                pass
            ok_smi, smi_reason = is_gpu_smi_healthy(int(gpu_id))
            stalled = (now - last_prog[si]) > 420.0
            if (not ok_smi) or stalled:
                why = smi_reason if not ok_smi else f"stalled>{int(now - last_prog[si])}s"
                print(f"[watchdog] Killing shard {si} on GPU {gpu_id} (pid={p.pid}): {why}", flush=True)
                try:
                    p.kill()
                except OSError:
                    pass
                killed_shards.add(si)
                failed_gpu_ids.add(int(gpu_id))

        alive = [p for si, _, _, _, p, _ in procs if si not in killed_shards and p.poll() is None]
        if only_set is not None:
            n_json = sum(1 for c in only_set if (log_dir / f"{c}.json").exists())
        else:
            n_json = sum(1 for f in log_dir.glob("*.json") if not f.name.startswith("_"))
        elapsed_m = (time.time() - t0) / 60.0
        rate = n_json / max(time.time() - t0, 1e-3)
        eta_m = ((total_clips - n_json) / rate / 60.0) if rate > 0.01 else 0.0
        print(
            f"[progress] {n_json}/{total_clips} ({100.0*n_json/max(total_clips,1):.1f}%) | "
            f"alive={len(alive)}/{len(procs)} | {rate:.2f} clips/s | elapsed={elapsed_m:.1f}m | eta={eta_m:.1f}m",
            flush=True,
        )
        if not alive:
            break
        time.sleep(30)

    exit_codes: dict[str, int] = {}
    retry_clips: list[str] = []
    for si, gpu_id, shard_cids, _, p, fh in procs:
        try:
            fh.close()
        except OSError:
            pass
        rc = -9 if si in killed_shards else p.returncode
        exit_codes[f"shard_{si}_cuda:{gpu_id}"] = rc
        if si in killed_shards or rc != 0:
            failed_gpu_ids.add(int(gpu_id))
            for cid in shard_cids:
                lp = log_dir / f"{cid}.json"
                if not lp.exists() or lp.stat().st_mtime < t0:
                    retry_clips.append(cid)
                    continue
                d = json.loads(lp.read_text(encoding="utf-8"))
                err_s = str(d.get("error", "")).lower()
                if d.get("status") == "error" and ("cuda" in err_s or "device" in err_s or "cublas" in err_s):
                    retry_clips.append(cid)

    # Mid-run GPU crash auto-recovery on surviving GPU(s)
    recovery_ok = True
    if retry_clips:
        retry_clips = sorted(set(retry_clips))
        surviving = probe_healthy_gpus(exclude=failed_gpu_ids)
        if surviving:
            rec_gpu = str(surviving[-1])
            retry_file = log_dir / "_gpu_recovery_clips.txt"
            retry_file.write_text("\n".join(retry_clips) + "\n", encoding="utf-8")
            rec_log = log_dir / "_shard_recovery.log"
            print(
                f"[recovery] Retrying {len(retry_clips)} clip(s) from failed GPU(s) {sorted(failed_gpu_ids)} "
                f"on surviving GPU {rec_gpu} -> {rec_log}",
                flush=True,
            )
            cmd_r = [
                sys.executable, str(Path(__file__).resolve()),
                "--device", "cuda:0",
                "--shard", "0",
                "--num-shards", "1",
                "--out-root", args.out_root,
                "--log-dir", args.log_dir,
                "--ckpt", args.ckpt,
                "--index-json", args.index_json,
                "--boot-audit", args.boot_audit,
                "--only-clips-file", str(retry_file),
            ]
            if args.hips_tilt_json:
                cmd_r.extend(["--hips-tilt-json", args.hips_tilt_json])
            if args.subject_144_scale:
                cmd_r.extend(["--subject-144-scale", args.subject_144_scale])
            env_r = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": rec_gpu,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            }
            with open(rec_log, "w", encoding="utf-8") as rfh:
                rr = subprocess.run(cmd_r, stdout=rfh, stderr=subprocess.STDOUT, env=env_r)
            exit_codes[f"recovery_cuda:{rec_gpu}"] = rr.returncode
            recovery_ok = rr.returncode == 0
        else:
            print(f"[recovery] ERROR: no surviving GPUs after failure on {sorted(failed_gpu_ids)}", flush=True)
            recovery_ok = False

    # Count final statuses (scoped to only_set when --only-clips-file is used)
    statuses: dict[str, int] = {}
    fb_count = 0
    if only_set is not None:
        check_files = [log_dir / f"{c}.json" for c in sorted(only_set) if (log_dir / f"{c}.json").exists()]
    else:
        check_files = [f for f in log_dir.glob("*.json") if not f.name.startswith("_")]
    for f in check_files:
        d = json.loads(f.read_text(encoding="utf-8"))
        st = d.get("status", "unknown")
        statuses[st] = statuses.get(st, 0) + 1
        if d.get("fallback_to_amc"):
            fb_count += 1
    print(
        f"\nALL SHARDS FINISHED in {(time.time()-t0)/60:.2f}m | exit_codes={exit_codes} | "
        f"statuses={statuses} | fallback_to_amc={fb_count}",
        flush=True,
    )
    if retry_clips:
        return 0 if (recovery_ok and statuses.get("error", 0) == 0) else 1
    return 0 if all(v == 0 for v in exit_codes.values()) and statuses.get("error", 0) == 0 else 1


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out-root", default=str(repo_root))
    ap.add_argument("--log-dir", default=str(repo_root / "outputs/batch_logs_v3"))
    ap.add_argument("--ckpt", default=str(repo_root / "outputs/checkpoints/soma_damo_v5_best.pt"))
    ap.add_argument("--index-json", default=str(repo_root / "outputs/dataset_index.json"))
    ap.add_argument("--boot-audit", default=str(repo_root / "outputs/bootstrap_audit.json"))
    ap.add_argument("--hips-tilt-json", default=str(repo_root / "configs/subject_hips_tilt_deg.json"))
    ap.add_argument("--launch-multi-gpu", action="store_true")
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--only-clips-file", default="")
    ap.add_argument("--subject-144-scale", default="")
    args = ap.parse_args()
    if args.launch_multi_gpu:
        return launch_multi_gpu(args)
    return run_shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
