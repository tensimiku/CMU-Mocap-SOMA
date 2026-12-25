#!/usr/bin/env python3
"""Build final release manifest.json, manifest.csv, dataset_summary.json, and curated QA sheets.

Verifies EVERY non-excluded .npz file exists, loads cleanly via `soma.io.load_soma_npz`,
has finite values and expected shapes, AND runs `SOMALayer.pose` replay on 100 stratified
sampled clips (including all 34 Subject 144 clips + top-10 worst residual clips).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

CURATED_QA = [
    "qa_02_01.png",
    "qa_24_01.png",
    "qa_126_01.png",
    "qa_127_32.png",
    "qa_143_21.png",
    "qa_144_01.png",
    "qa_144_05.png",
    "qa_138_54.png",
    "qa_117_05.png",
    "qa_69_35.png",
]


def _quantiles(vals: list[float], qs: list[float] | None = None) -> dict[str, float]:
    if not vals:
        return {}
    if qs is None:
        qs = [0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    arr = np.asarray(vals, dtype=np.float64)
    out = {f"p{int(round(q*100)):02d}": round(float(np.quantile(arr, q)), 2) for q in qs}
    out["max"] = round(float(arr.max()), 2)
    out["mean"] = round(float(arr.mean()), 2)
    return out


def _assign_quality_tier(row: dict[str, Any]) -> str:
    if row["status"] != "ok":
        return "excluded"
    mode = row["solver_mode"]
    m_rmse = row.get("marker_rmse_inlier_mm")
    limb = row.get("limb_dir_err_deg")
    av = row.get("max_ee_ang_vel_deg_s") or 0.0
    jerk = row.get("max_ee_pos_jerk_m_s3") or 0.0
    hd = row.get("head_dot_up")
    if hd is None:
        hd = 1.0

    is_c3d = mode in ("c3d_neural_hybrid", "c3d_neural_override", "c3d_neural_pure")
    if is_c3d:
        if m_rmse is not None and m_rmse <= 30.0 and av <= 950.0 and jerk <= 3500.0 and hd >= 0.0:
            return "gold"
        if m_rmse is not None and m_rmse <= 60.0 and jerk <= 6000.0:
            return "silver"
        return "bronze"
    else:
        if limb is not None and limb <= 5.0 and av <= 950.0 and jerk <= 3500.0 and hd >= 0.0:
            return "gold"
        if limb is not None and limb <= 12.0 and jerk <= 6000.0:
            return "silver"
        return "bronze"


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", default=str(repo_root))
    ap.add_argument("--log-dir", default=str(repo_root / "outputs/batch_logs_v3"))
    ap.add_argument("--index-json", default=str(repo_root / "outputs/dataset_index.json"))
    ap.add_argument("--pilot-qa", default=str(repo_root / "outputs/pilot_qa"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from soma import SOMALayer
    from soma.io import load_soma_npz

    t0 = time.time()
    rel_root = Path(args.release_root)
    log_dir = Path(args.log_dir)
    idx_data = json.loads(Path(args.index_json).read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    missing_files: list[str] = []
    corrupt_files: list[str] = []

    print(f"Verifying all {len(idx_data['clips'])} clips via soma.io.load_soma_npz...", flush=True)
    for ci, irec in enumerate(idx_data["clips"], 1):
        cid = irec["clip_id"]
        lp = log_dir / f"{cid}.json"
        if not lp.exists():
            missing_files.append(f"log:{cid}")
            continue
        lg = json.loads(lp.read_text(encoding="utf-8"))
        status = lg.get("status", "unknown")
        m = lg.get("metrics", {}) if status == "ok" else {}
        bqa = lg.get("bootstrap_qa", {}) if status == "ok" else {}

        rel_path = lg.get("npz_rel_path")
        npz_bytes = lg.get("npz_bytes", 0)
        t60 = lg.get("T60", 0)
        if status == "ok":
            if not rel_path:
                corrupt_files.append(f"missing_npz_rel_path:{cid}")
                fp = None
            else:
                fp = rel_root / rel_path
            if fp is None or not fp.exists():
                if fp is not None:
                    missing_files.append(str(fp))
                corrupt_files.append(f"missing:{cid}")
            else:
                try:
                    ld = load_soma_npz(fp)
                    assert ld.poses.ndim == 3 and ld.poses.shape[1:] == (77, 3), f"bad poses shape {ld.poses.shape}"
                    assert ld.transl.ndim == 2 and ld.transl.shape == (ld.poses.shape[0], 3), f"bad transl {ld.transl.shape}"
                    assert ld.scale_params.shape[-1] == 60, f"bad scale_params {ld.scale_params.shape}"
                    assert np.isfinite(ld.poses).all() and np.isfinite(ld.transl).all() and np.isfinite(ld.scale_params).all()
                    t60 = int(ld.poses.shape[0])
                    npz_bytes = int(fp.stat().st_size)
                except Exception as e:
                    corrupt_files.append(f"{cid}:{type(e).__name__}:{e}")

        row = {
            "clip_id": cid,
            "subject": irec["subject"],
            "status": status,
            "reason": lg.get("reason") or lg.get("error") or "",
            "solver_mode": lg.get("solver_mode", "excluded"),
            "route": lg.get("route", "excluded"),
            "fallback_to_amc": bool(lg.get("fallback_to_amc", False)),
            "promoted_to_pure_c3d": bool(lg.get("promoted_to_pure_c3d", False)),
            "fallback_reason": lg.get("fallback_reason", ""),
            "npz_path": rel_path if status == "ok" else None,
            "npz_bytes": npz_bytes,
            "fps": 60.0,
            "source_fps": float(irec["source_fps"]),
            "n_frames_60fps": t60,
            "duration_sec": round(t60 / 60.0, 3) if t60 else 0.0,
            "has_amc": bool(irec["has_amc"]),
            "has_c3d": bool(irec["has_c3d"]),
            "frame_match": bool(irec["frame_match"]),
            "is_duplicate": bool(irec.get("is_duplicate", False)),
            "duplicate_group_id": irec.get("duplicate_group_id"),
            "canonical_clip_id": irec.get("canonical_clip_id") or cid,
            "activity_description": irec.get("activity_description", ""),
            "walking_like": bool(irec.get("walking_like", False)),
            "head_inverted_raw": bool(lg.get("head_inverted_raw", False)),
            "head_dot_up_raw": bqa.get("head_dot_up_raw"),
            "head_dot_up": m.get("head_dot_up"),
            "marker_rmse_inlier_mm": m.get("marker_rmse_inlier_mm"),
            "marker_p95_inlier_mm": m.get("marker_p95_inlier_mm"),
            "marker_rmse_all_mm": m.get("marker_rmse_all_mm"),
            "outlier_frac": m.get("outlier_frac"),
            "limb_dir_err_deg": m.get("limb_dir_err_deg"),
            "raw_max_ee_ang_vel_deg_s": bqa.get("raw_max_ee_ang_vel_deg_s"),
            "max_ee_ang_vel_deg_s": m.get("max_ee_ang_vel_deg_s"),
            "raw_max_ee_pos_jerk_m_s3": bqa.get("raw_max_ee_pos_jerk_m_s3"),
            "max_ee_pos_jerk_m_s3": m.get("max_ee_pos_jerk_m_s3"),
            "p995_ee_pos_jerk_m_s3": m.get("p995_ee_pos_jerk_m_s3"),
            "stance_foot_med_m_s": m.get("stance_foot_med_m_s"),
            "stance_foot_p95_m_s": m.get("stance_foot_p95_m_s"),
            "post_rts_foot_lock_applied": bool(m.get("post_rts_foot_lock_applied", False)),
            "geom_lbs_fallback": bool(m.get("geom_lbs_fallback", False)),
            "rts_pass2_guard": bool(m.get("rts_pass2_guard", False)),
            "min_knee_flex_deg": m.get("min_knee_flex_deg"),
            "max_knee_side_deg": m.get("max_knee_side_deg"),
            "min_elbow_flex_deg": m.get("min_elbow_flex_deg"),
            "max_forearm_twist_deg": m.get("max_forearm_twist_deg"),
            "max_clavicle_twist_deg": m.get("max_clavicle_twist_deg"),
            "max_clavicle_swing_deg": m.get("max_clavicle_swing_deg"),
            "max_arm_twist_deg": m.get("max_arm_twist_deg"),
            "max_hand_twist_deg": m.get("max_hand_twist_deg"),
            "max_hand_swing_deg": m.get("max_hand_swing_deg"),
            "phys_outlier_frac": m.get("phys_outlier_frac"),
            "amc_prox_outlier_frac": m.get("amc_prox_outlier_frac"),
            "trimmed_leading_frames": int(m.get("trimmed_leading_frames", 0) or 0),
            "trimmed_trailing_frames": int(m.get("trimmed_trailing_frames", 0) or 0),
            "n_pelvis_flips_repaired": int(bqa.get("n_pelvis_flips", 0) or 0),
            "n_proximal_limb_flips_repaired": int(bqa.get("n_proximal_limb_flips", 0) or 0),
            "n_foot_flips_repaired": int(bqa.get("n_foot_flips", 0) or 0),
            "n_wrist_flips_repaired": int(bqa.get("n_wrist_flips", 0) or 0),
            "n_spikes_repaired": int(bqa.get("n_spikes_repaired", 0) or 0),
            "n_teleports_repaired": int(bqa.get("n_teleports_repaired", 0) or 0),
            "n_head_flipped_frames": int(bqa.get("n_head_flipped_frames", 0) or 0),
        }
        row["quality_tier"] = _assign_quality_tier(row)
        rows.append(row)
        if ci % 500 == 0 or ci == len(idx_data["clips"]):
            print(f"  Verified {ci}/{len(idx_data['clips'])} | missing={len(missing_files)} corrupt={len(corrupt_files)}", flush=True)

    # Stratified SOMALayer.pose replay on 100 clips (all 34 Subject 144 + top-10 worst residual + random stratified)
    ok_rows = [r for r in rows if r["status"] == "ok"]
    s144_ids = [r["clip_id"] for r in ok_rows if r["subject"] == "144"]
    worst_c3d = [
        r["clip_id"] for r in sorted(
            [r for r in ok_rows if r["marker_rmse_inlier_mm"] is not None],
            key=lambda x: -x["marker_rmse_inlier_mm"],
        )[:10]
    ]
    worst_amc = [
        r["clip_id"] for r in sorted(
            [r for r in ok_rows if r["solver_mode"] == "asf_amc_temporal" and r["limb_dir_err_deg"] is not None],
            key=lambda x: -x["limb_dir_err_deg"],
        )[:10]
    ]
    rng = np.random.default_rng(2026)
    pool_ids = [r["clip_id"] for r in ok_rows if r["clip_id"] not in set(s144_ids + worst_c3d + worst_amc)]
    extra_needed = max(0, 100 - len(set(s144_ids + worst_c3d + worst_amc)))
    rand_ids = rng.choice(pool_ids, size=min(extra_needed, len(pool_ids)), replace=False).tolist() if extra_needed else []
    replay_ids = sorted(set(s144_ids + worst_c3d + worst_amc + rand_ids))
    row_map = {r["clip_id"]: r for r in rows}

    if args.device == "auto" or args.device.startswith("cuda"):
        try:
            from gpu_health import pick_best_device
            device = pick_best_device(args.device)
        except Exception as exc:
            print(f"[warn] gpu_health probe failed ({exc}); falling back to default check", flush=True)
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device={device} for SOMALayer.pose replay verification", flush=True)
    soma_layer = SOMALayer(identity_model_type="soma", device=device, lod="xlo", correctives_model_path=None)
    replay_failures: list[str] = []
    for cid in replay_ids:
        fp = rel_root / row_map[cid]["npz_path"]
        try:
            ld = load_soma_npz(fp)
            sample_f = np.linspace(0, max(ld.poses.shape[0] - 1, 0), min(8, ld.poses.shape[0]), dtype=int)
            with torch.no_grad():
                soma_layer.prepare_identity(
                    torch.from_numpy(ld.identity_coeffs).to(device),
                    torch.from_numpy(ld.scale_params).to(device),
                )
                rep = soma_layer.pose(
                    poses=torch.from_numpy(np.ascontiguousarray(ld.poses[sample_f])).to(device),
                    transl=torch.from_numpy(np.ascontiguousarray(ld.transl[sample_f])).to(device),
                    apply_correctives=False,
                )
                assert torch.isfinite(rep["vertices"]).all()
        except Exception as e:
            replay_failures.append(f"{cid}:{type(e).__name__}:{e}")

    # Copy curated QA sheets
    qa_dst = rel_root / "qa_sheets"
    qa_dst.mkdir(parents=True, exist_ok=True)
    qa_src = Path(args.pilot_qa)
    copied_qa = []
    for fn in CURATED_QA:
        sp = qa_src / fn
        if sp.exists():
            shutil.copy2(sp, qa_dst / fn)
            copied_qa.append(f"qa_sheets/{fn}")

    # Write manifest.json and manifest.csv
    manifest = {
        "dataset": "CMU-Mocap-SOMA",
        "total_clips": len(rows),
        "total_converted": len(ok_rows),
        "total_excluded": sum(1 for r in rows if r["status"] != "ok"),
        "clips": rows,
    }
    man_tmp = rel_root / "manifest.json.tmp"
    man_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(man_tmp, rel_root / "manifest.json")

    csv_fields = [
        "clip_id", "subject", "status", "reason", "quality_tier", "solver_mode", "route",
        "fallback_to_amc", "promoted_to_pure_c3d", "npz_path", "npz_bytes", "fps", "source_fps", "n_frames_60fps",
        "duration_sec", "has_amc", "has_c3d", "frame_match", "is_duplicate",
        "duplicate_group_id", "canonical_clip_id", "walking_like", "activity_description",
        "head_inverted_raw", "head_dot_up_raw", "head_dot_up",
        "marker_rmse_inlier_mm", "marker_p95_inlier_mm", "limb_dir_err_deg", "outlier_frac",
        "raw_max_ee_ang_vel_deg_s", "max_ee_ang_vel_deg_s",
        "raw_max_ee_pos_jerk_m_s3", "max_ee_pos_jerk_m_s3", "p995_ee_pos_jerk_m_s3",
        "stance_foot_med_m_s", "stance_foot_p95_m_s", "post_rts_foot_lock_applied",
        "geom_lbs_fallback", "rts_pass2_guard",
        "min_knee_flex_deg", "max_knee_side_deg", "min_elbow_flex_deg",
        "max_forearm_twist_deg", "max_clavicle_twist_deg", "max_clavicle_swing_deg",
        "max_arm_twist_deg", "max_hand_twist_deg", "max_hand_swing_deg",
        "phys_outlier_frac", "amc_prox_outlier_frac",
        "trimmed_leading_frames", "trimmed_trailing_frames",
        "n_pelvis_flips_repaired", "n_proximal_limb_flips_repaired",
        "n_foot_flips_repaired", "n_wrist_flips_repaired", "n_spikes_repaired",
        "n_teleports_repaired", "n_head_flipped_frames",
    ]
    csv_tmp = rel_root / "manifest.csv.tmp"
    with open(csv_tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in csv_fields})
    os.replace(csv_tmp, rel_root / "manifest.csv")

    # Compute rich corpus summary
    mode_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {}
    for r in rows:
        mode_counts[r["solver_mode"]] = mode_counts.get(r["solver_mode"], 0) + 1
        tier_counts[r["quality_tier"]] = tier_counts.get(r["quality_tier"], 0) + 1

    c3d_rows = [r for r in ok_rows if r["marker_rmse_inlier_mm"] is not None]
    amc_rows = [r for r in ok_rows if r["solver_mode"] == "asf_amc_temporal"]
    limb_all = [r["limb_dir_err_deg"] for r in ok_rows if r["limb_dir_err_deg"] is not None]
    raw_av = [r["raw_max_ee_ang_vel_deg_s"] for r in ok_rows if r["raw_max_ee_ang_vel_deg_s"] is not None]
    fin_av = [r["max_ee_ang_vel_deg_s"] for r in ok_rows if r["max_ee_ang_vel_deg_s"] is not None]
    raw_jk = [r["raw_max_ee_pos_jerk_m_s3"] for r in ok_rows if r["raw_max_ee_pos_jerk_m_s3"] is not None]
    fin_jk = [r["max_ee_pos_jerk_m_s3"] for r in ok_rows if r["max_ee_pos_jerk_m_s3"] is not None]
    p995_jk = [r["p995_ee_pos_jerk_m_s3"] for r in ok_rows if r["p995_ee_pos_jerk_m_s3"] is not None]

    total_frames = sum(r["n_frames_60fps"] for r in ok_rows)
    total_bytes = sum(r["npz_bytes"] for r in ok_rows)
    uniq_rows = [r for r in ok_rows if not r["is_duplicate"]]
    uniq_frames = sum(r["n_frames_60fps"] for r in uniq_rows)

    worst_20_c3d = [
        {
            "clip_id": r["clip_id"], "solver_mode": r["solver_mode"], "quality_tier": r["quality_tier"],
            "T60": r["n_frames_60fps"], "m_rmse_mm": r["marker_rmse_inlier_mm"],
            "limb_deg": r["limb_dir_err_deg"], "max_ee_av": r["max_ee_ang_vel_deg_s"],
            "max_jerk": r["max_ee_pos_jerk_m_s3"], "head_dot_up": r["head_dot_up"],
        }
        for r in sorted(c3d_rows, key=lambda x: -x["marker_rmse_inlier_mm"])[:20]
    ]
    worst_20_amc = [
        {
            "clip_id": r["clip_id"], "quality_tier": r["quality_tier"], "T60": r["n_frames_60fps"],
            "limb_deg": r["limb_dir_err_deg"], "max_ee_av": r["max_ee_ang_vel_deg_s"],
            "max_jerk": r["max_ee_pos_jerk_m_s3"], "head_dot_up": r["head_dot_up"],
        }
        for r in sorted([r for r in amc_rows if r["limb_dir_err_deg"] is not None], key=lambda x: -x["limb_dir_err_deg"])[:20]
    ]
    s144_summary = {
        "n_clips": len(s144_ids),
        "marker_rmse_inlier_mm": _quantiles([row_map[c]["marker_rmse_inlier_mm"] for c in s144_ids if row_map[c]["marker_rmse_inlier_mm"] is not None]),
        "max_ee_pos_jerk_m_s3": _quantiles([row_map[c]["max_ee_pos_jerk_m_s3"] for c in s144_ids if row_map[c]["max_ee_pos_jerk_m_s3"] is not None]),
    }

    summary = {
        "dataset_name": "CMU-Mocap-SOMA",
        "fps": 60.0,
        "total_clips_indexed": len(rows),
        "total_clips_converted": len(ok_rows),
        "total_clips_excluded": sum(1 for r in rows if r["status"] != "ok"),
        "excluded_clips": [{"clip_id": r["clip_id"], "reason": r["reason"]} for r in rows if r["status"] != "ok"],
        "total_subjects": len({r["subject"] for r in ok_rows}),
        "total_frames_60fps": total_frames,
        "total_hours": round(total_frames / 60.0 / 3600.0, 3),
        "unique_non_duplicate_clips": len(uniq_rows),
        "unique_non_duplicate_frames_60fps": uniq_frames,
        "unique_non_duplicate_hours": round(uniq_frames / 60.0 / 3600.0, 3),
        "duplicate_clips_tagged": sum(1 for r in ok_rows if r["is_duplicate"]),
        "duplicate_groups": idx_data.get("n_duplicate_groups", 0),
        "total_npz_mb": round(total_bytes / (1024 * 1024), 2),
        "solver_modes": mode_counts,
        "quality_tiers": tier_counts,
        "fallback_to_amc_count": sum(1 for r in ok_rows if r["fallback_to_amc"]),
        "promoted_to_pure_c3d_count": sum(1 for r in ok_rows if r["promoted_to_pure_c3d"]),
        "geom_lbs_fallback_count": sum(1 for r in ok_rows if r["geom_lbs_fallback"]),
        "rts_pass2_guard_count": sum(1 for r in ok_rows if r["rts_pass2_guard"]),
        "head_inverted_fixed_clips": [
            {"clip_id": r["clip_id"], "mode": r["solver_mode"], "raw": r["head_dot_up_raw"], "final": r["head_dot_up"]}
            for r in ok_rows if r["head_inverted_raw"]
        ],
        "total_stage1_repairs": {
            "pelvis_flips_repaired": sum(r["n_pelvis_flips_repaired"] for r in ok_rows),
            "proximal_limb_flips_repaired": sum(r["n_proximal_limb_flips_repaired"] for r in ok_rows),
            "foot_flips_unwrapped": sum(r["n_foot_flips_repaired"] for r in ok_rows),
            "wrist_flips_unwrapped": sum(r["n_wrist_flips_repaired"] for r in ok_rows),
            "spikes_slerp_repaired": sum(r["n_spikes_repaired"] for r in ok_rows),
            "teleports_repaired": sum(r["n_teleports_repaired"] for r in ok_rows),
            "head_flipped_frames": sum(r["n_head_flipped_frames"] for r in ok_rows),
        },
        "metrics": {
            "c3d_marker_rmse_inlier_mm": _quantiles([r["marker_rmse_inlier_mm"] for r in c3d_rows]),
            "c3d_marker_p95_inlier_mm": _quantiles([r["marker_p95_inlier_mm"] for r in c3d_rows if r["marker_p95_inlier_mm"] is not None]),
            "limb_dir_err_deg_all_amc_backed": _quantiles(limb_all),
            "limb_dir_err_deg_amc_only": _quantiles([r["limb_dir_err_deg"] for r in amc_rows if r["limb_dir_err_deg"] is not None]),
            "raw_max_ee_ang_vel_deg_s": _quantiles(raw_av),
            "final_max_ee_ang_vel_deg_s": _quantiles(fin_av),
            "raw_max_ee_pos_jerk_m_s3": _quantiles(raw_jk),
            "final_max_ee_pos_jerk_m_s3": _quantiles(fin_jk),
            "final_p995_ee_pos_jerk_m_s3": _quantiles(p995_jk),
            "subject_144_c3d_only": s144_summary,
        },
        "verification": {
            "missing_files": missing_files,
            "corrupt_files": corrupt_files,
            "soma_layer_replay_checked": len(replay_ids),
            "soma_layer_replay_failures": replay_failures,
            "curated_qa_sheets": copied_qa,
        },
        "worst_20_c3d_by_rmse": worst_20_c3d,
        "worst_20_amc_by_limb_deg": worst_20_amc,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sum_tmp = rel_root / "dataset_summary.json.tmp"
    sum_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(sum_tmp, rel_root / "dataset_summary.json")

    print("\n=== RELEASE MANIFEST & VERIFICATION DONE ===")
    print(f"Converted={len(ok_rows)} / {len(rows)} (excluded={summary['total_clips_excluded']}), missing={len(missing_files)}, corrupt={len(corrupt_files)}, replay_fail={len(replay_failures)}/{len(replay_ids)}")
    print(f"Frames={total_frames:,} ({summary['total_hours']}h) | Unique={len(uniq_rows)} ({summary['unique_non_duplicate_hours']}h) | Size={summary['total_npz_mb']} MB")
    print(f"Modes: {mode_counts}")
    print(f"Tiers: {tier_counts}")
    print(f"Fallback->AMC: {summary['fallback_to_amc_count']} | Promoted->PureC3D: {summary['promoted_to_pure_c3d_count']} | GeomLBS FB: {summary['geom_lbs_fallback_count']} | RTS2 guard: {summary['rts_pass2_guard_count']}")
    print(f"C3D m_rmse (mm): {summary['metrics']['c3d_marker_rmse_inlier_mm']}")
    print(f"Limb err (deg):  {summary['metrics']['limb_dir_err_deg_all_amc_backed']}")
    print(f"EE ang vel raw->fin (deg/s): p50 {summary['metrics']['raw_max_ee_ang_vel_deg_s'].get('p50')}->{summary['metrics']['final_max_ee_ang_vel_deg_s'].get('p50')}, p95 {summary['metrics']['raw_max_ee_ang_vel_deg_s'].get('p95')}->{summary['metrics']['final_max_ee_ang_vel_deg_s'].get('p95')}")
    print(f"EE jerk raw->fin (m/s^3):    p50 {summary['metrics']['raw_max_ee_pos_jerk_m_s3'].get('p50')}->{summary['metrics']['final_max_ee_pos_jerk_m_s3'].get('p50')}, p95 {summary['metrics']['raw_max_ee_pos_jerk_m_s3'].get('p95')}->{summary['metrics']['final_max_ee_pos_jerk_m_s3'].get('p95')}")
    print(f"Subject 144 (n={s144_summary['n_clips']}): m_rmse={s144_summary['marker_rmse_inlier_mm']}")
    if missing_files or corrupt_files or replay_failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
