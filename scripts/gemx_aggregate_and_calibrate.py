#!/usr/bin/env python3
"""Aggregate GEM-X audit reports, calibrate subject-level Hips tilt bias, and run guarded reconversion.

Runs inside `cmu_soma/.venv` on `arch-cglab` (no GEM-X venv dependency).

Subcommands:
  - backfill-hips-tilt: recompute & store `hips_tilt_deg` in existing `*_compare.json` and audit JSON.
  - aggregate-all: merge all `outputs/gemx_allmpg*` compare JSONs, detect statistically consistent
    subject-level Hips tilt biases, propagate across exact duplicate subjects, and update config JSON.
  - guarded-reconvert: back up current .npz/.json, reconvert specified subjects with healthy GPU(s),
    apply strict per-clip acceptance gates, and atomically restore any clip that regresses.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def compute_hips_tilt_and_spine_pitch_deg(
    poses_77: np.ndarray,
    joint_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute yaw-invariant sagittal Hips forward tilt and Spine1+Spine2+Chest pitch (deg)."""
    jmap = {n: i for i, n in enumerate(joint_names)}
    R_h = Rotation.from_rotvec(poses_77[:, jmap["Hips"]].astype(np.float64)).as_matrix()
    hip_tilt = np.degrees(np.arctan2(-R_h[:, 1, 2], R_h[:, 1, 1]))
    R_sp = (
        Rotation.from_rotvec(poses_77[:, jmap["Spine1"]].astype(np.float64)).as_matrix()
        @ Rotation.from_rotvec(poses_77[:, jmap["Spine2"]].astype(np.float64)).as_matrix()
        @ Rotation.from_rotvec(poses_77[:, jmap["Chest"]].astype(np.float64)).as_matrix()
    )
    sp_pitch = np.degrees(np.arctan2(R_sp[:, 2, 1], R_sp[:, 1, 1]))
    return hip_tilt, sp_pitch


def _quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "p25": round(float(np.percentile(a, 25)), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p75": round(float(np.percentile(a, 75)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "max": round(float(a.max()), 2),
        "mean": round(float(a.mean()), 2),
    }


def evaluate_subject_hips_tilt(high_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate high-conf non-pure-C3D Hips tilt deltas per subject and test calibration criteria."""
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in high_rows:
        if r.get("soma_solver_mode") == "c3d_neural_pure":
            continue
        ht = r.get("comparison", {}).get("hips_tilt_deg")
        if not ht or int(ht.get("n", 0)) <= 0:
            continue
        sub = str(r["clip_id"]).split("_")[0]
        by_sub[sub].append(ht)

    out: dict[str, dict[str, Any]] = {}
    for sub, items in sorted(by_sub.items()):
        deltas = np.array([float(x["delta_med"]) for x in items], dtype=np.float64)
        somas = np.array([float(x["soma_med"]) for x in items], dtype=np.float64)
        gemxs = np.array([float(x["gemx_med"]) for x in items], dtype=np.float64)
        sp_somas = np.array([float(x["soma_spine_pitch_med"]) for x in items], dtype=np.float64)
        sp_gemxs = np.array([float(x["gemx_spine_pitch_med"]) for x in items], dtype=np.float64)
        med_d = float(np.median(deltas))
        q25 = float(np.percentile(deltas, 25))
        q75 = float(np.percentile(deltas, 75))
        iqr = q75 - q25
        sign_ref = 1.0 if med_d >= 0.0 else -1.0
        sign_agree = float(np.mean((deltas * sign_ref) > 0.0))
        sp_soma_med = float(np.median(sp_somas))
        meets = meets_calibration_criteria(
            n=len(items),
            median_delta_deg=med_d,
            iqr_deg=iqr,
            sign_agreement=sign_agree,
            soma_spine_pitch_med_deg=sp_soma_med,
        )
        out[sub] = {
            "n": int(len(items)),
            "median_delta_deg": round(med_d, 2),
            "q25_delta_deg": round(q25, 2),
            "q75_delta_deg": round(q75, 2),
            "iqr_deg": round(iqr, 2),
            "sign_agreement": round(sign_agree, 3),
            "soma_med_deg": round(float(np.median(somas)), 2),
            "gemx_med_deg": round(float(np.median(gemxs)), 2),
            "soma_spine_pitch_med_deg": round(sp_soma_med, 2),
            "gemx_spine_pitch_med_deg": round(float(np.median(sp_gemxs)), 2),
            "recommended_comp_deg": round(-med_d, 1),
            "meets_calibration_criteria": meets,
        }
    return out


def meets_calibration_criteria(
    *,
    n: int,
    median_delta_deg: float,
    iqr_deg: float,
    sign_agreement: float,
    soma_spine_pitch_med_deg: float,
) -> bool:
    """Strict statistical gate preventing single-clip or prone-swimming false positives."""
    return bool(
        n >= 3
        and abs(median_delta_deg) >= 10.0
        and iqr_deg <= 12.0
        and sign_agreement >= 0.80
        and abs(soma_spine_pitch_med_deg) >= 8.0
        and (median_delta_deg * soma_spine_pitch_med_deg < 0.0)
    )


def _assign_quality_tier_from_log(lg: dict[str, Any]) -> str:
    if lg.get("status") != "ok":
        return "excluded"
    m = lg.get("metrics", {})
    mode = lg.get("solver_mode", "")
    m_rmse = m.get("marker_rmse_inlier_mm")
    limb = m.get("limb_dir_err_deg")
    av = m.get("max_ee_ang_vel_deg_s") or 0.0
    jerk = m.get("max_ee_pos_jerk_m_s3") or 0.0
    hd = m.get("head_dot_up")
    if hd is None:
        hd = 1.0
    if mode in ("c3d_neural_hybrid", "c3d_neural_override", "c3d_neural_pure"):
        if m_rmse is not None and m_rmse <= 30.0 and av <= 950.0 and jerk <= 3500.0 and hd >= 0.0:
            return "gold"
        if m_rmse is not None and m_rmse <= 60.0 and jerk <= 6000.0:
            return "silver"
        return "bronze"
    if limb is not None and limb <= 5.0 and av <= 950.0 and jerk <= 3500.0 and hd >= 0.0:
        return "gold"
    if limb is not None and limb <= 12.0 and jerk <= 6000.0:
        return "silver"
    return "bronze"


def _tier_rank(tier: str) -> int:
    return {"gold": 3, "silver": 2, "bronze": 1, "excluded": 0}.get(tier, 0)


def _compute_clip_pose_stats(npz_path: Path) -> dict[str, float]:
    d = np.load(str(npz_path), allow_pickle=True)
    poses = d["poses"].astype(np.float64)
    jnames = [str(x) for x in d["joint_names"]]
    jmap = {n: i for i, n in enumerate(jnames)}
    ht, sp = compute_hips_tilt_and_spine_pitch_deg(poses, jnames)

    k_st = 0.0
    if poses.shape[0] >= 2:
        for jn in ("LeftShin", "RightShin"):
            if jn not in jmap:
                continue
            Rk = Rotation.from_rotvec(poses[:, jmap[jn]]).as_matrix()
            rel = np.einsum("fji,fjk->fik", Rk[:-1], Rk[1:])
            ang = np.degrees(np.arccos(np.clip((rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)))
            k_st = max(k_st, float(ang.max()))
    R1 = Rotation.from_rotvec(poses[:, jmap["Spine1"]]).as_matrix()
    R2 = Rotation.from_rotvec(poses[:, jmap["Spine2"]]).as_matrix()
    R3 = Rotation.from_rotvec(poses[:, jmap["Chest"]]).as_matrix()
    sy = float(np.abs(Rotation.from_matrix(R1 @ R2 @ R3).as_euler("yxz", degrees=True)[:, 0]).max())
    return {
        "hip_tilt_med_deg": round(float(np.median(ht)), 2),
        "sp_pitch_med_deg": round(float(np.median(sp)), 2),
        "max_knee_step_deg": round(k_st, 2),
        "max_spine_yaw_deg": round(sy, 2),
    }


def _build_audit_summary(rows: list[dict[str, Any]], errors: list[dict[str, Any]], n_requested: int) -> dict[str, Any]:
    tiers = {"high": 0, "medium": 0, "low": 0}
    for r in rows:
        t = r["comparison"].get("confidence_tier", "low")
        tiers[t] = tiers.get(t, 0) + 1
    high_rows = [r for r in rows if r["comparison"].get("confidence_tier") == "high"]

    def _collect(sub: list[dict[str, Any]], key: str) -> list[float]:
        vals: list[float] = []
        for r in sub:
            d = r["comparison"].get("invariant_metrics_deg", {}).get(key, {})
            if d.get("n", 0) > 0:
                vals.append(float(d["med_deg"]))
        return vals

    quantiles = {
        "limb_err_deg": _quantiles([float(r["comparison"]["mean_limb_err_deg"]) for r in high_rows]),
        "chest_up": _quantiles(_collect(high_rows, "chest_up")),
        "head_up": _quantiles(_collect(high_rows, "head_up")),
        "head_fwd": _quantiles(_collect(high_rows, "head_fwd")),
        "l_elbow_pole": _quantiles(_collect(high_rows, "l_elbow_pole")),
        "r_elbow_pole": _quantiles(_collect(high_rows, "r_elbow_pole")),
        "l_knee_pole": _quantiles(_collect(high_rows, "l_knee_pole")),
        "r_knee_pole": _quantiles(_collect(high_rows, "r_knee_pole")),
        "l_palm_normal": _quantiles(_collect(high_rows, "l_palm_normal")),
        "r_palm_normal": _quantiles(_collect(high_rows, "r_palm_normal")),
        "l_foot_sole": _quantiles(_collect(high_rows, "l_foot_sole")),
        "r_foot_sole": _quantiles(_collect(high_rows, "r_foot_sole")),
        "l_foot_fwd": _quantiles(_collect(high_rows, "l_foot_fwd")),
        "r_foot_fwd": _quantiles(_collect(high_rows, "r_foot_fwd")),
    }
    flagged = [
        {
            "clip_id": r["clip_id"],
            "proto_dir": r.get("_proto_dir", ""),
            "soma_mode": r.get("soma_solver_mode", ""),
            "flags": r["comparison"]["flags"],
            "limb_err": r["comparison"]["mean_limb_err_deg"],
            "head_fwd": r["comparison"]["invariant_metrics_deg"]["head_fwd"]["med_deg"],
            "l_palm": r["comparison"]["invariant_metrics_deg"]["l_palm_normal"]["med_deg"],
            "r_palm": r["comparison"]["invariant_metrics_deg"]["r_palm_normal"]["med_deg"],
            "l_foot_fwd": r["comparison"]["invariant_metrics_deg"]["l_foot_fwd"]["med_deg"],
            "r_foot_fwd": r["comparison"]["invariant_metrics_deg"]["r_foot_fwd"]["med_deg"],
            "l_foot_sole": r["comparison"]["invariant_metrics_deg"]["l_foot_sole"]["med_deg"],
            "r_foot_sole": r["comparison"]["invariant_metrics_deg"]["r_foot_sole"]["med_deg"],
            "l_elb_p": r["comparison"]["invariant_metrics_deg"]["l_elbow_pole"]["med_deg"],
            "r_elb_p": r["comparison"]["invariant_metrics_deg"]["r_elbow_pole"]["med_deg"],
            "l_kne_p": r["comparison"]["invariant_metrics_deg"]["l_knee_pole"]["med_deg"],
            "r_kne_p": r["comparison"]["invariant_metrics_deg"]["r_knee_pole"]["med_deg"],
            "obs": r.get("primary_observed_frac"),
            "kp": r.get("mean_kp2d_conf"),
            "stitched": r.get("stitched_track_ids", []),
            "pip": r["pip_detected"]["corner"] if r.get("pip_detected") else None,
        }
        for r in high_rows
        if r["comparison"].get("flags")
    ]
    flagged.sort(key=lambda x: (-len(x["flags"]), -x["limb_err"]))

    return {
        "n_clips_requested": n_requested,
        "n_completed": len(rows),
        "n_errors": len(errors),
        "confidence_tiers": tiers,
        "n_pip_detected": sum(1 for r in rows if r.get("pip_detected") is not None),
        "n_multi_track_simultaneous": sum(1 for r in rows if r.get("max_simultaneous_tracks", 0) > 1),
        "n_stitched_clips": sum(1 for r in rows if len(r.get("stitched_track_ids", [])) > 1),
        "high_conf_quantiles_deg": quantiles,
        "per_subject_hips_tilt": evaluate_subject_hips_tilt(high_rows),
        "flagged_high_conf": flagged,
        "errors": [{"clip_id": e.get("clip_id"), "error": e.get("error")} for e in errors],
    }


def cmd_backfill_hips_tilt(args: argparse.Namespace) -> int:
    gemx_dir = Path(args.gemx_dir)
    soma_root = Path(args.soma_root)
    compare_files = sorted(gemx_dir.glob("*_compare.json"))
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    n_updated = 0

    for cp in compare_files:
        rep = json.loads(cp.read_text(encoding="utf-8"))
        if "error" in rep or "error" in rep.get("comparison", {}):
            errors.append(rep)
            continue
        cid = rep["clip_id"]
        sub = cid.split("_")[0]
        cmp_d = rep["comparison"]
        if args.force or ("hips_tilt_deg" not in cmp_d):
            g_npz = gemx_dir / f"{cid}_gemx.npz"
            s_npz = soma_root / "motions" / sub / f"{cid}.npz"
            if g_npz.exists() and s_npz.exists():
                gd = np.load(str(g_npz), allow_pickle=True)
                sd = np.load(str(s_npz), allow_pickle=True)
                g_poses = gd["poses"].astype(np.float32)
                s_poses = sd["poses"].astype(np.float32)
                jnames = [str(x) for x in sd["joint_names"]]
                obs = gd["observed_primary"].astype(bool) if "observed_primary" in gd.files else np.ones((len(g_poses),), dtype=bool)
                alpha = float(cmp_d["alpha_60_per_30"])
                lag = int(cmp_d["lag_frames_60hz"])
                g_all = np.arange(len(g_poses))
                s_all = np.rint(lag + alpha * g_all).astype(np.int32)
                valid = (s_all >= 0) & (s_all < len(s_poses)) & obs
                g_v, s_v = g_all[valid], s_all[valid]
                if len(g_v) >= 5:
                    ht_g, sp_g = compute_hips_tilt_and_spine_pitch_deg(g_poses[g_v], jnames)
                    ht_s, sp_s = compute_hips_tilt_and_spine_pitch_deg(s_poses[s_v], jnames)
                    delta_ht = ht_s - ht_g
                    cmp_d["hips_tilt_deg"] = {
                        "soma_med": round(float(np.median(ht_s)), 2),
                        "gemx_med": round(float(np.median(ht_g)), 2),
                        "delta_med": round(float(np.median(delta_ht)), 2),
                        "delta_p25": round(float(np.percentile(delta_ht, 25)), 2),
                        "delta_p75": round(float(np.percentile(delta_ht, 75)), 2),
                        "soma_spine_pitch_med": round(float(np.median(sp_s)), 2),
                        "gemx_spine_pitch_med": round(float(np.median(sp_g)), 2),
                        "n": int(len(g_v)),
                    }
                    if "solver_mode" in sd.files:
                        rep["soma_solver_mode"] = str(sd["solver_mode"])
                    _atomic_write_json(cp, rep)
                    n_updated += 1
        rep["_proto_dir"] = str(gemx_dir)
        rows.append(rep)

    audit = _build_audit_summary(rows, errors, n_requested=len(compare_files))
    out_audit = gemx_dir / args.audit_name
    _atomic_write_json(out_audit, audit)
    print(
        f"[backfill] Updated {n_updated}/{len(compare_files)} compare files -> {out_audit} | "
        f"subjects={list(audit['per_subject_hips_tilt'].keys())}",
        flush=True,
    )
    if "05" in audit["per_subject_hips_tilt"]:
        print(f"  Subject 05 hips_tilt summary: {audit['per_subject_hips_tilt']['05']}", flush=True)
    return 0


def cmd_aggregate_all(args: argparse.Namespace) -> int:
    seen: dict[str, tuple[float, dict[str, Any]]] = {}
    errors: dict[str, tuple[float, dict[str, Any]]] = {}
    scanned_dirs: list[str] = []
    for d_str in args.gemx_dirs:
        d = Path(d_str)
        if not d.is_dir():
            continue
        scanned_dirs.append(str(d))
        for cp in sorted(d.glob("*_compare.json")):
            mt = cp.stat().st_mtime
            rep = json.loads(cp.read_text(encoding="utf-8"))
            cid = str(rep.get("clip_id") or cp.name.replace("_compare.json", ""))
            rep["_proto_dir"] = str(d)
            if "error" in rep or "error" in rep.get("comparison", {}):
                if cid not in seen and (cid not in errors or mt > errors[cid][0]):
                    errors[cid] = (mt, rep)
            else:
                if cid not in seen or mt > seen[cid][0]:
                    seen[cid] = (mt, rep)
                errors.pop(cid, None)

    rows = [v[1] for v in sorted(seen.values(), key=lambda x: x[1]["clip_id"])]
    err_list = [v[1] for v in sorted(errors.values(), key=lambda x: x[1].get("clip_id", ""))]
    audit = _build_audit_summary(rows, err_list, n_requested=len(rows) + len(err_list))
    audit["scanned_dirs"] = scanned_dirs

    # Update configs/subject_hips_tilt_deg.json with newly calibrated subjects + duplicate propagation
    cfg_path = Path(args.hips_tilt_json)
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    else:
        cfg = {
            "description": "Subject-level rigid Hips sagittal pitch compensation (deg around +X) for ASF skeletons with GEM-X-verified pelvis-frame pitch bias.",
            "subjects": {},
        }
    subjects_cfg: dict[str, Any] = cfg.setdefault("subjects", {})
    newly_calibrated: list[str] = []

    for sub, st in sorted(audit["per_subject_hips_tilt"].items()):
        if not st["meets_calibration_criteria"]:
            continue
        if (sub in subjects_cfg) and (not args.update_existing):
            continue
        subjects_cfg[sub] = {
            "hips_tilt_comp_deg": st["recommended_comp_deg"],
            "source": "gemx_full_audit",
            "n_high_conf": st["n"],
            "median_delta_deg": st["median_delta_deg"],
            "iqr_deg": st["iqr_deg"],
            "sign_agreement": st["sign_agreement"],
            "soma_spine_pitch_med_deg": st["soma_spine_pitch_med_deg"],
        }
        newly_calibrated.append(sub)

    # Exact duplicate-subject propagation via manifest.json duplicate_group_id (e.g., 83 <-> 122)
    manifest_p = Path(args.manifest)
    propagated: list[dict[str, str]] = []
    if manifest_p.exists() and subjects_cfg:
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        sub_groups: dict[str, set[str]] = defaultdict(set)
        sub_counts: dict[str, int] = defaultdict(int)
        group_to_subs: dict[str, set[str]] = defaultdict(set)
        for r in man.get("clips", []):
            if r.get("status") != "ok":
                continue
            s = str(r["subject"])
            sub_counts[s] += 1
            gid = r.get("duplicate_group_id")
            if gid:
                sub_groups[s].add(str(gid))
                group_to_subs[str(gid)].add(s)

        cal_subs = sorted(subjects_cfg.keys())
        for sub_b, total_b in sorted(sub_counts.items()):
            if sub_b in subjects_cfg or total_b == 0:
                continue
            gids_b = sub_groups.get(sub_b, set())
            if not gids_b:
                continue
            for sub_a in cal_subs:
                gids_a = sub_groups.get(sub_a, set())
                shared_clips = sum(
                    1
                    for r in man.get("clips", [])
                    if r.get("status") == "ok" and str(r["subject"]) == sub_b and str(r.get("duplicate_group_id") or "") in gids_a
                )
                frac = shared_clips / float(total_b)
                if frac >= 0.80:
                    base_entry = subjects_cfg[sub_a]
                    subjects_cfg[sub_b] = {
                        "hips_tilt_comp_deg": float(base_entry["hips_tilt_comp_deg"]),
                        "source": f"duplicate_of_{sub_a}",
                        "shared_frac": round(frac, 3),
                        "shared_clips": shared_clips,
                    }
                    newly_calibrated.append(sub_b)
                    propagated.append({"subject": sub_b, "from_subject": sub_a, "shared_frac": round(frac, 3)})
                    break

    audit["newly_calibrated_subjects"] = sorted(set(newly_calibrated))
    audit["duplicate_propagated_subjects"] = propagated
    audit["active_hips_tilt_subjects"] = sorted(subjects_cfg.keys())

    _atomic_write_json(cfg_path, cfg)
    out_p = Path(args.out_json)
    _atomic_write_json(out_p, audit)
    print(
        f"[aggregate-all] {audit['n_completed']} clips ({audit['n_errors']} errs) across {len(scanned_dirs)} dirs | "
        f"tiers={audit['confidence_tiers']} | flagged_high={len(audit['flagged_high_conf'])} | "
        f"new_calibrated={audit['newly_calibrated_subjects']} | propagated={propagated}",
        flush=True,
    )
    return 0


def cmd_guarded_reconvert(args: argparse.Namespace) -> int:
    from soma.io import load_soma_npz

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    release_root = Path(args.release_root)
    log_dir = Path(args.log_dir)
    subjects = {s.strip() for s in args.subjects if s.strip()}
    if not subjects:
        print("[guarded-reconvert] No subjects specified — nothing to do.", flush=True)
        return 0

    candidates: list[str] = []
    pre_stats: dict[str, dict[str, Any]] = {}
    for sub in sorted(subjects):
        for lp in sorted(log_dir.glob(f"{sub}_*.json")):
            if lp.name.startswith("_"):
                continue
            lg = json.loads(lp.read_text(encoding="utf-8"))
            if lg.get("status") != "ok":
                continue
            if lg.get("solver_mode") == "c3d_neural_pure":
                continue
            npz_rel = lg.get("npz_rel_path")
            if not npz_rel:
                continue
            npz_p = release_root / npz_rel
            if not npz_p.exists():
                continue
            m = lg.get("metrics", {})
            pstats = _compute_clip_pose_stats(npz_p)
            cid = lg["clip_id"]
            candidates.append(cid)
            pre_stats[cid] = {
                "subject": sub,
                "npz_rel_path": npz_rel,
                "solver_mode": lg.get("solver_mode", ""),
                "tier": _assign_quality_tier_from_log(lg),
                "rmse_mm": m.get("marker_rmse_inlier_mm"),
                "limb_deg": m.get("limb_dir_err_deg"),
                "jerk": float(m.get("max_ee_pos_jerk_m_s3") or 0.0),
                "ee_av": float(m.get("max_ee_ang_vel_deg_s") or 0.0),
                "head_dot_up": float(m.get("head_dot_up") if m.get("head_dot_up") is not None else 1.0),
                **pstats,
            }

    if not candidates:
        report = {"subjects": sorted(subjects), "n_candidates": 0, "n_accepted": 0, "n_restored": 0, "clips": []}
        _atomic_write_json(Path(args.report_json), report)
        print(f"[guarded-reconvert] No eligible non-pure-C3D clips for {sorted(subjects)}", flush=True)
        return 0

    ts = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = Path(args.backup_root) / f"reconvert_{ts}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for cid in candidates:
        st = pre_stats[cid]
        src_npz = release_root / st["npz_rel_path"]
        src_log = log_dir / f"{cid}.json"
        shutil.copy2(src_npz, backup_dir / f"{cid}.npz")
        shutil.copy2(src_log, backup_dir / f"{cid}.json")

    only_file = backup_dir / "clips.txt"
    only_file.write_text("\n".join(candidates) + "\n", encoding="utf-8")
    print(
        f"[guarded-reconvert] Backed up {len(candidates)} clip(s) for subjects {sorted(subjects)} -> {backup_dir}",
        flush=True,
    )

    conv_cmd = [
        sys.executable, str(SCRIPT_DIR / "convert_all_cmu_soma.py"),
        "--launch-multi-gpu",
        "--gpus", args.gpus,
        "--workers-per-gpu", str(args.workers_per_gpu),
        "--out-root", str(release_root),
        "--log-dir", str(log_dir),
        "--ckpt", args.ckpt,
        "--index-json", args.index_json,
        "--boot-audit", args.boot_audit,
        "--hips-tilt-json", args.hips_tilt_json,
        "--only-clips-file", str(only_file),
    ]
    proc = subprocess.run(conv_cmd)
    print(f"[guarded-reconvert] convert_all_cmu_soma.py exited with rc={proc.returncode}", flush=True)

    # Evaluate every clip strictly against backup
    accepted: list[str] = []
    restored: list[dict[str, Any]] = []
    clip_reports: list[dict[str, Any]] = []

    for cid in candidates:
        pre = pre_stats[cid]
        npz_p = release_root / pre["npz_rel_path"]
        log_p = log_dir / f"{cid}.json"
        bk_npz = backup_dir / f"{cid}.npz"
        bk_log = backup_dir / f"{cid}.json"

        reasons: list[str] = []
        post: dict[str, Any] = {}
        try:
            lg = json.loads(log_p.read_text(encoding="utf-8"))
            if lg.get("status") != "ok":
                reasons.append(f"status={lg.get('status')}")
            ld = load_soma_npz(npz_p)
            if not (np.isfinite(ld.poses).all() and np.isfinite(ld.transl).all() and np.isfinite(ld.scale_params).all()):
                reasons.append("non_finite_npz")
            m = lg.get("metrics", {})
            pstats = _compute_clip_pose_stats(npz_p)
            post = {
                "solver_mode": lg.get("solver_mode", ""),
                "tier": _assign_quality_tier_from_log(lg),
                "rmse_mm": m.get("marker_rmse_inlier_mm"),
                "limb_deg": m.get("limb_dir_err_deg"),
                "jerk": float(m.get("max_ee_pos_jerk_m_s3") or 0.0),
                "ee_av": float(m.get("max_ee_ang_vel_deg_s") or 0.0),
                "head_dot_up": float(m.get("head_dot_up") if m.get("head_dot_up") is not None else 1.0),
                "hips_tilt_comp_deg": m.get("hips_tilt_comp_deg", 0.0),
                **pstats,
            }
            if _tier_rank(post["tier"]) < _tier_rank(pre["tier"]):
                reasons.append(f"tier_downgrade({pre['tier']}->{post['tier']})")
            is_c3d = post["solver_mode"] in ("c3d_neural_hybrid", "c3d_neural_override", "c3d_neural_pure")
            if is_c3d:
                if pre["rmse_mm"] is not None and post["rmse_mm"] is not None and float(post["rmse_mm"]) > float(pre["rmse_mm"]) + 3.0:
                    reasons.append(f"rmse_regress({pre['rmse_mm']}->{post['rmse_mm']})")
            else:
                if pre["limb_deg"] is not None and post["limb_deg"] is not None and float(post["limb_deg"]) > float(pre["limb_deg"]) + 1.5:
                    reasons.append(f"limb_regress({pre['limb_deg']}->{post['limb_deg']})")
            if post["jerk"] > max(3500.0, pre["jerk"] + 500.0):
                reasons.append(f"jerk_regress({pre['jerk']:.0f}->{post['jerk']:.0f})")
            if post["ee_av"] > max(950.0, pre["ee_av"] + 100.0):
                reasons.append(f"ee_av_regress({pre['ee_av']:.0f}->{post['ee_av']:.0f})")
            if pre["head_dot_up"] >= 0.0 and post["head_dot_up"] < 0.0:
                reasons.append(f"head_flip({pre['head_dot_up']}->{post['head_dot_up']})")
            if post["max_knee_step_deg"] > 25.0:
                reasons.append(f"knee_step({post['max_knee_step_deg']:.1f}>25)")
            if post["max_spine_yaw_deg"] > 90.0:
                reasons.append(f"spine_yaw({post['max_spine_yaw_deg']:.1f}>90)")

            hip_improved = abs(post["hip_tilt_med_deg"]) < abs(pre["hip_tilt_med_deg"]) - 3.0
            sp_improved = (
                abs(post["sp_pitch_med_deg"]) < abs(pre["sp_pitch_med_deg"]) - 3.0
                and abs(post["hip_tilt_med_deg"]) <= max(12.0, abs(pre["hip_tilt_med_deg"]) + 1.0)
            )
            if not (hip_improved or sp_improved):
                reasons.append(
                    f"no_tilt_improvement(hip {pre['hip_tilt_med_deg']}->{post['hip_tilt_med_deg']}, "
                    f"sp {pre['sp_pitch_med_deg']}->{post['sp_pitch_med_deg']})"
                )
        except Exception as exc:
            reasons.append(f"verify_exc:{type(exc).__name__}:{exc}")

        if reasons:
            shutil.copy2(bk_npz, npz_p.with_name(npz_p.name + ".restore"))
            os.replace(npz_p.with_name(npz_p.name + ".restore"), npz_p)
            shutil.copy2(bk_log, log_p.with_name(log_p.name + ".restore"))
            os.replace(log_p.with_name(log_p.name + ".restore"), log_p)
            decision = "restored"
            restored.append({"clip_id": cid, "reasons": reasons})
        else:
            decision = "accepted"
            accepted.append(cid)

        clip_reports.append({
            "clip_id": cid,
            "subject": pre["subject"],
            "npz_rel_path": pre["npz_rel_path"],
            "decision": decision,
            "reasons": reasons,
            "before": pre,
            "after": post,
        })
        print(
            f"  [{decision:8s}] {cid} | hip {pre['hip_tilt_med_deg']:+6.1f}->{post.get('hip_tilt_med_deg', 0):+6.1f}° "
            f"| sp {pre['sp_pitch_med_deg']:+6.1f}->{post.get('sp_pitch_med_deg', 0):+6.1f}° "
            f"| rmse {pre['rmse_mm']}->{post.get('rmse_mm')} | jerk {pre['jerk']:.0f}->{post.get('jerk', 0):.0f} "
            f"{('reasons=' + str(reasons)) if reasons else ''}",
            flush=True,
        )

    report = {
        "subjects": sorted(subjects),
        "backup_dir": str(backup_dir),
        "n_candidates": len(candidates),
        "n_accepted": len(accepted),
        "n_restored": len(restored),
        "accepted_clips": accepted,
        "restored_clips": restored,
        "converter_rc": proc.returncode,
        "clips": clip_reports,
    }
    _atomic_write_json(Path(args.report_json), report)
    print(
        f"[guarded-reconvert] DONE: accepted={len(accepted)}/{len(candidates)}, restored={len(restored)} -> {args.report_json}",
        flush=True,
    )
    if proc.returncode != 0 and len(accepted) == 0:
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("backfill-hips-tilt")
    p_bf.add_argument("--gemx-dir", required=True)
    p_bf.add_argument("--soma-root", default="release")
    p_bf.add_argument("--audit-name", default="allmpg_0_audit.json")
    p_bf.add_argument("--force", action="store_true")
    p_bf.set_defaults(func=cmd_backfill_hips_tilt)

    p_ag = sub.add_parser("aggregate-all")
    p_ag.add_argument("--gemx-dirs", nargs="+", required=True)
    p_ag.add_argument("--manifest", default="release/manifest.json")
    p_ag.add_argument("--hips-tilt-json", default="configs/subject_hips_tilt_deg.json")
    p_ag.add_argument("--out-json", default="outputs/gemx_allmpg/full_gemx_audit.json")
    p_ag.add_argument("--update-existing", action="store_true")
    p_ag.set_defaults(func=cmd_aggregate_all)

    p_rc = sub.add_parser("guarded-reconvert")
    p_rc.add_argument("--subjects", nargs="+", required=True)
    p_rc.add_argument("--release-root", default="release")
    p_rc.add_argument("--log-dir", default="outputs/batch_logs_v5")
    p_rc.add_argument("--hips-tilt-json", default="configs/subject_hips_tilt_deg.json")
    p_rc.add_argument("--index-json", default="outputs/dataset_index.json")
    p_rc.add_argument("--boot-audit", default="outputs/bootstrap_audit.json")
    p_rc.add_argument("--ckpt", default="outputs/checkpoints/soma_damo_v5_best.pt")
    p_rc.add_argument("--backup-root", default="outputs/reconvert_backups")
    p_rc.add_argument("--report-json", required=True)
    p_rc.add_argument("--gpus", default="auto")
    p_rc.add_argument("--workers-per-gpu", type=int, default=1)
    p_rc.set_defaults(func=cmd_guarded_reconvert)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
