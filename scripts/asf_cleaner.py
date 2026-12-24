#!/usr/bin/env python3
"""Stage-1 CMU ASF/AMC cleaner, per-subject SOMA scale_params fitter, and bootstrap retargeter.

Fixes:
  1. Leading/trailing zero-frame root dropouts (returns exact source-frame trim bounds for C3D pairing).
  2. Mid-clip root teleports (<=8 frame cubic/linear repair + SLERP).
  3. 180-deg Vicon dual-branch ankle flips (`lfoot`/`rfoot`) via swing-twist unwrap (0.00 deg toe error).
  4. 180-deg wrist branch flips + Euler winding spins (`lwrist`/`rwrist`/`lhand`/`rhand`) via
     temporal unwrap + burst SLERP despiking + anatomical swing-twist tanh soft-clamping.
  5. Inverted head detection & 180-deg uprighting (`24_01`, `60_06`, `127_32`, `143_21`, `31_04`).
  6. General body joint single/short-burst spike SLERP repair.
  7. Per-subject ASF bone lengths fitted to SOMA's 12 body/foot scale_params (identity_coeffs=0).
  8. Exact 60 fps conversion respecting 60 Hz vs 120 Hz source_fps.
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmu_io import load_cmu_asf_amc, parse_asf_skeleton  # noqa: E402
from soma_fk import (  # noqa: E402
    SOMA_BODY_23,
    SOMA_BODY_23_PARENTS,
    SOMARestSpec,
    build_soma_rest_spec,
    mat_to_axis_angle_np,
)

# (SOMA_BODY_23 name, CMU joint name)
REPO_ROOT = Path(__file__).resolve().parent.parent

B23_TO_CMU: list[tuple[str, str]] = [
    ("Hips",          "root"),
    ("Spine1",        "lowerback"),
    ("Spine2",        "upperback"),
    ("Chest",         "thorax"),
    ("Neck1",         "lowerneck"),
    ("Neck2",         "upperneck"),
    ("Head",          "head"),
    ("LeftShoulder",  "lclavicle"),
    ("LeftArm",       "lhumerus"),
    ("LeftForeArm",   "lradius"),
    ("LeftHand",      "lhand"),
    ("RightShoulder", "rclavicle"),
    ("RightArm",      "rhumerus"),
    ("RightForeArm",  "rradius"),
    ("RightHand",     "rhand"),
    ("LeftLeg",       "lfemur"),
    ("LeftShin",      "ltibia"),
    ("LeftFoot",      "lfoot"),
    ("LeftToeBase",   "ltoes"),
    ("RightLeg",      "rfemur"),
    ("RightShin",     "rtibia"),
    ("RightFoot",     "rfoot"),
    ("RightToeBase",  "rtoes"),
]

# ---------------------------------------------------------------------------
# Rotation / Swing-Twist / Despiking Helpers (NumPy)
# ---------------------------------------------------------------------------

def unit_np(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > eps, v / np.maximum(n, eps), 0.0)


def min_rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    u = unit_np(a)
    v = unit_np(b)
    if np.linalg.norm(u) < 1e-6 or np.linalg.norm(v) < 1e-6:
        return np.eye(3, dtype=np.float64)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = unit_np(np.cross(u, ortho))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
        return np.eye(3) + 2.0 * (K @ K)
    c = np.cross(u, v)
    s = float(np.linalg.norm(c))
    K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]], dtype=np.float64)
    return np.eye(3) + K + (K @ K) * ((1.0 - dot) / max(s * s, 1e-12))


def rot_angle_deg(R: np.ndarray) -> np.ndarray:
    tr = np.clip((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(tr))


def step_angles_deg(R: np.ndarray) -> np.ndarray:
    if R.shape[0] < 2:
        return np.zeros((0,), dtype=np.float64)
    rel = np.einsum("fji,fjk->fik", R[:-1], R[1:])
    return rot_angle_deg(rel)


def rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def soft_clamp(x: np.ndarray, lo: float, hi: float, margin_frac: float = 0.20) -> np.ndarray:
    """Smooth C1 tanh soft clamp strictly staying inside [lo, hi]."""
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    lin = half * (1.0 - margin_frac)
    margin = half * margin_frac
    d = x - center
    ad = np.abs(d)
    if margin <= 1e-9:
        return np.clip(x, lo, hi)
    clamped = np.where(ad <= lin, d, np.sign(d) * (lin + margin * np.tanh((ad - lin) / margin)))
    return center + clamped


def swing_twist_decompose(R_batch: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose R = R_swing @ R_twist(phi) around unit axis.
    Returns (R_swing (F,3,3), phi_rad (F,) in [-pi, pi], swing_rotvec (F,3)).
    """
    u = unit_np(axis)
    F = R_batch.shape[0]
    q_xyzw = Rotation.from_matrix(R_batch).as_quat()  # (F, 4)
    # Enforce temporal sign continuity for smooth phi
    for i in range(1, F):
        if np.dot(q_xyzw[i], q_xyzw[i - 1]) < 0.0:
            q_xyzw[i] = -q_xyzw[i]
    xyz = q_xyzw[:, :3]
    w = q_xyzw[:, 3]
    proj = xyz @ u
    # R_twist quaternion: (proj * u, w) normalized
    tw_xyz = proj[:, None] * u[None, :]
    tw_w = w.copy()
    tw_n = np.sqrt(np.sum(tw_xyz ** 2, axis=-1) + tw_w ** 2)
    deg = tw_n < 1e-8
    tw_xyz[deg] = 0.0
    tw_w[deg] = 1.0
    tw_n[deg] = 1.0
    tw_xyz /= tw_n[:, None]
    tw_w /= tw_n
    phi = 2.0 * np.arctan2(tw_xyz @ u, tw_w)
    # Normalize phi to [-pi, pi]
    phi = (phi + math.pi) % (2.0 * math.pi) - math.pi
    R_twist = Rotation.from_rotvec(phi[:, None] * u[None, :]).as_matrix()
    R_swing = np.einsum("fij,fkj->fik", R_batch, R_twist)  # R @ R_twist^T
    swing_rv = Rotation.from_matrix(R_swing).as_rotvec()
    return R_swing, phi, swing_rv


def slerp_repair_runs(R: np.ndarray, bad_mask: np.ndarray, max_gap: int = 30) -> tuple[np.ndarray, int]:
    """Geodesic SLERP repair of bad frame runs flanked by clean frames."""
    F = R.shape[0]
    out = R.copy()
    bad = bad_mask.copy().astype(bool)
    n_repaired = 0
    i = 0
    while i < F:
        if not bad[i]:
            i += 1
            continue
        j = i
        while j < F and bad[j]:
            j += 1
        gap = j - i
        if gap <= max_gap:
            if i > 0 and j < F:
                s = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([out[i - 1], out[j]], axis=0)))
                ts = np.linspace(0.0, 1.0, gap + 2)[1:-1]
                out[i:j] = s(ts).as_matrix()
                n_repaired += gap
            elif i == 0 and j < F:
                out[i:j] = out[j]
                n_repaired += gap
            elif j == F and i > 0:
                out[i:j] = out[i - 1]
                n_repaired += gap
        i = j
    return out, n_repaired


def detect_rot_spikes(
    R: np.ndarray,
    fps: float,
    hard_step_deg_120: float = 15.0,
    mad_mult: float = 5.0,
    max_burst: int = 25,
) -> np.ndarray:
    """Detect abrupt rotation spikes and short glitch bursts (returns boolean mask (F,))."""
    F = R.shape[0]
    bad = np.zeros(F, dtype=bool)
    if F < 5:
        return bad
    scale = 120.0 / max(fps, 1.0)
    hard_thr = hard_step_deg_120 * scale
    steps = step_angles_deg(R)
    med = float(np.median(steps))
    mad = float(np.median(np.abs(steps - med))) * 1.4826
    thr = max(hard_thr, med + mad_mult * max(mad, 0.5 * scale))
    jump = steps > thr
    if not np.any(jump):
        return bad

    # Group consecutive or near-consecutive jumps (within 6 frames) into bad burst runs
    jump_idx = np.where(jump)[0]
    groups: list[tuple[int, int]] = []
    gs = int(jump_idx[0])
    ge = gs
    for idx in jump_idx[1:]:
        if idx - ge <= 6:
            ge = int(idx)
        else:
            groups.append((gs, ge))
            gs = ge = int(idx)
    groups.append((gs, ge))

    for gs, ge in groups:
        # Compare pose right before gs vs right after ge+1: if it's a brief excursion, mask [gs+1..ge]
        lo = max(0, gs)
        hi = min(F - 1, ge + 1)
        if hi - lo <= max_burst and (lo > 0 or hi < F - 1):
            bad[lo + 1 : hi] = True
            # If single-frame spike (e.g. jump at gs and gs+1), hi == gs+2 -> lo+1=gs+1 masked!
            if hi == lo + 1:
                # Single step discontinuity (e.g. branch jump not yet unwrapped): flag local transition pair
                bad[min(F - 1, lo + 1)] = True
    return bad


def despike_and_unwrap_1d(vals: np.ndarray, period: float = 180.0, jump_thr: float = 100.0) -> tuple[np.ndarray, int]:
    """Unwrap 1D angular series across branch jumps of `period` degrees (180 or 360)."""
    out = vals.copy().astype(np.float64)
    n_flips = 0
    for i in range(1, len(out)):
        diff = out[i] - out[i - 1]
        if abs(diff) > jump_thr:
            k = round(diff / period)
            if k != 0:
                out[i] -= k * period
                n_flips += 1
    return out, n_flips


# ---------------------------------------------------------------------------
# Per-Subject SOMA scale_params Fitting from ASF
# ---------------------------------------------------------------------------

def fit_subject_scale_params(asf_path: str | Path, spec: SOMARestSpec) -> tuple[np.ndarray, dict[str, float]]:
    """Fit subject ASF bone lengths to SOMA's 12 body/foot scale_params (identity_coeffs=0)."""
    skel = parse_asf_skeleton(asf_path)
    lens = skel.asf_lens_m
    wp = spec.body23_rest_world_m.numpy()
    bmap = {n: i for i, n in enumerate(SOMA_BODY_23)}

    def seg_len(a: str, b: str) -> float:
        return float(np.linalg.norm(wp[bmap[b]] - wp[bmap[a]]))

    raw_ratios: dict[str, float] = {
        "LeftForeArm":  lens.get("lhumerus", 0.273) / seg_len("LeftArm", "LeftForeArm"),
        "RightForeArm": lens.get("rhumerus", 0.274) / seg_len("RightArm", "RightForeArm"),
        "LeftHand":     (lens.get("lradius", 0.19) + lens.get("lwrist", 0.06)) / seg_len("LeftForeArm", "LeftHand"),
        "RightHand":    (lens.get("rradius", 0.19) + lens.get("rwrist", 0.06)) / seg_len("RightForeArm", "RightHand"),
        "LeftShin":     lens.get("lfemur", 0.408) / seg_len("LeftLeg", "LeftShin"),
        "RightShin":    lens.get("rfemur", 0.408) / seg_len("RightLeg", "RightShin"),
        "LeftFoot":     lens.get("ltibia", 0.395) / seg_len("LeftShin", "LeftFoot"),
        "RightFoot":    lens.get("rtibia", 0.395) / seg_len("RightShin", "RightFoot"),
        "LeftToeBase":  lens.get("lfoot", 0.135) / seg_len("LeftFoot", "LeftToeBase"),
        "RightToeBase": lens.get("rfoot", 0.135) / seg_len("RightFoot", "RightToeBase"),
    }

    # Shoulder lateral span for LeftArm / RightArm scale (controls shoulder width!)
    lclav_dx = abs(float(skel.offsets_m[skel.joint_index["lhumerus"]][0])) if "lhumerus" in skel.joint_index else 0.164
    rclav_dx = abs(float(skel.offsets_m[skel.joint_index["rhumerus"]][0])) if "rhumerus" in skel.joint_index else 0.164
    soma_larm_dx = abs(float(wp[bmap["LeftArm"], 0] - wp[bmap["LeftShoulder"], 0]))
    soma_rarm_dx = abs(float(wp[bmap["RightArm"], 0] - wp[bmap["RightShoulder"], 0]))
    soma_lsh_dx = abs(float(wp[bmap["LeftShoulder"], 0]))
    soma_rsh_dx = abs(float(wp[bmap["RightShoulder"], 0]))
    raw_ratios["LeftArm"] = max(0.5, (lclav_dx - soma_lsh_dx) / max(soma_larm_dx, 1e-4))
    raw_ratios["RightArm"] = max(0.5, (rclav_dx - soma_rsh_dx) / max(soma_rarm_dx, 1e-4))

    # L/R asymmetry guard (>8% -> blend 50% toward L/R mean)
    for ln, rn in [
        ("LeftArm", "RightArm"),
        ("LeftForeArm", "RightForeArm"),
        ("LeftHand", "RightHand"),
        ("LeftShin", "RightShin"),
        ("LeftFoot", "RightFoot"),
        ("LeftToeBase", "RightToeBase"),
    ]:
        lv, rv = raw_ratios[ln], raw_ratios[rn]
        if abs(lv - rv) / max(lv, rv, 1e-6) > 0.08:
            m = 0.5 * (lv + rv)
            raw_ratios[ln] = 0.5 * lv + 0.5 * m
            raw_ratios[rn] = 0.5 * rv + 0.5 * m

    sp = np.ones((len(spec.scale_param_names),), dtype=np.float32)
    sp_map = {n: i for i, n in enumerate(spec.scale_param_names)}
    fitted: dict[str, float] = {}
    for k, v in raw_ratios.items():
        if k in ("LeftArm", "RightArm"):
            vc = float(np.clip(v, 0.85, 1.20))
        else:
            vc = float(np.clip(v, 0.75, 1.35))
        sp[sp_map[k]] = vc
        fitted[k] = round(vc, 4)

    return sp, fitted


# ---------------------------------------------------------------------------
# Full Surgical Cleaning & Bootstrap Retargeting (Single Clip)
# ---------------------------------------------------------------------------

def repair_pelvis_flips(
    rg_tp: dict[str, np.ndarray],
    source_fps: float,
) -> tuple[np.ndarray, int]:
    """Repair corrupted AMC root/pelvis flips & extreme spine twists while preserving thorax and limb world orientations.

    Targets clips where `root` jumps abruptly while `thorax` stays smooth (e.g., 05_16 LFWT<->RFWT swap,
    122_68/83_68 RBWT jump, 60_08 mid-clip root flip). Zero false positives on natural torso twists
    (13_31, 54_14) where `root` moves smoothly.
    """
    F = rg_tp["root"].shape[0]
    pel_zero = np.zeros(F, dtype=bool)
    if F < 4:
        return pel_zero, 0

    R_rt = np.einsum("fji,fjk->fik", rg_tp["root"], rg_tp["thorax"])
    ang_rt = rot_angle_deg(R_rt)
    q_rt = Rotation.from_matrix(R_rt).as_quat()  # xyzw
    yaw_rt = np.abs((np.degrees(2.0 * np.arctan2(q_rt[:, 1], q_rt[:, 3])) + 180.0) % 360.0 - 180.0)
    root_steps = step_angles_deg(rg_tp["root"])
    thx_steps = step_angles_deg(rg_tp["thorax"])
    scale = 120.0 / max(source_fps, 1.0)

    has_jump = bool(np.any((root_steps > 25.0 * scale) & (thx_steps < 15.0 * scale)))
    has_twist = bool(
        float(root_steps.max()) > 20.0 * scale
        and (float(ang_rt.max()) > 115.0 or float(yaw_rt.max()) > 95.0)
    )
    if not (has_jump or has_twist):
        return pel_zero, 0

    pel_bad = (ang_rt > 95.0) | (yaw_rt > 85.0)
    j_idx = np.where((root_steps > 25.0 * scale) & (thx_steps < 15.0 * scale))[0]
    for jf in j_idx.tolist():
        pel_bad[jf] = True
        if jf + 1 < F:
            pel_bad[jf + 1] = True

    if not np.any(pel_bad):
        return pel_zero, 0

    # Expand each contiguous seed run backward/forward to absorb entry/exit ramps
    max_exp = max(4, int(round(0.4 * source_fps)))
    bad_idx = np.where(pel_bad)[0]
    runs: list[tuple[int, int]] = []
    rs = re = int(bad_idx[0])
    for bi in bad_idx[1:].tolist():
        if bi <= re + 1:
            re = bi
        else:
            runs.append((rs, re))
            rs = re = bi
    runs.append((rs, re))

    exp_bad = pel_bad.copy()
    for rs, re in runs:
        # Expand backward
        for step_k in range(1, max_exp + 1):
            k = rs - step_k
            if k < 0:
                break
            st_k = float(root_steps[k]) if k < len(root_steps) else 0.0
            if ang_rt[k] > 48.0 or yaw_rt[k] > 48.0 or st_k > 12.0 * scale:
                exp_bad[k] = True
            else:
                break
        # Expand forward
        for step_k in range(1, max_exp + 1):
            k = re + step_k
            if k >= F:
                break
            st_k = float(root_steps[k - 1]) if k - 1 < len(root_steps) else 0.0
            if ang_rt[k] > 48.0 or yaw_rt[k] > 48.0 or st_k > 12.0 * scale:
                exp_bad[k] = True
            else:
                break

    # Merge runs separated by <= 0.30s
    merge_gap = max(4, int(round(0.30 * source_fps)))
    ex_idx = np.where(exp_bad)[0]
    merged: list[tuple[int, int]] = []
    ms = me = int(ex_idx[0])
    for bi in ex_idx[1:].tolist():
        if bi - me <= merge_gap:
            me = bi
        else:
            merged.append((ms, me + 1))  # exclusive end
            ms = me = bi
    merged.append((ms, me + 1))
    pel_final = np.zeros(F, dtype=bool)
    for i, j in merged:
        pel_final[i:j] = True

    if pel_final.all() or (~pel_final).sum() < 2:
        return pel_zero, 0

    max_slerp_gap = int(round(2.0 * source_fps))
    for i, j in merged:
        if i > 0 and j < F and (j - i) <= max_slerp_gap:
            s = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([rg_tp["root"][i - 1], rg_tp["root"][j]], axis=0)))
            ts = np.linspace(0.0, 1.0, (j - i) + 2)[1:-1]
            rg_tp["root"][i:j] = s(ts).as_matrix()
        else:
            anchor = (i - 1) if i > 0 else j
            R_off = rg_tp["thorax"][anchor].T @ rg_tp["root"][anchor]
            off_ang = float(rot_angle_deg(R_off))
            if off_ang > 35.0:
                s_off = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([np.eye(3), R_off], axis=0)))
                R_off = s_off([35.0 / off_ang]).as_matrix()[0]
            rg_tp["root"][i:j] = np.einsum("fij,jk->fik", rg_tp["thorax"][i:j], R_off)

    # Redistribute Spine1 (lowerback) & Spine2 (upperback) ONLY; preserve thorax, lfemur, rfemur world rotations!
    for k in np.where(pel_final)[0].tolist():
        s_sp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([rg_tp["root"][k], rg_tp["thorax"][k]], axis=0)))
        rg_tp["lowerback"][k] = s_sp([0.33]).as_matrix()[0]
        rg_tp["upperback"][k] = s_sp([0.67]).as_matrix()[0]

    return pel_final, int(np.sum(pel_final))


def repair_proximal_limb_flips(
    rg_tp: dict[str, np.ndarray],
    source_fps: float,
) -> tuple[np.ndarray, int]:
    """Repair >120 deg Vicon dual-branch flips and long bursts on femur/humerus joints.

    Step 0 performs exact 0.00 mm Vicon dual-branch knee conjugation on `kfl < -55 deg`
    (leaving feet/toes world orientations untouched). Step 1 uses tightened stateless
    anatomical-neutral axial unwrapping so deep-flexion poses (55_24 M-sit, 111_12 kneel)
    are never false-flipped. Preserves child local rotations during Step 2 burst SLERP.
    Returns `(limb_glitch_mask (F, 4) bool [L_leg, R_leg, L_arm, R_arm], n_flips)`.
    """
    F = rg_tp["root"].shape[0]
    mask_out = np.zeros((F, 4), dtype=bool)
    n_flips = 0
    scale = 120.0 / max(source_fps, 1.0)
    max_burst = int(round(1.6 * source_fps))  # catches 05_05 (0.5s) & 111_39 multi-bursts

    # 0) Exact 0.00 mm Vicon dual-branch knee conjugation (guarded against Subject 79 standing hyperextension)
    D_y = np.diag([-1.0, 1.0, -1.0])
    for c_fem, c_tib in (("lfemur", "ltibia"), ("rfemur", "rtibia")):
        if c_fem not in rg_tp or c_tib not in rg_tp:
            continue
        R_loc_tib = np.einsum("fji,fjk->fik", rg_tp[c_fem], rg_tp[c_tib])
        v = -R_loc_tib[:, :, 1]
        kfl_deg = np.degrees(np.arctan2(-v[:, 2], -v[:, 1]))
        if float(np.median(kfl_deg)) > -5.0:
            neg = kfl_deg < -55.0
            if np.any(neg):
                rg_tp[c_fem][neg] = rg_tp[c_fem][neg] @ D_y
                rg_tp[c_tib][neg] = rg_tp[c_tib][neg] @ D_y
                n_flips += int(np.sum(neg))

    specs: list[tuple[int, str, str, np.ndarray, list[tuple[str, str]]]] = [
        (0, "root",      "lfemur",   np.array([0.0, -1.0, 0.0]), [("lfemur", "ltibia"), ("ltibia", "lfoot"), ("lfoot", "ltoes")]),
        (1, "root",      "rfemur",   np.array([0.0, -1.0, 0.0]), [("rfemur", "rtibia"), ("rtibia", "rfoot"), ("rfoot", "rtoes")]),
        (2, "lclavicle", "lhumerus", np.array([1.0,  0.0, 0.0]), [("lhumerus", "lradius"), ("lradius", "lwrist"), ("lwrist", "lhand")]),
        (3, "rclavicle", "rhumerus", np.array([-1.0, 0.0, 0.0]), [("rhumerus", "rradius"), ("rradius", "rwrist"), ("rwrist", "rhand")]),
    ]

    for mi, c_par, c_ch, axis, chain in specs:
        # Preserve downstream local rotations before modifying parent limb
        saved_locs = [
            (p_n, c_n, np.einsum("fji,fjk->fik", rg_tp[p_n], rg_tp[c_n]))
            for p_n, c_n in chain
        ]
        R_loc = np.einsum("fji,fjk->fik", rg_tp[c_par], rg_tp[c_ch])
        raw_steps = step_angles_deg(R_loc)
        # Fast exit if limb has zero large jumps
        if raw_steps.size == 0 or float(raw_steps.max()) < min(45.0 * scale, 100.0):
            # Still check single-frame swing-twist 180-deg axial flip
            _, phi_chk, _ = swing_twist_decompose(R_loc, axis)
            dphi = np.abs(np.diff(np.degrees(phi_chk))) if F >= 2 else np.zeros((0,))
            if dphi.size == 0 or float(dphi.max()) < 105.0:
                continue

        # 1) Tightened stateless anatomical-neutral 180-deg axial unwrap
        #    (prevents false flips on deep-flexion poses like 55_24 M-sit, 111_12 kneel, & 111_21 roll-over!)
        R_sw, phi, sw_rv = swing_twist_decompose(R_loc, axis)
        phi_deg = np.degrees(phi)
        sw_deg = np.degrees(np.linalg.norm(sw_rv, axis=-1))
        if mi in (0, 1):
            c_tib = "ltibia" if mi == 0 else "rtibia"
            R_loc_tib = np.einsum("fji,fjk->fik", rg_tp[c_ch], rg_tp[c_tib])
            v_k = -R_loc_tib[:, :, 1]
            kfl_deg = np.degrees(np.arctan2(-v_k[:, 2], -v_k[:, 1]))
            # Gate leg axial flip strictly to nearly-straight knees (avoids flipping shin backwards by 120 deg!)
            low_sw = (sw_deg < 75.0) & (np.abs(kfl_deg) < 15.0)
            phi_lim = 135.0
        else:
            c_rad = "lradius" if mi == 2 else "rradius"
            R_loc_rad = np.einsum("fji,fjk->fik", rg_tp[c_ch], rg_tp[c_rad])
            a_e = np.array([1.0 if mi == 2 else -1.0, 0.0, 0.0])
            f_e = np.array([0.0, 0.5, 0.8660254037844386])
            v_e = np.einsum("fij,j->fi", R_loc_rad, a_e)
            efl_deg = np.degrees(np.arctan2(v_e @ f_e, v_e @ a_e))
            # Gate arm axial flip strictly to nearly-straight elbows (avoids flipping bent forearm 180 deg backwards!)
            low_sw = (sw_deg < 80.0) & (np.abs(efl_deg) < 15.0)
            phi_lim = 140.0
        flip_ax = low_sw & (np.abs(phi_deg) > phi_lim)
        did_ax_shift = False
        if np.any(flip_ax):
            phi_deg = np.where(flip_ax, phi_deg - np.sign(phi_deg) * 180.0, phi_deg)
            n_flips += int(np.sum(flip_ax))
            mask_out[:, mi] |= flip_ax
            did_ax_shift = True
        if np.any(low_sw) and float(low_sw.mean()) >= 0.20:
            med_phi = float(np.median(phi_deg[low_sw]))
            if abs(med_phi) > 135.0:
                shift = round(med_phi / 180.0) * 180.0
                phi_deg = phi_deg - shift
                n_flips += int(F)
                mask_out[:, mi] |= True
                did_ax_shift = True
        if did_ax_shift:
            R_tw = Rotation.from_rotvec(np.radians(phi_deg)[:, None] * axis[None, :]).as_matrix()
            R_loc = np.einsum("fij,fjk->fik", R_sw, R_tw)

        # 2) Detect large direction/orientation jump bursts (up to 1.6s) and SLERP-repair
        steps = step_angles_deg(R_loc)
        med_s = float(np.median(steps))
        mad_s = float(np.median(np.abs(steps - med_s))) * 1.4826
        jump_thr = min(max(24.0 * scale, med_s + 6.0 * max(mad_s, 1.5 * scale)), 38.0 * scale)
        bad_raw = steps > jump_thr
        if np.any(bad_raw):
            # Group jumps separated by <= 0.25s (merges 88_02 f=3207 triple flip into one smooth SLERP)
            sep = max(8, int(round(0.25 * source_fps)))
            j_idx = np.where(bad_raw)[0]
            bad_f = np.zeros(F, dtype=bool)
            gs = ge = int(j_idx[0])
            groups: list[tuple[int, int]] = []
            for idx_i in j_idx[1:]:
                if int(idx_i) - ge <= sep:
                    ge = int(idx_i)
                else:
                    groups.append((gs, ge))
                    gs = ge = int(idx_i)
            groups.append((gs, ge))
            for gs, ge in groups:
                lo = max(0, gs)
                hi = min(F - 1, ge + 1)
                if hi - lo <= max_burst and (lo > 0 or hi < F - 1):
                    bad_f[lo : hi + 1] = True
                elif hi - lo == 1:
                    bad_f[min(F - 1, lo + 1)] = True
            # Never mask both endpoints if they sit at boundary with a huge run
            if bad_f.any() and (~bad_f).sum() >= 2:
                # Re-expand slightly so flanking clean frames are truly outside the glitch
                R_rep, nr = slerp_repair_runs(R_loc, bad_f, max_gap=max_burst)
                if nr > 0:
                    R_loc = R_rep
                    mask_out[:, mi] |= bad_f
                    n_flips += nr

        # Rebuild repaired parent + preserved downstream child world rotations
        rg_tp[c_ch] = np.einsum("fij,fjk->fik", rg_tp[c_par], R_loc)
        for p_n, c_n, R_saved in saved_locs:
            rg_tp[c_n] = np.einsum("fij,fjk->fik", rg_tp[p_n], R_saved)

    return mask_out, n_flips


def _measure_ee_metrics(gp: np.ndarray, lr_b23: np.ndarray, fps: float) -> dict[str, float]:
    """Compute max end-effector angular velocity (deg/s) and 3D position jerk (m/s^3)."""
    ee_b23 = [10, 14, 17, 21]  # LeftHand, RightHand, LeftFoot, RightFoot
    dt = 1.0 / max(fps, 1.0)
    if lr_b23.shape[0] >= 2:
        max_av = max(float(step_angles_deg(lr_b23[:, j]).max()) / dt for j in ee_b23)
    else:
        max_av = 0.0
    if gp.shape[0] >= 4:
        j3 = np.linalg.norm(np.diff(gp, n=3, axis=0), axis=-1) / (dt ** 3)
        max_jerk = float(j3.max())
        p995_jerk = float(np.percentile(j3, 99.5))
    else:
        max_jerk, p995_jerk = 0.0, 0.0
    return {
        "max_ee_ang_vel_deg_s": round(max_av, 1),
        "max_ee_pos_jerk_m_s3": round(max_jerk, 2),
        "p995_ee_pos_jerk_m_s3": round(p995_jerk, 2),
    }


def clean_and_bootstrap_cmu_clip(
    asf_path: str | Path,
    amc_path: str | Path,
    source_fps: float,
    spec: SOMARestSpec,
    target_fps: float = 60.0,
) -> dict[str, Any]:
    """Clean one CMU ASF/AMC clip and produce 60 fps SOMA Body-23 bootstrap initialization + QA."""
    cmu = load_cmu_asf_amc(asf_path, amc_path)
    idx = cmu["idx"]
    gp_raw = cmu["global_positions"]  # (F_src, 31, 3)
    gr_raw = cmu["global_rotations"]  # (F_src, 31, 3, 3)
    lr_raw = cmu["local_rotations"]   # (F_src, 31, 3, 3)
    asf_dirs = cmu["asf_dirs"]
    asf_lens = cmu["asf_lens"]
    F_src = gp_raw.shape[0]

    # Measure raw metrics for before/after comparison
    dt_src = 1.0 / max(source_fps, 1.0)
    raw_ee_ids = [idx[j] for j in ("lwrist", "rwrist", "lhand", "rhand", "lfoot", "rfoot") if j in idx]
    raw_max_av = 0.0
    if F_src >= 2:
        raw_max_av = max(float(step_angles_deg(lr_raw[:, j]).max()) / dt_src for j in raw_ee_ids)
    raw_ee_pos_ids = [idx[j] for j in ("lwrist", "rwrist", "lfoot", "rfoot") if j in idx]
    raw_max_jerk = 0.0
    if F_src >= 4:
        raw_max_jerk = float(np.linalg.norm(np.diff(gp_raw[:, raw_ee_pos_ids], n=3, axis=0), axis=-1).max() / (dt_src ** 3))

    if F_src < 6:
        return {
            "status": "excluded",
            "reason": f"too_short ({F_src} frames)",
            "F_src": F_src,
            "trim_start": 0,
            "trim_end": F_src,
        }

    # --- Step A: Trim leading/trailing zero-frame root dropouts ---
    root_p = gp_raw[:, idx["root"]]
    root_norm = np.linalg.norm(root_p, axis=-1)
    root_dp = np.linalg.norm(np.diff(root_p, axis=0), axis=-1)
    trim_start = 0
    trim_end = F_src
    # Leading zero block followed by jump > 0.15 m/frame
    k = 0
    while k < F_src - 1 and root_norm[k] < 1e-4:
        k += 1
    if 0 < k < F_src - 1 and root_dp[k - 1] > 0.15:
        trim_start = k
    # Also catch single frame-0 teleport (e.g. 07_12: frame 0 at origin then 2.42m jump)
    elif trim_start == 0 and F_src > 4 and root_dp[0] > 0.25:
        trim_start = 1

    # Trailing zero block preceded by jump > 0.15 m/frame
    k_end = F_src - 1
    while k_end > trim_start + 1 and root_norm[k_end] < 1e-4:
        k_end -= 1
    if k_end < F_src - 1 and root_dp[k_end] > 0.15:
        trim_end = k_end + 1
    elif trim_end - trim_start > 4 and root_dp[trim_end - 2] > 0.25:
        trim_end -= 1

    if trim_end - trim_start < 6:
        return {
            "status": "excluded",
            "reason": f"too_short_after_trim ({trim_end - trim_start} frames)",
            "F_src": F_src,
            "trim_start": trim_start,
            "trim_end": trim_end,
        }

    gp = gp_raw[trim_start:trim_end].copy()
    gr = gr_raw[trim_start:trim_end].copy()
    F = gp.shape[0]

    # Mid-clip root teleport repair (<= 8 frames)
    dp_mid = np.linalg.norm(np.diff(gp[:, idx["root"]], axis=0), axis=-1)
    n_teleports_repaired = 0
    n_teleports_unrepaired = 0
    if np.any(dp_mid > 0.25):
        jump_frames = np.where(dp_mid > 0.25)[0]
        # Treat jump spikes as bad runs
        bad_r = np.zeros(F, dtype=bool)
        for jf in jump_frames:
            if jf + 1 < F and (jf == 0 or dp_mid[jf - 1] > 0.15 or (jf + 1 < F - 1 and dp_mid[jf + 1] > 0.25)):
                bad_r[jf + 1] = True
            else:
                n_teleports_unrepaired += 1
        # Interpolate root_pos linear/cubic across bad_r runs <= 8 frames
        i = 0
        while i < F:
            if not bad_r[i]:
                i += 1
                continue
            j = i
            while j < F and bad_r[j]:
                j += 1
            if j - i <= 8 and i > 0 and j < F:
                for d in range(3):
                    gp[i:j, idx["root"], d] = np.interp(
                        np.arange(i, j), [i - 1, j], [gp[i - 1, idx["root"], d], gp[j, idx["root"], d]]
                    )
                n_teleports_repaired += (j - i)
            else:
                n_teleports_unrepaired += (j - i)
            i = j

    # Check non-finite values
    nan_count = int(np.sum(~np.isfinite(gp)) + np.sum(~np.isfinite(gr)))
    if nan_count > 0:
        return {
            "status": "excluded",
            "reason": f"nan_inf ({nan_count})",
            "F_src": F_src,
            "trim_start": trim_start,
            "trim_end": trim_end,
        }

    # --- Step B: Canonical T-pose Alignment ---
    # Note: Verified across all 112 CMU ASF skeletons — ltibia/rtibia/lfoot/ltoes/rfoot/rtoes all share
    # the exact +-20.0 deg A-pose splay (`a_ltib`/`a_rtib`), while ASF lfoot/rfoot bone-direction pitch varies
    # wildly per subject (-48.6 deg on Subj 24 to -3.4 deg on Subj 86). Apply H2 (`a_ltib`/`a_rtib`) directly
    # to foot/toe bones so every subject's flat sole remains horizontal without injecting fake pitch offsets.
    canon_targets: dict[str, np.ndarray] = {
        "lowerback": np.array([0.0, 1.0, 0.0]),
        "upperback": np.array([0.0, 1.0, 0.0]),
        "thorax":    np.array([0.0, 1.0, 0.0]),
        "lowerneck": np.array([0.0, 1.0, 0.0]),
        "upperneck": np.array([0.0, 1.0, 0.0]),
        "head":      np.array([0.0, 1.0, 0.0]),
        "lhumerus":  np.array([1.0, 0.0, 0.0]),
        "lradius":   np.array([1.0, 0.0, 0.0]),
        "lwrist":    np.array([1.0, 0.0, 0.0]),
        "lhand":     np.array([1.0, 0.0, 0.0]),
        "rhumerus":  np.array([-1.0, 0.0, 0.0]),
        "rradius":   np.array([-1.0, 0.0, 0.0]),
        "rwrist":    np.array([-1.0, 0.0, 0.0]),
        "rhand":     np.array([-1.0, 0.0, 0.0]),
        "lfemur":    np.array([0.0, -1.0, 0.0]),
        "ltibia":    np.array([0.0, -1.0, 0.0]),
        "rfemur":    np.array([0.0, -1.0, 0.0]),
        "rtibia":    np.array([0.0, -1.0, 0.0]),
    }
    a_ltib = (
        min_rot_between(asf_dirs["ltibia"], np.array([0.0, -1.0, 0.0]))
        if "ltibia" in asf_dirs
        else np.eye(3, dtype=np.float64)
    )
    a_rtib = (
        min_rot_between(asf_dirs["rtibia"], np.array([0.0, -1.0, 0.0]))
        if "rtibia" in asf_dirs
        else np.eye(3, dtype=np.float64)
    )

    # Build canonical T-pose world rotations per CMU joint (before yaw alignment)
    rg_tp: dict[str, np.ndarray] = {}
    for cname in cmu["names"]:
        ci = idx[cname]
        if cname in ("lfoot", "ltoes"):
            a_mat = a_ltib
        elif cname in ("rfoot", "rtoes"):
            a_mat = a_rtib
        elif cname in canon_targets and cname in asf_dirs:
            a_mat = min_rot_between(asf_dirs[cname], canon_targets[cname])
        else:
            a_mat = np.eye(3, dtype=np.float64)
        rg_tp[cname] = np.einsum("fij,kj->fik", gr[:, ci], a_mat)

    # Constant frame-0 horizontal facing alignment onto +Z via Ry(-yaw)
    lhip0, rhip0 = gp[0, idx["lfemur"]], gp[0, idx["rfemur"]]
    lsh0, rsh0 = gp[0, idx["lhumerus"]], gp[0, idx["rhumerus"]]
    lat0 = 0.5 * ((lhip0 - rhip0) + (lsh0 - rsh0))
    fwd0 = np.cross(lat0, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(fwd0) < 1e-6:
        fwd0 = np.array([0.0, 0.0, 1.0])
    yaw0 = math.atan2(float(fwd0[0]), float(fwd0[2]))
    Ry = rot_y(-yaw0)
    gp = np.einsum("ij,fnj->fni", Ry, gp)
    for cname in rg_tp:
        rg_tp[cname] = np.einsum("ij,fjk->fik", Ry, rg_tp[cname])

    # Shift frame-0 hip XZ to origin and clip lowest foot/toe Y to 0.0
    hip0_xz = gp[0, idx["root"], [0, 2]].copy()
    gp[:, :, 0] -= hip0_xz[0]
    gp[:, :, 2] -= hip0_xz[1]
    foot_ids = [idx[j] for j in ("lfoot", "ltoes", "rfoot", "rtoes") if j in idx]
    min_foot_y = float(np.percentile(gp[:, foot_ids, 1], 1.0))
    gp[:, :, 1] -= min_foot_y

    # --- Step C: Compute Canonical Local Rotations for SOMA_BODY_23 & Repair End-Effectors ---
    n_foot_flips = 0
    n_wrist_flips = 0
    n_spikes_repaired = 0
    head_inverted = False
    head_dot_up_raw = float(np.median(np.sum(rg_tp["head"][:, :, 1] * rg_tp["thorax"][:, :, 1], axis=-1)))

    # 0a) Repair corrupted AMC root/pelvis flips & extreme spine twists (preserves thorax & leg world rots)
    pelvis_glitch_mask, n_pelvis_flips = repair_pelvis_flips(rg_tp, source_fps)

    # 0b) Repair proximal limb Vicon dual-branch flips / bursts (lfemur, rfemur, lhumerus, rhumerus)
    limb_glitch_mask, n_proximal_limb_flips = repair_proximal_limb_flips(rg_tp, source_fps)

    # 1) Repair lfoot / rfoot via swing-twist 180-deg dual-branch unwrap (0.00 deg toe-dir error!)
    # Preserve child ltoes/rtoes local rotation so 180-deg ankle flip repairs never twist toes!
    for c_parent, c_foot, c_toe, u_foot in [
        ("ltibia", "lfoot", "ltoes", spec.foot_dir_l),
        ("rtibia", "rfoot", "rtoes", spec.foot_dir_r),
    ]:
        R_loc_toe_saved = (
            np.einsum("fji,fjk->fik", rg_tp[c_foot], rg_tp[c_toe])
            if c_toe in rg_tp
            else None
        )
        R_loc = np.einsum("fji,fjk->fik", rg_tp[c_parent], rg_tp[c_foot])
        R_sw, phi, sw_rv = swing_twist_decompose(R_loc, u_foot)
        # Unwrap |phi| > 90 deg by +-180 deg (keeps toe direction 0.00 deg exact!)
        flip_mask = np.abs(phi) > math.radians(90.0)
        if np.any(flip_mask):
            n_foot_flips += int(np.sum(flip_mask))
            phi = np.where(flip_mask, phi - np.sign(phi) * math.pi, phi)
        phi_deg, nf = despike_and_unwrap_1d(np.degrees(phi), period=180.0, jump_thr=95.0)
        n_foot_flips += nf
        phi_rad = np.radians(phi_deg)
        # Reconstruct & despike bursts
        R_tw = Rotation.from_rotvec(phi_rad[:, None] * u_foot[None, :]).as_matrix()
        R_clean = np.einsum("fij,fjk->fik", R_sw, R_tw)
        bad_f = detect_rot_spikes(R_clean, source_fps, hard_step_deg_120=16.0, mad_mult=5.0, max_burst=25)
        if np.any(bad_f):
            R_clean, nr = slerp_repair_runs(R_clean, bad_f, max_gap=25)
            n_spikes_repaired += nr
        # Soft clamp twist +-35 deg and swing +-75 deg
        R_sw2, phi2, sw_rv2 = swing_twist_decompose(R_clean, u_foot)
        phi2_c = np.radians(soft_clamp(np.degrees(phi2), -35.0, 35.0))
        sw_ang = np.linalg.norm(sw_rv2, axis=-1, keepdims=True)
        sw_ang_c = np.radians(soft_clamp(np.degrees(sw_ang), 0.0, 75.0))
        sw_rv_c = np.where(sw_ang > 1e-7, sw_rv2 * (sw_ang_c / np.maximum(sw_ang, 1e-7)), sw_rv2)
        R_final = np.einsum(
            "fij,fjk->fik",
            Rotation.from_rotvec(sw_rv_c).as_matrix(),
            Rotation.from_rotvec(phi2_c[:, None] * u_foot[None, :]).as_matrix(),
        )
        rg_tp[c_foot] = np.einsum("fij,fjk->fik", rg_tp[c_parent], R_final)
        if R_loc_toe_saved is not None:
            rg_tp[c_toe] = np.einsum("fij,fjk->fik", rg_tp[c_foot], R_loc_toe_saved)

    # 2) Repair ltoes / rtoes as exact 1-DOF X-pitch hinge (negative=toes UP/dorsiflexion, positive=DOWN)
    for c_parent, c_toe in [("lfoot", "ltoes"), ("rfoot", "rtoes")]:
        R_loc = np.einsum("fji,fjk->fik", rg_tp[c_parent], rg_tp[c_toe])
        bad_t = detect_rot_spikes(R_loc, source_fps, hard_step_deg_120=18.0, mad_mult=5.0, max_burst=20)
        if np.any(bad_t):
            R_loc, nr = slerp_repair_runs(R_loc, bad_t, max_gap=20)
            n_spikes_repaired += nr
        v_fwd = R_loc[:, :, 2]
        pitch_deg = np.degrees(np.arctan2(-v_fwd[:, 1], v_fwd[:, 2]))
        if pitch_deg.size > 0:
            med_p = float(np.median(pitch_deg))
            spread_p = float(np.percentile(pitch_deg, 90) - np.percentile(pitch_deg, 10))
            if abs(med_p) > 25.0 and spread_p < 12.0:
                pitch_deg = pitch_deg - med_p
        pitch_c = np.radians(soft_clamp(pitch_deg, -45.0, 15.0))
        R_toe_1dof = Rotation.from_rotvec(pitch_c[:, None] * np.array([[1.0, 0.0, 0.0]])).as_matrix()
        rg_tp[c_toe] = np.einsum("fij,fjk->fik", rg_tp[c_parent], R_toe_1dof)

    # 3) Repair wrists + hands (lwrist+lhand -> LeftHand, rwrist+rhand -> RightHand)
    hand_glitch_mask = np.zeros((F, 2), dtype=bool)  # [L, R]
    for side_i, (c_rad, c_wr, c_hd, u_arm) in enumerate([
        ("lradius", "lwrist", "lhand", np.array([1.0, 0.0, 0.0])),
        ("rradius", "rwrist", "rhand", np.array([-1.0, 0.0, 0.0])),
    ]):
        # First clean lwrist 1-DOF forearm twist against 180-deg branch flips (75_10, 60_13)
        R_wr_loc = np.einsum("fji,fjk->fik", rg_tp[c_rad], rg_tp[c_wr])
        R_wr_sw, phi_wr, _ = swing_twist_decompose(R_wr_loc, u_arm)
        phi_wr_deg, nf = despike_and_unwrap_1d(np.degrees(phi_wr), period=180.0, jump_thr=100.0)
        n_wrist_flips += nf
        # Re-center median twist near 0 if whole clip sits around +-180 deg (e.g. 75_10!)
        med_phi = float(np.median(phi_wr_deg))
        if abs(med_phi) > 120.0:
            shift = round(med_phi / 180.0) * 180.0
            phi_wr_deg -= shift
            n_wrist_flips += F
        R_wr_clean = np.einsum(
            "fij,fjk->fik",
            R_wr_sw,
            Rotation.from_rotvec(np.radians(phi_wr_deg)[:, None] * u_arm[None, :]).as_matrix(),
        )
        # Apply relative twist difference onto hand world frame
        R_wr_new_world = np.einsum("fij,fjk->fik", rg_tp[c_rad], R_wr_clean)
        R_hd_in_wr = np.einsum("fji,fjk->fik", rg_tp[c_wr], rg_tp[c_hd])

        # Clean lhand/rhand burst spikes (e.g., 117_05 winding/jumps)
        bad_hd = detect_rot_spikes(R_hd_in_wr, source_fps, hard_step_deg_120=12.0, mad_mult=4.5, max_burst=25)
        if np.any(bad_hd):
            hand_glitch_mask[:, side_i] |= bad_hd
            R_hd_in_wr, nr = slerp_repair_runs(R_hd_in_wr, bad_hd, max_gap=25)
            n_spikes_repaired += nr

        # Compose full radius -> hand canonical local rotation
        R_hand_loc = np.einsum("fji,fjk->fik", rg_tp[c_rad], np.einsum("fij,fjk->fik", R_wr_new_world, R_hd_in_wr))

        # Unwrap forearm twist jumps & SLERP remaining spikes on composed hand rotation
        bad_c = detect_rot_spikes(R_hand_loc, source_fps, hard_step_deg_120=14.0, mad_mult=4.5, max_burst=25)
        if np.any(bad_c):
            hand_glitch_mask[:, side_i] |= bad_c
            R_hand_loc, nr = slerp_repair_runs(R_hand_loc, bad_c, max_gap=25)
            n_spikes_repaired += nr

        # Final anatomical swing-twist unwrap + tanh soft-clamp: Hand twist +-90 deg, wrist swing +-70 deg
        R_sw, phi, sw_rv = swing_twist_decompose(R_hand_loc, u_arm)
        phi_deg_raw = np.degrees(phi)
        sw_deg_raw = np.degrees(np.linalg.norm(sw_rv, axis=-1))
        # Flag extreme twisted/hyper-bent frames so C3D/SomaDamo can override them cleanly
        hand_glitch_mask[:, side_i] |= (np.abs(phi_deg_raw) > 110.0) | (sw_deg_raw > 85.0)
        phi_deg_u, nf_h = despike_and_unwrap_1d(phi_deg_raw, period=180.0, jump_thr=100.0)
        n_wrist_flips += nf_h
        med_p = float(np.median(phi_deg_u))
        if abs(med_p) > 105.0:
            shift = round(med_p / 180.0) * 180.0
            phi_deg_u -= shift
            n_wrist_flips += F
        # Unwrap any remaining individual frames > 115 deg via +-180 deg branch shift
        big_p = np.abs(phi_deg_u) > 115.0
        if np.any(big_p):
            phi_deg_u = np.where(big_p, phi_deg_u - np.sign(phi_deg_u) * 180.0, phi_deg_u)
            n_wrist_flips += int(np.sum(big_p))
        phi_c = np.radians(soft_clamp(phi_deg_u, -90.0, 90.0))
        sw_ang = np.linalg.norm(sw_rv, axis=-1, keepdims=True)
        sw_ang_c = np.radians(soft_clamp(np.degrees(sw_ang), 0.0, 70.0))
        sw_rv_c = np.where(sw_ang > 1e-7, sw_rv * (sw_ang_c / np.maximum(sw_ang, 1e-7)), sw_rv)
        R_hand_final = np.einsum(
            "fij,fjk->fik",
            Rotation.from_rotvec(sw_rv_c).as_matrix(),
            Rotation.from_rotvec(phi_c[:, None] * u_arm[None, :]).as_matrix(),
        )
        rg_tp[c_hd] = np.einsum("fij,fjk->fik", rg_tp[c_rad], R_hand_final)

    # 4) Repair Head inversion (24_01, 60_06, 127_32, 143_21, 31_04)
    R_head_rel_thorax = np.einsum("fji,fjk->fik", rg_tp["thorax"], rg_tp["head"])
    head_ang_raw = rot_angle_deg(R_head_rel_thorax)
    flips_180 = [
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ]
    n_head_flipped_frames = 0
    if head_dot_up_raw < -0.2 or float(np.mean(head_ang_raw > 110.0)) > 0.15:
        head_inverted = True
        # Pick single consistent flip minimizing median angle to identity (keeps temporal continuity!)
        best_fl = np.eye(3)
        best_med = float(np.median(head_ang_raw))
        for fl in flips_180:
            ang_cand = rot_angle_deg(np.einsum("fij,jk->fik", R_head_rel_thorax, fl))
            m_cand = float(np.median(ang_cand))
            if m_cand < best_med - 25.0:
                best_med = m_cand
                best_fl = fl
        if not np.allclose(best_fl, np.eye(3)):
            rg_tp["head"] = np.einsum("fij,jk->fik", rg_tp["head"], best_fl)
            n_head_flipped_frames = F
        else:
            # Per-frame flip repair (e.g. 60_07, 31_04 partial flip)
            R_rel = np.einsum("fji,fjk->fik", rg_tp["thorax"], rg_tp["head"])
            dots = np.sum(rg_tp["head"][:, :, 1] * rg_tp["thorax"][:, :, 1], axis=-1)
            for fi in np.where(dots < -0.2)[0]:
                best_r = R_rel[fi]
                best_a = float(rot_angle_deg(best_r))
                for fl in flips_180:
                    rc = R_rel[fi] @ fl
                    ac = float(rot_angle_deg(rc))
                    if ac < best_a:
                        best_a = ac
                        best_r = rc
                rg_tp["head"][fi] = rg_tp["thorax"][fi] @ best_r
                n_head_flipped_frames += 1

    # Also catch isolated head spikes (e.g. 31_04 179.5 deg jumps)
    R_hd_check = np.einsum("fji,fjk->fik", rg_tp["thorax"], rg_tp["head"])
    bad_hd_glob = detect_rot_spikes(R_hd_check, source_fps, hard_step_deg_120=20.0, mad_mult=5.0, max_burst=25)
    if np.any(bad_hd_glob):
        R_hd_check, nr = slerp_repair_runs(R_hd_check, bad_hd_glob, max_gap=25)
        n_spikes_repaired += nr
        rg_tp["head"] = np.einsum("fij,fjk->fik", rg_tp["thorax"], R_hd_check)

    # 5) General body joint spike repair (single/short-burst >35 deg/frame @120Hz)
    for c_parent, c_child in [
        ("root", "lowerback"), ("lowerback", "upperback"), ("upperback", "thorax"),
        ("thorax", "lclavicle"), ("lclavicle", "lhumerus"), ("lhumerus", "lradius"),
        ("thorax", "rclavicle"), ("rclavicle", "rhumerus"), ("rhumerus", "rradius"),
        ("root", "lfemur"), ("lfemur", "ltibia"),
        ("root", "rfemur"), ("rfemur", "rtibia"),
    ]:
        R_loc = np.einsum("fji,fjk->fik", rg_tp[c_parent], rg_tp[c_child])
        bad_b = detect_rot_spikes(R_loc, source_fps, hard_step_deg_120=35.0, mad_mult=6.0, max_burst=12)
        if np.any(bad_b):
            R_loc, nr = slerp_repair_runs(R_loc, bad_b, max_gap=12)
            n_spikes_repaired += nr
            rg_tp[c_child] = np.einsum("fij,fjk->fik", rg_tp[c_parent], R_loc)

    # 6) Kink-free chord-guided Neck1 / Neck2 / Head
    u_chord = unit_np(gp[:, idx["head"]] - gp[:, idx["lowerneck"]])
    r_chest = rg_tp["thorax"]
    r_head = rg_tp["head"]
    # Softly clamp head relative to chest to <= 85 deg
    R_h_rel = np.einsum("fji,fjk->fik", r_chest, r_head)
    hrv = Rotation.from_matrix(R_h_rel).as_rotvec()
    h_ang = np.degrees(np.linalg.norm(hrv, axis=-1, keepdims=True))
    h_ang_c = np.radians(soft_clamp(h_ang, 0.0, 85.0))
    hrv_c = np.where(h_ang > 1e-4, hrv * (h_ang_c / np.maximum(np.radians(h_ang), 1e-7)), hrv)
    r_head_c = np.einsum("fij,fjk->fik", r_chest, Rotation.from_rotvec(hrv_c).as_matrix())
    rg_tp["head"] = r_head_c

    neck1_rg = np.empty_like(r_chest)
    neck2_rg = np.empty_like(r_chest)
    up_v = np.array([0.0, 1.0, 0.0])
    for fi in range(F):
        if np.linalg.norm(u_chord[fi]) > 1e-6:
            chest_up = r_chest[fi] @ up_v
            r_nc = min_rot_between(chest_up, u_chord[fi]) @ r_chest[fi]
        else:
            r_nc = r_chest[fi]
        # Avoid fighting flipped chord on extreme poses: check angle to chest
        if float(rot_angle_deg(r_chest[fi].T @ r_nc)) > 65.0:
            r_nc = r_chest[fi]
        s1 = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([r_chest[fi], r_nc], axis=0)))
        neck1_rg[fi] = s1([0.55]).as_matrix()[0]
        s2 = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([r_nc, r_head_c[fi]], axis=0)))
        neck2_rg[fi] = s2([0.50]).as_matrix()[0]
    rg_tp["lowerneck"] = neck1_rg
    rg_tp["upperneck"] = neck2_rg

    # --- Step D: Downsample to target_fps (60 fps) ---
    stride = 2 if source_fps >= 100.0 and target_fps <= 65.0 else 1
    sel = np.arange(0, F, stride, dtype=np.int64)
    F60 = len(sel)
    gp60 = gp[sel]
    hand_glitch60 = hand_glitch_mask[sel]
    limb_glitch60 = limb_glitch_mask[sel]
    pelvis_glitch60 = pelvis_glitch_mask[sel]

    # Assemble SOMA_BODY_23 world rotation deltas (F60, 23, 3, 3) and local rotations
    rg_b23 = np.stack([rg_tp[cname][sel] for _, cname in B23_TO_CMU], axis=1)
    lr_b23 = np.empty_like(rg_b23)
    for bi in range(23):
        bp = SOMA_BODY_23_PARENTS[bi]
        if bp < 0:
            lr_b23[:, bi] = rg_b23[:, bi]
        else:
            lr_b23[:, bi] = np.einsum("fji,fjk->fik", rg_b23[:, bp], rg_b23[:, bi])

    poses_b23_aa = mat_to_axis_angle_np(lr_b23).astype(np.float32)  # (F60, 23, 3)

    # Fit per-subject scale_params
    scale_params, scale_dict = fit_subject_scale_params(asf_path, spec)

    # Root translation (scaled height offset so hips sit naturally above floor)
    cmu_hip_pos = gp60[:, idx["root"]].astype(np.float32)
    cmu_h_est = max(
        asf_lens.get("lfemur", 0.4) + asf_lens.get("ltibia", 0.4)
        + asf_lens.get("lowerback", 0.11) + asf_lens.get("upperback", 0.11) + asf_lens.get("thorax", 0.11)
        + asf_lens.get("lowerneck", 0.09) + asf_lens.get("upperneck", 0.09) + asf_lens.get("head", 0.10),
        0.5,
    )
    # Keep actual vertical motion relative to lowest foot height
    cmu_min_y = float(np.min(gp60[:, foot_ids, 1]))
    transl_init = cmu_hip_pos.copy()
    transl_init[:, 1] = cmu_hip_pos[:, 1] - cmu_min_y

    # Save target CMU bone positions for ASF/AMC temporal solver
    cmu_target_pos = np.stack([gp60[:, idx[cname]] for _, cname in B23_TO_CMU], axis=1).astype(np.float32)
    head_dot_up_clean = float(np.median(np.sum(rg_b23[:, 6, :, 1] * rg_b23[:, 3, :, 1], axis=-1)))
    clean_metrics = _measure_ee_metrics(cmu_target_pos[:, [10, 14, 17, 21]], lr_b23, target_fps)

    # Classify tier
    neck_len = asf_lens.get("lowerneck", 0.0) + asf_lens.get("upperneck", 0.0)
    asf_outlier = neck_len > 0.28 or neck_len < 0.13
    n_total_repairs = (
        n_pelvis_flips + n_proximal_limb_flips + n_foot_flips + n_wrist_flips
        + n_spikes_repaired + n_teleports_repaired + n_head_flipped_frames
    )
    if head_inverted or asf_outlier or n_teleports_unrepaired > 0:
        tier = "tier_C_needs_c3d_recovery"
    elif n_total_repairs > 0 or trim_start > 0 or trim_end < F_src:
        tier = "tier_B_repaired"
    else:
        tier = "tier_A_clean"

    return {
        "status": "ok",
        "tier": tier,
        "source_fps": float(source_fps),
        "target_fps": float(target_fps),
        "stride": stride,
        "F_src": int(F_src),
        "trim_start": int(trim_start),
        "trim_end": int(trim_end),
        "F_60": int(F60),
        "yaw_align_rad": float(-yaw0),
        "hip0_xz": hip0_xz.astype(np.float32),
        "min_foot_y_shifted": float(min_foot_y),
        "poses_b23_aa": poses_b23_aa,               # (F60, 23, 3) float32
        "transl_init": transl_init.astype(np.float32),  # (F60, 3) float32
        "target_rg_b23": rg_b23.astype(np.float32),     # (F60, 23, 3, 3) float32
        "cmu_target_pos": cmu_target_pos,               # (F60, 23, 3) float32
        "hand_glitch_mask": hand_glitch60,              # (F60, 2) bool
        "limb_glitch_mask": limb_glitch60,              # (F60, 4) bool [LLeg, RLeg, LArm, RArm]
        "pelvis_glitch_mask": pelvis_glitch60,          # (F60,) bool
        "scale_params": scale_params,                   # (60,) float32
        "scale_dict": scale_dict,
        "cmu_height_est_m": round(cmu_h_est, 4),
        "qa": {
            "head_inverted": head_inverted,
            "head_dot_up_raw": round(head_dot_up_raw, 3),
            "head_dot_up_clean": round(head_dot_up_clean, 3),
            "n_head_flipped_frames": int(n_head_flipped_frames),
            "n_pelvis_flips": int(n_pelvis_flips),
            "n_proximal_limb_flips": int(n_proximal_limb_flips),
            "n_foot_flips": int(n_foot_flips),
            "n_wrist_flips": int(n_wrist_flips),
            "n_spikes_repaired": int(n_spikes_repaired),
            "n_teleports_repaired": int(n_teleports_repaired),
            "n_teleports_unrepaired": int(n_teleports_unrepaired),
            "trim_start": int(trim_start),
            "trim_end": int(trim_end),
            "asf_neck_len_m": round(neck_len, 4),
            "asf_outlier": asf_outlier,
            "raw_max_ee_ang_vel_deg_s": round(raw_max_av, 1),
            "raw_max_ee_pos_jerk_m_s3": round(raw_max_jerk, 2),
            **clean_metrics,
        },
    }


# ---------------------------------------------------------------------------
# Parallel Stage-1 Bootstrap across All 2,514 AMC Clips
# ---------------------------------------------------------------------------

_WORKER_SPEC: SOMARestSpec | None = None
_WORKER_OUT_DIR: Path | None = None


def _init_worker(out_dir_str: str) -> None:
    global _WORKER_OUT_DIR
    _WORKER_OUT_DIR = Path(out_dir_str)


def _bootstrap_one(rec: dict[str, Any]) -> dict[str, Any]:
    cid = rec["clip_id"]
    if not rec["has_amc"] or not rec.get("asf_path") or not rec.get("amc_path"):
        return {
            "clip_id": cid,
            "subject": rec["subject"],
            "status": "c3d_only",
            "tier": "tier_C_needs_c3d_recovery",
        }
    try:
        res = clean_and_bootstrap_cmu_clip(
            rec["asf_path"], rec["amc_path"], rec["source_fps"], _WORKER_SPEC, target_fps=60.0
        )
    except Exception as e:
        return {
            "clip_id": cid,
            "subject": rec["subject"],
            "status": "error",
            "tier": "excluded",
            "error": f"{type(e).__name__}: {e}",
        }
    if res["status"] != "ok":
        return {
            "clip_id": cid,
            "subject": rec["subject"],
            "status": res["status"],
            "tier": "excluded",
            "reason": res.get("reason", ""),
        }
    out_npz = _WORKER_OUT_DIR / f"{cid}.npz"
    np.savez_compressed(
        out_npz,
        poses_b23_aa=res["poses_b23_aa"],
        transl_init=res["transl_init"],
        target_rg_b23=res["target_rg_b23"],
        cmu_target_pos=res["cmu_target_pos"],
        hand_glitch_mask=res["hand_glitch_mask"],
        limb_glitch_mask=res["limb_glitch_mask"],
        pelvis_glitch_mask=res["pelvis_glitch_mask"],
        scale_params=res["scale_params"],
        yaw_align_rad=np.float32(res["yaw_align_rad"]),
        hip0_xz=res["hip0_xz"],
        min_foot_y_shifted=np.float32(res["min_foot_y_shifted"]),
        trim_start=np.int32(res["trim_start"]),
        trim_end=np.int32(res["trim_end"]),
        stride=np.int32(res["stride"]),
        source_fps=np.float32(res["source_fps"]),
    )
    return {
        "clip_id": cid,
        "subject": rec["subject"],
        "status": "ok",
        "tier": res["tier"],
        "source_fps": res["source_fps"],
        "F_src": res["F_src"],
        "F_60": res["F_60"],
        "scale_dict": res["scale_dict"],
        "cmu_height_est_m": res["cmu_height_est_m"],
        "qa": res["qa"],
        "bootstrap_npz": str(out_npz),
    }


def run_bootstrap_all(
    index_json: str | None = None,
    out_dir: str | None = None,
    out_audit: str | None = None,
    workers: int = 24,
) -> None:
    index_json = index_json or str(REPO_ROOT / "outputs/dataset_index.json")
    out_dir = out_dir or str(REPO_ROOT / "data/bootstrap")
    out_audit = out_audit or str(REPO_ROOT / "outputs/bootstrap_audit.json")
    t0 = time.time()
    idx_data = json.loads(Path(index_json).read_text(encoding="utf-8"))
    clips = idx_data["clips"]
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    global _WORKER_SPEC
    import multiprocessing as mp
    _WORKER_SPEC = build_soma_rest_spec("cpu")
    print(f"Running Stage-1 ASF/AMC bootstrap across {len(clips)} clips ({workers} workers)...")
    results: list[dict[str, Any]] = []
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(out_dir,)) as pool:
        for i, r in enumerate(pool.map(_bootstrap_one, clips, chunksize=8), 1):
            results.append(r)
            if i % 500 == 0 or i == len(clips):
                print(f"  Bootstrapped {i}/{len(clips)} ({time.time()-t0:.1f}s)")

    tiers: dict[str, int] = {}
    for r in results:
        t = r["tier"]
        tiers[t] = tiers.get(t, 0) + 1
    head_invs = [r["clip_id"] for r in results if r.get("qa", {}).get("head_inverted")]
    tot_pel = sum(r.get("qa", {}).get("n_pelvis_flips", 0) for r in results)
    tot_prox = sum(r.get("qa", {}).get("n_proximal_limb_flips", 0) for r in results)
    tot_foot_flips = sum(r.get("qa", {}).get("n_foot_flips", 0) for r in results)
    tot_wrist_flips = sum(r.get("qa", {}).get("n_wrist_flips", 0) for r in results)
    tot_spikes = sum(r.get("qa", {}).get("n_spikes_repaired", 0) for r in results)
    tot_teleports = sum(r.get("qa", {}).get("n_teleports_repaired", 0) for r in results)

    summary = {
        "total_clips": len(results),
        "tiers": tiers,
        "head_inverted_clips": head_invs,
        "total_pelvis_flips_repaired": tot_pel,
        "total_proximal_limb_flips_repaired": tot_prox,
        "total_foot_flips_unwrapped": tot_foot_flips,
        "total_wrist_flips_unwrapped": tot_wrist_flips,
        "total_spikes_repaired": tot_spikes,
        "total_teleports_repaired": tot_teleports,
        "total_frames_60fps": sum(r.get("F_60", 0) for r in results),
        "elapsed_sec": round(time.time() - t0, 2),
        "clips": results,
    }
    Path(out_audit).parent.mkdir(parents=True, exist_ok=True)
    Path(out_audit).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Bootstrap DONE in {summary['elapsed_sec']}s!")
    print("Tiers:", tiers)
    print(f"Head-inverted clips ({len(head_invs)}): {head_invs}")
    print(f"Repairs: pelvis_flips={tot_pel}, proximal_flips={tot_prox}, foot_flips={tot_foot_flips}, wrist_flips={tot_wrist_flips}, spikes={tot_spikes}, teleports={tot_teleports}")
    print(f"Total 60fps frames (AMC): {summary['total_frames_60fps']:,} ({summary['total_frames_60fps']/60/3600:.2f} hours)")
    print(f"Saved: {out_audit}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-json", default=str(REPO_ROOT / "outputs/dataset_index.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data/bootstrap"))
    ap.add_argument("--audit-out", default=str(REPO_ROOT / "outputs/bootstrap_audit.json"))
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    run_bootstrap_all(
        index_json=args.index_json,
        out_dir=args.out_dir,
        out_audit=args.audit_out,
        workers=args.workers,
    )
