#!/usr/bin/env python3
"""Standalone CMU MoCap ASF/AMC + C3D I/O, coordinate conversion, duplicate index, and rate table.

Zero dependencies on external local repositories or AMASS/SMPL-X assets.
All 3D outputs are in right-handed meters, Y-up (SOMA convention).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# ASF length unit (0.45 inch/unit) -> inch -> cm -> meter
DEFAULT_ASF_SCALE = (1.0 / 0.45) * 2.54 / 100.0  # 0.056444444...

# Exact 60 Hz subjects verified by Phase-1 C3D audit (+ dup-propagated AMC-only 93=dup(103), 77=dup(139))
# and Phase-4 physics free-fall / airtime audit (75, 87, 88, 89)
KNOWN_60HZ_SUBJECTS = frozenset({
    "33", "34", "42", "75", "77", "87", "88", "89", "93", "103", "106", "107", "115", "141", "143",
})
# Subject 139 has 32 clips @ 60 Hz and 2 clips @ 120 Hz (resolved via C3D point_rate; fallback 60.0)
MIXED_RATE_SUBJECTS = frozenset({"139"})
# Per-clip physics/duplicate-verified source FPS overrides (no C3D header available on these AMC clips)
CLIP_FPS_OVERRIDES: dict[str, float] = {
    "90_08": 60.0, "90_09": 60.0, "90_11": 60.0,
    "121_08": 60.0, "121_09": 60.0, "121_11": 60.0,
    "77_21": 120.0, "77_28": 120.0,
}

# Canonical real optical skin marker names (bare upper-case, stripping namespace prefix like "male:")
# Excludes virtual skeleton/joint markers present in M=330 C3D files (PEL0, LHJ0, LBK0, HED0, ...).
REAL_OPTICAL_MARKERS = frozenset({
    "LFHD", "RFHD", "LBHD", "RBHD", "NOSE", "ANT",
    "C7", "T10", "CLAV", "STRN", "RBAC", "RBAK",
    "LSHO", "LFSH", "LBSH", "LUPA", "LELB", "LIEL", "LFRM", "LWRA", "LWRB", "LFIN",
    "RSHO", "RFSH", "RBSH", "RUPA", "RELB", "RIEL", "RFRM", "RWRA", "RWRB", "RFIN",
    "LFWT", "RFWT", "LBWT", "RBWT", "LASI", "RASI", "LPSI", "RPSI",
    "LTHI", "LKNE", "LKNI", "LSHN", "LANK", "LHEE", "LHEL", "LMT5", "LMT1", "LTOE",
    "RTHI", "RKNE", "RKNI", "RSHN", "RANK", "RHEE", "RHEL", "RMT5", "RMT1", "RTOE",
})

PELVIS_MARKERS = ("LFWT", "RFWT", "LBWT", "RBWT", "LASI", "RASI", "LPSI", "RPSI")

_FRAME_INT_RE = re.compile(r"^\s*\d+\s*$")


# ---------------------------------------------------------------------------
# Quaternion & rotation helpers
# ---------------------------------------------------------------------------

class Quaternion:
    __slots__ = ("w", "x", "y", "z")

    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.w = float(w)
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    @staticmethod
    def identity() -> "Quaternion":
        return Quaternion(1.0, 0.0, 0.0, 0.0)

    @staticmethod
    def angle_axis(angle: float, axis: tuple[float, float, float] | list[float]) -> "Quaternion":
        s = math.sin(angle * 0.5)
        c = math.cos(angle * 0.5)
        return Quaternion(c, s * axis[0], s * axis[1], s * axis[2])

    def mul(self, other: "Quaternion") -> "Quaternion":
        return Quaternion(
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
        )

    def to_matrix(self) -> np.ndarray:
        w, x, y, z = self.w, self.x, self.y, self.z
        n = math.sqrt(w * w + x * x + y * y + z * z)
        if n > 0.0:
            w, x, y, z = w / n, x / n, y / n, z / n
        return np.array([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)


def parse_axis_rotation(axis_angles: list[float], axis_order: str, use_degrees: bool = True) -> Quaternion:
    conv = math.pi / 180.0 if use_degrees else 1.0
    q = Quaternion.identity()
    for val, ch in zip(axis_angles, axis_order.lower()):
        ang = float(val) * conv
        if ch == "x":
            q = Quaternion.angle_axis(ang, (1.0, 0.0, 0.0)).mul(q)
        elif ch == "y":
            q = Quaternion.angle_axis(ang, (0.0, 1.0, 0.0)).mul(q)
        elif ch == "z":
            q = Quaternion.angle_axis(ang, (0.0, 0.0, 1.0)).mul(q)
    return q


def _rot_batch_from_channels(vals: np.ndarray, channels: list[str], use_degrees: bool) -> np.ndarray:
    """Vectorized (F, 3, 3) rotation matrix builder for a single ASF joint's channels."""
    f = vals.shape[0]
    conv = math.pi / 180.0 if use_degrees else 1.0
    rot_chs = [(i, ch) for i, ch in enumerate(channels) if ch in ("rx", "ry", "rz")]
    R = np.broadcast_to(np.eye(3, dtype=np.float64), (f, 3, 3)).copy()
    if not rot_chs:
        return R
    for ci, ch in rot_chs:
        ang = vals[:, ci] * conv
        c = np.cos(ang)
        s = np.sin(ang)
        step = np.zeros((f, 3, 3), dtype=np.float64)
        if ch == "rx":
            step[:, 0, 0] = 1.0
            step[:, 1, 1] = c
            step[:, 1, 2] = -s
            step[:, 2, 1] = s
            step[:, 2, 2] = c
        elif ch == "ry":
            step[:, 0, 0] = c
            step[:, 0, 2] = s
            step[:, 1, 1] = 1.0
            step[:, 2, 0] = -s
            step[:, 2, 2] = c
        elif ch == "rz":
            step[:, 0, 0] = c
            step[:, 0, 1] = -s
            step[:, 1, 0] = s
            step[:, 1, 1] = c
            step[:, 2, 2] = 1.0
        # Match q_motion = q_step.mul(q_motion) => R = step @ R
        R = np.einsum("fij,fjk->fik", step, R)
    return R


# ---------------------------------------------------------------------------
# ASF / AMC Parser & Fast Vectorized FK
# ---------------------------------------------------------------------------

@dataclass
class ASFJoint:
    name: str
    direction: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    length: float = 0.0
    axis_quat: Quaternion = field(default_factory=Quaternion.identity)
    axis_mat: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    channels: list[str] = field(default_factory=list)
    limits: list[tuple[float, float]] = field(default_factory=list)
    children: list["ASFJoint"] = field(default_factory=list)
    parent: "ASFJoint | None" = None


class ASFSkeleton:
    def __init__(self):
        self.joints: dict[str, ASFJoint] = {}
        self.root = ASFJoint("root")
        self.joints["root"] = self.root
        self.root_position = np.zeros(3, dtype=np.float64)
        self.order: list[ASFJoint] = []
        self.joint_names: list[str] = []
        self.joint_index: dict[str, int] = {}
        self.parents: list[int] = []
        self.offsets_m: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self.asf_dirs: dict[str, np.ndarray] = {}
        self.asf_lens_m: dict[str, float] = {}

    def finalize(self, scale: float = DEFAULT_ASF_SCALE) -> None:
        self.order = []

        def traverse(j: ASFJoint) -> None:
            self.order.append(j)
            for ch in j.children:
                traverse(ch)

        traverse(self.root)
        self.joint_names = [j.name for j in self.order]
        self.joint_index = {j.name: i for i, j in enumerate(self.order)}
        self.parents = [self.joint_index[j.parent.name] if j.parent else -1 for j in self.order]
        n = len(self.order)
        offsets = np.zeros((n, 3), dtype=np.float64)
        for i, j in enumerate(self.order):
            d = j.direction
            dn = float(np.linalg.norm(d))
            u = d / dn if dn > 1e-9 else np.zeros(3, dtype=np.float64)
            self.asf_dirs[j.name] = u
            self.asf_lens_m[j.name] = float(j.length) * scale
            if j.name == "root":
                offsets[i] = self.root_position * scale
            elif j.parent is not None and j.parent.name == "root":
                offsets[i] = np.zeros(3, dtype=np.float64)
            elif j.parent is not None:
                pd = j.parent.direction
                pdn = float(np.linalg.norm(pd))
                pu = pd / pdn if pdn > 1e-9 else np.zeros(3, dtype=np.float64)
                offsets[i] = pu * (j.parent.length * scale)
        self.offsets_m = offsets


def parse_asf_skeleton(filepath: str | Path, scale: float = DEFAULT_ASF_SCALE) -> ASFSkeleton:
    skel = ASFSkeleton()
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]

    mode = "NONE"
    current: ASFJoint | None = None
    unit_degrees = True

    for line in lines:
        if line.startswith(":") and mode not in ("BONE", "TREE"):
            kw = line.split()[0].lower()
            if kw == ":units":
                mode = "UNIT"
            elif kw == ":documentation":
                mode = "DOC"
            elif kw == ":root":
                mode = "ROOT"
            elif kw == ":bonedata":
                mode = "BONES"
            elif kw == ":hierarchy":
                mode = "TREE"
            continue

        if mode == "UNIT":
            parts = line.split()
            if len(parts) >= 2 and parts[0].lower() == "angle":
                unit_degrees = parts[1].lower() == "deg"
        elif mode == "ROOT":
            parts = line.split()
            if len(parts) >= 2:
                prop = parts[0].lower()
                if prop == "order":
                    skel.root.channels = [v.lower() for v in parts[1:]]
                elif prop == "position":
                    skel.root_position = np.array([float(x) for x in parts[1:4]], dtype=np.float64)
        elif mode == "BONES":
            if line.lower() == "begin":
                current = ASFJoint("")
                mode = "BONE"
        elif mode == "BONE":
            if line.lower() == "end":
                if current is not None and current.name:
                    skel.joints[current.name] = current
                current = None
                mode = "BONES"
            elif current is not None:
                parts = line.split()
                if len(parts) >= 2:
                    prop = parts[0].lower()
                    if prop == "name":
                        current.name = parts[1]
                    elif prop == "direction":
                        current.direction = np.array([float(x) for x in parts[1:4]], dtype=np.float64)
                    elif prop == "length":
                        current.length = float(parts[1])
                    elif prop == "axis":
                        angles = [float(x) for x in parts[1:4]]
                        order = parts[4]
                        current.axis_quat = parse_axis_rotation(angles, order, unit_degrees)
                        current.axis_mat = current.axis_quat.to_matrix()
                    elif prop == "dof":
                        current.channels = [v.lower() for v in parts[1:]]
                    elif prop == "limits":
                        m = re.findall(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", line)
                        current.limits = [(float(a), float(b)) for a, b in m]
        elif mode == "TREE":
            if line.lower() == "begin":
                continue
            elif line.lower() == "end":
                mode = "NONE"
            else:
                parts = line.split()
                if len(parts) >= 2:
                    parent = skel.joints.get(parts[0])
                    if parent is None:
                        raise ValueError(f"Unknown parent bone '{parts[0]}' in {filepath}")
                    for cname in parts[1:]:
                        child = skel.joints.get(cname)
                        if child is None:
                            raise ValueError(f"Unknown child bone '{cname}' in {filepath}")
                        parent.children.append(child)
                        child.parent = parent

    skel.finalize(scale=scale)
    return skel


def parse_amc_motion(filepath: str | Path, skel: ASFSkeleton) -> tuple[dict[str, np.ndarray], bool, int]:
    """Parse AMC file into per-joint float64 arrays (F, n_dof). Missing DOFs default strictly to 0.0."""
    use_degrees = True
    frames: list[dict[str, list[float]]] = []
    cur: dict[str, list[float]] | None = None

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(":"):
                kw = line.split()[0].upper()
                if kw == ":RADIANS":
                    use_degrees = False
                elif kw == ":DEGREES":
                    use_degrees = True
                continue
            if line[0].isdigit() and _FRAME_INT_RE.match(line):
                if cur is not None:
                    frames.append(cur)
                cur = {}
                continue
            if cur is not None:
                parts = line.split()
                if len(parts) >= 2:
                    cur[parts[0]] = [float(x) for x in parts[1:]]

    if cur is not None:
        frames.append(cur)

    f_cnt = len(frames)
    raw_channels: dict[str, np.ndarray] = {}
    for j in skel.order:
        nd = len(j.channels)
        arr = np.zeros((f_cnt, nd), dtype=np.float64)
        if nd > 0:
            jname = j.name
            for fi, fr in enumerate(frames):
                vals = fr.get(jname)
                if vals:
                    m = min(len(vals), nd)
                    arr[fi, :m] = vals[:m]
        raw_channels[j.name] = arr
    return raw_channels, use_degrees, f_cnt


def compute_asf_amc_fk(
    skel: ASFSkeleton,
    raw_channels: dict[str, np.ndarray],
    use_degrees: bool = True,
    scale: float = DEFAULT_ASF_SCALE,
    override_local_rots: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Compute vectorized FK returning local_rotations, global_rotations, and global_positions in meters."""
    n = len(skel.order)
    f = next(iter(raw_channels.values())).shape[0]
    local_rots = np.zeros((f, n, 3, 3), dtype=np.float64)
    for ji, j in enumerate(skel.order):
        if override_local_rots is not None and j.name in override_local_rots:
            local_rots[:, ji] = override_local_rots[j.name]
            continue
        rm = _rot_batch_from_channels(raw_channels[j.name], j.channels, use_degrees)
        C = j.axis_mat
        # Q_combined = C @ R_motion @ C^T
        local_rots[:, ji] = np.einsum("ij,fjk,lk->fil", C, rm, C)

    # Root translation
    r_ch = skel.root.channels
    r_vals = raw_channels["root"]
    root_t = np.zeros((f, 3), dtype=np.float64)
    for ci, ch in enumerate(r_ch):
        if ch == "tx":
            root_t[:, 0] = r_vals[:, ci]
        elif ch == "ty":
            root_t[:, 1] = r_vals[:, ci]
        elif ch == "tz":
            root_t[:, 2] = r_vals[:, ci]
    root_pos = (skel.root_position[None, :] + root_t) * scale

    global_rots = np.zeros((f, n, 3, 3), dtype=np.float64)
    global_pos = np.zeros((f, n, 3), dtype=np.float64)
    offsets = skel.offsets_m
    parents = skel.parents
    for ji in range(n):
        p = parents[ji]
        if p < 0:
            global_rots[:, ji] = local_rots[:, ji]
            global_pos[:, ji] = root_pos
        else:
            global_rots[:, ji] = np.einsum("fij,fjk->fik", global_rots[:, p], local_rots[:, ji])
            global_pos[:, ji] = global_pos[:, p] + np.einsum("fij,j->fi", global_rots[:, p], offsets[ji])

    return {
        "local_rotations": local_rots,
        "global_rotations": global_rots,
        "global_positions": global_pos,
    }


def load_cmu_asf_amc(
    asf_path: str | Path,
    amc_path: str | Path,
    scale: float = DEFAULT_ASF_SCALE,
) -> dict[str, Any]:
    skel = parse_asf_skeleton(asf_path, scale=scale)
    raw_ch, use_deg, n_frames = parse_amc_motion(amc_path, skel)
    if n_frames == 0:
        raise ValueError(f"Empty AMC motion: {amc_path}")
    fk = compute_asf_amc_fk(skel, raw_ch, use_degrees=use_deg, scale=scale)
    return {
        "skel": skel,
        "raw_channels": raw_ch,
        "use_degrees": use_deg,
        "n_frames": n_frames,
        "names": skel.joint_names,
        "idx": skel.joint_index,
        "parents": skel.parents,
        "offsets": skel.offsets_m,
        "asf_dirs": skel.asf_dirs,
        "asf_lens": skel.asf_lens_m,
        **fk,
    }


# ---------------------------------------------------------------------------
# Lenient C3D Loader (mm -> m, Vicon Z-up -> SOMA Y-up via Rx(-90 deg))
# ---------------------------------------------------------------------------

def c3d_zup_mm_to_soma_yup_m(xyz_mm: np.ndarray) -> np.ndarray:
    """Convert Vicon C3D (mm, right-handed +Z up) to SOMA (meters, right-handed +Y up) via Rx(-90 deg).
    (x, y, z)_soma = (x, z, -y)_c3d * 0.001, det = +1.
    """
    out = np.empty_like(xyz_mm, dtype=np.float64)
    out[..., 0] = xyz_mm[..., 0] * 0.001
    out[..., 1] = xyz_mm[..., 2] * 0.001
    out[..., 2] = -xyz_mm[..., 1] * 0.001
    return out


def _group_real_markers(labels: list[str]) -> dict[str, list[tuple[int, str]]]:
    """Group real optical skin markers by actor namespace prefix.
    Drops virtual skeleton markers (PEL0, LHJ0, ...) and duplicate '-1' markers.
    """
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    seen_in_group: dict[str, set[str]] = defaultdict(set)
    for i, raw_lb in enumerate(labels):
        lb = str(raw_lb).strip()
        if not lb:
            continue
        if ":" in lb:
            prefix, bare = lb.split(":", 1)
        else:
            prefix, bare = "", lb
        bare_u = bare.strip().upper()
        if bare_u not in REAL_OPTICAL_MARKERS:
            continue
        # Canonicalize synonym marker names inside uniqueness check? Keep raw bare_u, reject duplicates
        if bare_u in seen_in_group[prefix]:
            continue
        seen_in_group[prefix].add(bare_u)
        groups[prefix].append((i, bare_u))
    return dict(groups)


def load_cmu_c3d(
    c3d_path: str | Path,
    amc_root_pos_yup: np.ndarray | None = None,
    prefer_prefix: str | None = None,
    trim_start: int = 0,
    trim_end: int | None = None,
    stride: int | None = None,
) -> dict[str, Any]:
    """Load a CMU C3D file leniently, extracting real optical markers in SOMA Y-up meters.

    If multiple actors exist (e.g., Justin + rory in 18_08.c3d) and `amc_root_pos_yup` is provided,
    selects the actor whose aligned pelvis trajectory (2D Kabsch + mean-centered Y + speed corr)
    best matches the AMC root trajectory at matched FPS.
    """
    import c3d

    class _LenientReader(c3d.Reader):
        def _check_metadata(self):
            pass

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with open(c3d_path, "rb") as f:
            reader = _LenientReader(f)
            raw_lbs = reader.point_labels
            labels = [str(lb).strip() for lb in (raw_lbs if raw_lbs is not None else [])]
            point_rate = float(reader.point_rate)
            frames = [
                np.asarray(pts, dtype=np.float32)
                for _, pts, _ in reader.read_frames(copy=True, analog_transform=False, check_nan=False)
            ]

    if not frames:
        raise ValueError(f"Empty C3D file: {c3d_path}")

    arr = np.stack(frames, axis=0)  # (F, M, 5)
    raw_xyz = arr[:, :, :3].astype(np.float64)
    resid = arr[:, :, 3].astype(np.float64)

    # Guard float overflows observed in Phase 1
    finite = np.isfinite(raw_xyz).all(axis=-1) & (np.abs(raw_xyz) < 1e5).all(axis=-1)
    safe_xyz = np.where(finite[..., None], raw_xyz, 0.0)
    xyz_m = c3d_zup_mm_to_soma_yup_m(safe_xyz)
    norms = np.linalg.norm(xyz_m, axis=-1)
    valid = finite & (resid >= 0.0) & (norms > 1e-6) & (norms < 20.0)

    actor_groups = _group_real_markers(labels)
    if not actor_groups:
        # Fallback: take first <=64 markers if labels are completely non-standard
        m_cap = min(len(labels), 64)
        actor_groups = {"": [(i, labels[i].upper() or f"M{i}") for i in range(m_cap)]}

    # Select best actor group
    selected_prefix = None
    if prefer_prefix is not None and prefer_prefix in actor_groups:
        selected_prefix = prefer_prefix
    elif len(actor_groups) == 1:
        selected_prefix = next(iter(actor_groups.keys()))
    else:
        # Multi-actor disambiguation at matched trim/FPS
        if amc_root_pos_yup is not None and len(amc_root_pos_yup) > 4:
            best_score = float("inf")
            amc_r = np.asarray(amc_root_pos_yup, dtype=np.float64)
            for pref, items in actor_groups.items():
                if len(items) < 20:
                    continue
                pm_idx = [idx for idx, nm in items if nm in PELVIS_MARKERS]
                if not pm_idx:
                    pm_idx = [idx for idx, _ in items]
                p_sub = xyz_m[trim_start:trim_end, pm_idx]
                v_sub = valid[trim_start:trim_end, pm_idx]
                if len(p_sub) < 4:
                    continue
                if stride is not None:
                    eff_stride = max(1, int(stride))
                elif len(p_sub) >= int(1.7 * len(amc_r)):
                    eff_stride = 2
                else:
                    eff_stride = 1
                p_sub = p_sub[::eff_stride]
                v_sub = v_sub[::eff_stride]
                n_com = min(len(p_sub), len(amc_r))
                if n_com < 4:
                    continue
                cnt = v_sub[:n_com].sum(axis=1)
                good = cnt >= 1
                if good.sum() < max(4, n_com // 10):
                    continue
                cent = (p_sub[:n_com] * v_sub[:n_com, :, None]).sum(axis=1) / np.maximum(cnt[:, None], 1.0)
                cent_g = cent[good]
                amc_g = amc_r[:n_com][good]
                # 2D XZ Kabsch trajectory shape error (invariant to yaw0 and XZ shift)
                A = cent_g[:, [0, 2]]
                B = amc_g[:, [0, 2]]
                Ac = A - A.mean(axis=0, keepdims=True)
                Bc = B - B.mean(axis=0, keepdims=True)
                if np.linalg.norm(Ac) > 1e-3 and np.linalg.norm(Bc) > 1e-3:
                    H = Ac.T @ Bc
                    U, _, Vt = np.linalg.svd(H)
                    D = np.eye(2)
                    if np.linalg.det(Vt.T @ U.T) < 0:
                        D[1, 1] = -1.0
                    R2 = Vt.T @ D @ U.T
                    err_2d = float(np.mean(np.linalg.norm(Ac @ R2.T - Bc, axis=-1)))
                else:
                    err_2d = float(np.mean(np.linalg.norm(Ac - Bc, axis=-1)))
                # Mean-centered height mismatch (invariant to floor-Y shift)
                cent_y = cent_g[:, 1]
                amc_y = amc_g[:, 1]
                h_centered_err = float(np.mean(np.abs((cent_y - cent_y.mean()) - (amc_y - amc_y.mean()))))
                # Speed-profile correlation across valid frames
                corr_v = 0.0
                if cent_g.shape[0] >= 4:
                    vc = np.linalg.norm(np.diff(cent_g, axis=0), axis=-1)
                    va = np.linalg.norm(np.diff(amc_g, axis=0), axis=-1)
                    if np.std(vc) > 1e-5 and np.std(va) > 1e-5:
                        cv = float(np.corrcoef(vc, va)[0, 1])
                        if np.isfinite(cv):
                            corr_v = cv
                valid_frac = float(valid[:, [i for i, _ in items]].mean())
                score = err_2d + h_centered_err + 0.15 * (1.0 - corr_v) + 0.2 * (1.0 - valid_frac)
                if score < best_score:
                    best_score = score
                    selected_prefix = pref
        if selected_prefix is None:
            # Fallback: actor with highest (count * valid_frac)
            selected_prefix = max(
                actor_groups.keys(),
                key=lambda pr: len(actor_groups[pr]) * float(valid[:, [i for i, _ in actor_groups[pr]]].mean()),
            )

    items = actor_groups[selected_prefix]
    m_ids = [i for i, _ in items]
    m_names = [nm for _, nm in items]
    pts = xyz_m[:, m_ids].astype(np.float32)
    mask = valid[:, m_ids].astype(bool)
    res_sel = resid[:, m_ids].astype(np.float32)
    # Zero out invalid entries explicitly
    pts = np.where(mask[..., None], pts, 0.0)

    return {
        "points": pts,                 # (F, M, 3) float32, meters, Y-up
        "mask": mask,                  # (F, M) bool
        "residuals": res_sel,          # (F, M) float32
        "marker_names": m_names,       # list[str], bare upper-case
        "point_rate": point_rate,      # float (60.0 or 120.0)
        "n_frames": int(pts.shape[0]),
        "n_markers": int(pts.shape[1]),
        "valid_frac": float(mask.mean()) if mask.size else 0.0,
        "selected_prefix": selected_prefix,
        "all_prefixes": sorted(actor_groups.keys()),
        "n_actors": len(actor_groups),
        "raw_n_markers": int(arr.shape[1]),
    }


# ---------------------------------------------------------------------------
# Dataset Index & Exact Duplicate Detection
# ---------------------------------------------------------------------------

def _numeric_subject_key(sub: str) -> tuple[int, str]:
    try:
        return (int(sub), sub)
    except ValueError:
        return (999999, sub)


def _quick_amc_fingerprint(amc_path: str) -> tuple[int, str]:
    """Fast exact content fingerprint for AMC motion (frame count + SHA1 of stripped numeric lines)."""
    h = hashlib.sha1()
    n_frames = 0
    with open(amc_path, "rb") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(b"#") or s.startswith(b":"):
                continue
            if s[0:1].isdigit() and s.isdigit():
                n_frames += 1
            h.update(s)
            h.update(b"\n")
    return n_frames, h.hexdigest()[:16]


def resolve_source_fps(
    subject: str,
    c3d_rate: float | None = None,
    clip_id: str | None = None,
) -> float:
    if c3d_rate is not None and c3d_rate > 0:
        return float(round(c3d_rate))
    if clip_id is not None and clip_id in CLIP_FPS_OVERRIDES:
        return CLIP_FPS_OVERRIDES[clip_id]
    sub = subject.lstrip("0") or "0"
    # Match both "02" and "2" forms
    if subject in KNOWN_60HZ_SUBJECTS or sub in KNOWN_60HZ_SUBJECTS:
        return 60.0
    if subject in MIXED_RATE_SUBJECTS or sub in MIXED_RATE_SUBJECTS:
        return 60.0
    return 120.0


def load_cmu_meta_csv(raw_root: Path) -> dict[str, dict[str, Any]]:
    meta_path = raw_root / "cmu_meta.csv"
    if not meta_path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with open(meta_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = str(row.get("full_id", "")).strip()
            if cid:
                out[cid] = {
                    "activity_description": str(row.get("activity_description", "")).strip(),
                    "walking_like": str(row.get("walking_like", "")).strip().lower() == "true",
                }
    return out


def build_dataset_index(
    raw_root: str | Path | None = None,
    audit_json: str | Path | None = None,
    skip_c3d_scan: bool = False,
) -> dict[str, Any]:
    """Scan extracted CMU archive and build unified clip index with duplicate tags."""
    raw_root = Path(raw_root) if raw_root is not None else (REPO_ROOT / "data/cmu_raw/extracted")
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw CMU directory not found: {raw_root}")
    audit_path = Path(audit_json) if audit_json is not None else (REPO_ROOT / "outputs/c3d_amc_audit.json")

    asf_map: dict[str, str] = {}
    amc_map: dict[str, tuple[str, str]] = {}  # clip_id -> (subject, path)
    c3d_map: dict[str, tuple[str, str]] = {}  # clip_id -> (subject, path)

    for dirpath, dirs, files in os.walk(raw_root):
        dirs.sort()
        files.sort()
        for fn in files:
            low = fn.lower()
            full = os.path.join(dirpath, fn)
            sub = os.path.basename(dirpath)
            stem = os.path.splitext(fn)[0]
            if low.endswith(".asf"):
                asf_map[sub] = full
            elif low.endswith(".amc"):
                amc_map[stem] = (sub, full)
            elif low.endswith(".c3d"):
                c3d_map[stem] = (sub, full)

    c3d_audit_map: dict[str, dict[str, Any]] = {}
    if audit_path.exists():
        ad = json.loads(audit_path.read_text(encoding="utf-8"))
        for r in ad.get("c3d_records_compact", []):
            c3d_audit_map[r["clip_id"]] = r
    elif not skip_c3d_scan and c3d_map:
        for cid, (_, cpath) in sorted(c3d_map.items()):
            try:
                cd = load_cmu_c3d(cpath, amc_root_pos_yup=None)
                c3d_audit_map[cid] = {
                    "ok": True,
                    "point_rate": float(cd.get("point_rate", 0.0) or 0.0),
                    "n_frames": int(cd["points"].shape[0]),
                    "valid_frac": float(cd["mask"].mean()) if cd["mask"].size else 0.0,
                    "n_markers": int(cd.get("raw_n_markers", cd["points"].shape[1])),
                }
            except Exception:
                c3d_audit_map[cid] = {"ok": False}

    meta_csv = load_cmu_meta_csv(raw_root)
    all_ids = sorted(
        set(amc_map.keys()) | set(c3d_map.keys()),
        key=lambda cid: (_numeric_subject_key(cid.split("_")[0]), cid),
    )

    # First pass: build records & AMC content hashes
    amc_groups: dict[tuple[int, str], list[str]] = defaultdict(list)
    clips: list[dict[str, Any]] = []
    for cid in all_ids:
        has_amc = cid in amc_map
        has_c3d = cid in c3d_map
        sub = amc_map[cid][0] if has_amc else c3d_map[cid][0]
        asf_path = asf_map.get(sub)
        amc_path = amc_map[cid][1] if has_amc else None
        c3d_path = c3d_map[cid][1] if has_c3d else None
        ca = c3d_audit_map.get(cid, {})
        c3d_rate = float(ca["point_rate"]) if ca.get("ok") and ca.get("point_rate") else None
        c3d_frames = int(ca["n_frames"]) if ca.get("ok") and ca.get("n_frames") is not None else None
        c3d_valid_frac = float(ca["valid_frac"]) if ca.get("ok") and ca.get("valid_frac") is not None else None
        source_fps = resolve_source_fps(sub, c3d_rate, clip_id=cid)

        amc_frames = None
        amc_fp = None
        if amc_path is not None:
            amc_frames, amc_hash = _quick_amc_fingerprint(amc_path)
            amc_fp = (amc_frames, amc_hash)
            amc_groups[amc_fp].append(cid)

        # Also check exact C3D-only frame count
        mc = meta_csv.get(cid, {})
        clips.append({
            "clip_id": cid,
            "subject": sub,
            "has_amc": has_amc,
            "has_c3d": has_c3d,
            "asf_path": asf_path,
            "amc_path": amc_path,
            "c3d_path": c3d_path,
            "amc_frames": amc_frames,
            "c3d_frames": c3d_frames,
            "c3d_rate": c3d_rate,
            "c3d_valid_frac": c3d_valid_frac,
            "c3d_raw_n_markers": ca.get("n_markers"),
            "source_fps": source_fps,
            "target_fps": 60.0,
            "frame_match": bool(has_amc and has_c3d and amc_frames == c3d_frames),
            "activity_description": mc.get("activity_description", ""),
            "walking_like": mc.get("walking_like", False),
            "_amc_fp": f"{amc_fp[0]}:{amc_fp[1]}" if amc_fp else None,
        })

    # Assign duplicate groups using canonical lowest subject ID
    dup_group_map: dict[str, dict[str, Any]] = {}
    dup_groups_summary: list[dict[str, Any]] = []
    gid = 0
    for fp, cids in sorted(amc_groups.items(), key=lambda kv: _numeric_subject_key(kv[1][0].split("_")[0])):
        if len(cids) > 1:
            cids_sorted = sorted(cids, key=lambda c: (_numeric_subject_key(c.split("_")[0]), c))
            canon = cids_sorted[0]
            group_id = f"dup_{gid:03d}"
            gid += 1
            for c in cids_sorted:
                dup_group_map[c] = {
                    "duplicate_group_id": group_id,
                    "canonical_clip_id": canon,
                    "is_duplicate": (c != canon),
                }
            dup_groups_summary.append({"group_id": group_id, "canonical": canon, "members": cids_sorted})

    for rec in clips:
        rec.pop("_amc_fp", None)
        dinfo = dup_group_map.get(rec["clip_id"])
        if dinfo:
            rec.update(dinfo)
        else:
            rec["duplicate_group_id"] = None
            rec["canonical_clip_id"] = rec["clip_id"]
            rec["is_duplicate"] = False

    # Propagate C3D-verified point_rate across exact duplicate groups (e.g., 139_21/28 -> 77_21/28)
    clip_by_id = {r["clip_id"]: r for r in clips}
    for g in dup_groups_summary:
        c3d_rates = [
            float(round(clip_by_id[m]["c3d_rate"]))
            for m in g["members"]
            if clip_by_id[m].get("c3d_rate") and clip_by_id[m]["c3d_rate"] > 0
        ]
        if len(set(c3d_rates)) == 1:
            verified_fps = c3d_rates[0]
            for m in g["members"]:
                if not clip_by_id[m].get("c3d_rate"):
                    clip_by_id[m]["source_fps"] = verified_fps

    n_dups = sum(1 for r in clips if r["is_duplicate"])
    subjects = sorted({r["subject"] for r in clips}, key=_numeric_subject_key)
    return {
        "total_clips": len(clips),
        "total_subjects": len(subjects),
        "subjects": subjects,
        "n_paired": sum(1 for r in clips if r["has_amc"] and r["has_c3d"]),
        "n_amc_only": sum(1 for r in clips if r["has_amc"] and not r["has_c3d"]),
        "n_c3d_only": sum(1 for r in clips if r["has_c3d"] and not r["has_amc"]),
        "n_exact_duplicates": n_dups,
        "n_duplicate_groups": len(dup_groups_summary),
        "duplicate_groups": dup_groups_summary,
        "clips": clips,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default=str(REPO_ROOT / "data/cmu_raw/extracted"))
    ap.add_argument("--audit-json", default=str(REPO_ROOT / "outputs/c3d_amc_audit.json"))
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/dataset_index.json"))
    ap.add_argument("--skip-c3d-scan", action="store_true")
    args = ap.parse_args()

    idx = build_dataset_index(args.raw_root, args.audit_json, skip_c3d_scan=args.skip_c3d_scan)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(idx, indent=2), encoding="utf-8")
    print(
        f"Index built: total_clips={idx['total_clips']} subjects={idx['total_subjects']} "
        f"paired={idx['n_paired']} amc_only={idx['n_amc_only']} c3d_only={idx['n_c3d_only']} "
        f"duplicates={idx['n_exact_duplicates']} groups={idx['n_duplicate_groups']} -> {out_p}"
    )
