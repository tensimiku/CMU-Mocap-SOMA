#!/usr/bin/env python3
"""Fast differentiable PyTorch SOMA public-78 / body-23 FK and rotation utilities.

Matches `SOMALayer(identity_model_type='soma', lod='xlo', apply_correctives=False)` outputs
to sub-millimeter precision while running ~100x faster inside GPU optimization loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

# 23 active SOMA body joints driven by CMU ASF/AMC + C3D optical markers (no eyes/jaw/fingers)
SOMA_BODY_23: list[str] = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
    "RightLeg", "RightShin", "RightFoot", "RightToeBase",
]

# Parents inside the compact SOMA_BODY_23 tree (-1 for Hips)
SOMA_BODY_23_PARENTS: list[int] = [
    -1,  # 0  Hips
    0,   # 1  Spine1
    1,   # 2  Spine2
    2,   # 3  Chest
    3,   # 4  Neck1
    4,   # 5  Neck2
    5,   # 6  Head
    3,   # 7  LeftShoulder
    7,   # 8  LeftArm
    8,   # 9  LeftForeArm
    9,   # 10 LeftHand
    3,   # 11 RightShoulder
    11,  # 12 RightArm
    12,  # 13 RightForeArm
    13,  # 14 RightHand
    0,   # 15 LeftLeg
    15,  # 16 LeftShin
    16,  # 17 LeftFoot
    17,  # 18 LeftToeBase
    0,   # 19 RightLeg
    19,  # 20 RightShin
    20,  # 21 RightFoot
    21,  # 22 RightToeBase
]

BODY_SCALE_PARAM_NAMES: tuple[str, ...] = (
    "LeftArm", "LeftForeArm", "LeftHand",
    "RightArm", "RightForeArm", "RightHand",
    "LeftShin", "RightShin",
    "LeftFoot", "RightFoot",
    "LeftToeBase", "RightToeBase",
)

# ---------------------------------------------------------------------------
# PyTorch SO(3) math (6D, axis-angle, matrix, swing-twist)
# ---------------------------------------------------------------------------

def rot6d_to_mat(d6: torch.Tensor) -> torch.Tensor:
    """Convert (..., 6) 6D rotation representation (first two columns) to (..., 3, 3) SO(3)."""
    a1 = d6[..., :3]
    a2 = d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-7)
    dot = torch.sum(b1 * a2, dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-7)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def mat_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def axis_angle_to_mat(aa: torch.Tensor) -> torch.Tensor:
    """Batched Rodrigues formula: (..., 3) -> (..., 3, 3)."""
    theta = torch.linalg.norm(aa, dim=-1, keepdim=True)
    small = theta < 1e-6
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    k = aa / safe_theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    I = torch.eye(3, dtype=aa.dtype, device=aa.device).expand_as(K)
    R = I + sin_t * K + (1.0 - cos_t) * torch.matmul(K, K)
    # First-order fallback for tiny angles
    K_raw = torch.stack([
        torch.stack([z, -aa[..., 2], aa[..., 1]], dim=-1),
        torch.stack([aa[..., 2], z, -aa[..., 0]], dim=-1),
        torch.stack([-aa[..., 1], aa[..., 0], z], dim=-1),
    ], dim=-2)
    return torch.where(small.unsqueeze(-1), I + K_raw, R)


def mat_to_axis_angle_np(R: np.ndarray) -> np.ndarray:
    """Vectorized numpy SO(3) (..., 3, 3) -> axis-angle (..., 3) via singularity-free quaternion."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    return Rotation.from_matrix(Rf).as_rotvec().reshape(shape + (3,))


def mat_to_axis_angle_torch(R: torch.Tensor) -> torch.Tensor:
    """Differentiable-safe rotation matrix -> axis-angle (uses trace + skew, clamped)."""
    # For final export or regularization
    tr = torch.clamp((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(tr)
    skew = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], dim=-1)
    sin_t = torch.sin(theta).unsqueeze(-1)
    small = theta.unsqueeze(-1) < 1e-4
    scale = torch.where(small, torch.full_like(sin_t, 0.5), theta.unsqueeze(-1) / torch.clamp(2.0 * sin_t, min=1e-6))
    return skew * scale


def swing_twist_angles_torch(R: torch.Tensor, axis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (twist_angle_rad, swing_angle_rad) of SO(3) batch (..., 3, 3) around unit axis (3,)."""
    # Exact quaternion extraction via matrix -> (w, x, y, z) using branchless positive trace/diag
    u = F.normalize(axis, dim=-1)
    # Transform vector u by R: Ru = R @ u
    Ru = torch.einsum("...ij,j->...i", R, u)
    cos_swing = torch.clamp(torch.sum(u * Ru, dim=-1), -1.0 + 1e-7, 1.0 - 1e-7)
    swing_ang = torch.acos(cos_swing)

    # Convert R to quaternion (w, xyz) via Shepperd's method
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    # 4 candidates
    q0 = torch.stack([t0, R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], dim=-1)
    q1 = torch.stack([R[..., 2, 1] - R[..., 1, 2], t1, R[..., 0, 1] + R[..., 1, 0], R[..., 0, 2] + R[..., 2, 0]], dim=-1)
    q2 = torch.stack([R[..., 0, 2] - R[..., 2, 0], R[..., 0, 1] + R[..., 1, 0], t2, R[..., 1, 2] + R[..., 2, 1]], dim=-1)
    q3 = torch.stack([R[..., 1, 0] - R[..., 0, 1], R[..., 0, 2] + R[..., 2, 0], R[..., 1, 2] + R[..., 2, 1], t3], dim=-1)

    ts = torch.stack([t0, t1, t2, t3], dim=-1)
    best = torch.argmax(ts, dim=-1, keepdim=True)  # (..., 1)
    qs = torch.stack([q0, q1, q2, q3], dim=-2)     # (..., 4, 4)
    q = torch.gather(qs, -2, best.unsqueeze(-1).expand(*best.shape[:-1], 1, 4)).squeeze(-2)
    q = F.normalize(q, dim=-1, eps=1e-8)

    w = q[..., 0]
    proj = torch.sum(q[..., 1:] * u, dim=-1)
    # Twist angle phi = 2 * atan2(proj, w) in [-pi, pi]
    # Keep sign consistent when w < 0 so atan2 uses double-cover smoothly
    sgn = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w))
    twist_ang = 2.0 * torch.atan2(proj * sgn, w * sgn)
    return twist_ang, swing_ang


def mat_geodesic_angle_torch(ra: torch.Tensor, rb: torch.Tensor) -> torch.Tensor:
    """Angle in radians between rotation matrices (..., 3, 3)."""
    tr = torch.sum(ra * rb, dim=(-2, -1))
    return torch.acos(torch.clamp((tr - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7))


# ---------------------------------------------------------------------------
# Fast SOMA Body-23 & Public-78 FK Spec (extracted from live SOMALayer)
# ---------------------------------------------------------------------------

@dataclass
class SOMARestSpec:
    public_names: list[str]
    public_parents: list[int]
    body23_to_pub: list[int]          # length 23, indices into public 78
    pub_to_body23: dict[int, int]
    scale_param_names: list[str]
    scale_param_segments: list[tuple[str, str]]
    body_scale_indices: list[int]     # 12 indices into scale_params (60,)
    # All tensors on CPU float32; call .to(device) via helper
    t_pose_orient: torch.Tensor       # (78, 3, 3)
    t_pose_orient_parent_T: torch.Tensor  # (78, 3, 3)
    rest_world_pos_m: torch.Tensor    # (78, 3) meters, Hips at origin (0,0,0)
    rest_world_rot: torch.Tensor      # (78, 3, 3)
    rest_local_t_m: torch.Tensor      # (78, 3) meters (Root->Hips is 0)
    body23_orient: torch.Tensor       # (23, 3, 3)
    body23_orient_pT: torch.Tensor    # (23, 3, 3)
    body23_local_t_m: torch.Tensor    # (23, 3) meters (Hips is 0)
    body23_rest_world_m: torch.Tensor # (23, 3) meters
    body23_rest_world_rot: torch.Tensor  # (23, 3, 3)
    body23_scale_map: list[tuple[int, int]]  # (scale_idx_in_60, body23_child_idx)
    soma_rest_height_m: float
    soma_rest_min_y_m: float
    soma_hips_rest_y_m: float
    foot_dir_l: np.ndarray            # unit LeftFoot->LeftToeBase in rest pose
    foot_dir_r: np.ndarray
    n_id: int = 128
    _dev_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )


_CACHED_SPEC: SOMARestSpec | None = None


def build_soma_rest_spec(device: str = "cpu") -> SOMARestSpec:
    """Extract canonical SOMA neutral rest geometry directly from SOMALayer."""
    global _CACHED_SPEC
    if _CACHED_SPEC is not None:
        return _CACHED_SPEC

    from soma import SOMALayer
    from soma.geometry.rig_utils import precompute_joint_orient

    layer = SOMALayer(identity_model_type="soma", device=device, lod="xlo", correctives_model_path=None)
    pub_names = list(layer.public_joint_names)
    pub_idx_map = {n: i for i, n in enumerate(pub_names)}
    pub_parents = [int(p) for p in layer.public_joint_parent_ids]
    n_id = int(layer.identity_model.num_identity_coeffs)

    with torch.no_grad():
        layer.prepare_identity(torch.zeros(1, n_id, device=device))
        out0 = layer.pose(
            poses=torch.zeros(1, 77, 3, device=device),
            transl=torch.zeros(1, 3, device=device),
            apply_correctives=False,
        )
    tf0 = out0["transforms"][0].detach().cpu().float()  # (78, 4, 4) meters, Hips at (0,0,0)
    v0 = out0["vertices"][0].detach().cpu().float()     # (V, 3) meters
    rest_world_pos = tf0[:, :3, 3]
    rest_world_rot = tf0[:, :3, :3]

    # Local rest offsets from transforms
    rest_local_t = torch.zeros_like(rest_world_pos)
    for j in range(1, 78):
        p = pub_parents[j]
        if j == 1:
            rest_local_t[j] = torch.zeros(3)
        else:
            diff = rest_world_pos[j] - rest_world_pos[p]
            rest_local_t[j] = rest_world_rot[p].T @ diff

    # Public joint orient directly from zero-pose transforms (matches SOMALayer absolute_pose=False)
    parents_t = torch.tensor(pub_parents, dtype=torch.long)
    orient, orient_pT = precompute_joint_orient(tf0, parents_t)

    # Compact Body-23 indexing
    body23_to_pub = [pub_idx_map[n] for n in SOMA_BODY_23]
    pub_to_body23 = {pi: bi for bi, pi in enumerate(body23_to_pub)}
    b23_world_pos = rest_world_pos[body23_to_pub].clone()
    b23_world_rot = rest_world_rot[body23_to_pub].clone()
    b23_orient = orient[body23_to_pub].clone()
    b23_orient_pT = orient_pT[body23_to_pub].clone()
    b23_local_t = torch.zeros(23, 3, dtype=torch.float32)
    for bi in range(1, 23):
        bp = SOMA_BODY_23_PARENTS[bi]
        diff = b23_world_pos[bi] - b23_world_pos[bp]
        b23_local_t[bi] = b23_world_rot[bp].T @ diff

    # Scale param mapping
    sp_names = list(layer.scale_param_names)
    sp_segs = [tuple(s) for s in layer.scale_param_segments]
    sp_idx_map = {n: i for i, n in enumerate(sp_names)}
    body_scale_indices = [sp_idx_map[n] for n in BODY_SCALE_PARAM_NAMES]
    b23_idx_map = {n: i for i, n in enumerate(SOMA_BODY_23)}
    b23_scale_map = [
        (sp_idx_map[n], b23_idx_map[n])
        for n in BODY_SCALE_PARAM_NAMES
        if n in sp_idx_map and n in b23_idx_map
    ]

    fl = (b23_world_pos[b23_idx_map["LeftToeBase"]] - b23_world_pos[b23_idx_map["LeftFoot"]]).numpy()
    fr = (b23_world_pos[b23_idx_map["RightToeBase"]] - b23_world_pos[b23_idx_map["RightFoot"]]).numpy()
    fl = fl / max(np.linalg.norm(fl), 1e-8)
    fr = fr / max(np.linalg.norm(fr), 1e-8)

    rest_min_y = float(v0[:, 1].min().item())
    rest_max_y = float(v0[:, 1].max().item())

    _CACHED_SPEC = SOMARestSpec(
        public_names=pub_names,
        public_parents=pub_parents,
        body23_to_pub=body23_to_pub,
        pub_to_body23=pub_to_body23,
        scale_param_names=sp_names,
        scale_param_segments=sp_segs,
        body_scale_indices=body_scale_indices,
        t_pose_orient=orient,
        t_pose_orient_parent_T=orient_pT,
        rest_world_pos_m=rest_world_pos,
        rest_world_rot=rest_world_rot,
        rest_local_t_m=rest_local_t,
        body23_orient=b23_orient,
        body23_orient_pT=b23_orient_pT,
        body23_local_t_m=b23_local_t,
        body23_rest_world_m=b23_world_pos,
        body23_rest_world_rot=b23_world_rot,
        body23_scale_map=b23_scale_map,
        soma_rest_height_m=rest_max_y - rest_min_y,
        soma_rest_min_y_m=rest_min_y,
        soma_hips_rest_y_m=-rest_min_y,
        foot_dir_l=fl.astype(np.float64),
        foot_dir_r=fr.astype(np.float64),
        n_id=n_id,
    )
    del layer
    return _CACHED_SPEC


def body23_fk_torch(
    rel_local_rots: torch.Tensor,
    transl: torch.Tensor,
    spec: SOMARestSpec,
    scale_params: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Body-23 SOMA FK from T-pose-relative local rotation matrices.

    Args:
        rel_local_rots: (..., 23, 3, 3) T-pose-relative local rotations (matches SOMALayer absolute_pose=False)
        transl:         (..., 3) Hips translation in meters
        spec:           SOMARestSpec
        scale_params:   Optional (60,) or (..., 60) bone scale ratios

    Returns:
        world_rots: (..., 23, 3, 3) absolute joint orientations (matching SOMALayer transforms[..., :3, :3])
        world_pos:  (..., 23, 3) world positions in meters
        world_rg_delta: (..., 23, 3, 3) canonical T-pose world rotation delta (world_rot @ orient^T)
    """
    device = rel_local_rots.device
    dtype = rel_local_rots.dtype
    batch_shape = rel_local_rots.shape[:-3]

    cache_key = (device, dtype)
    cached = spec._dev_cache.get(cache_key)
    if cached is None:
        cached = (
            spec.body23_orient.to(device=device, dtype=dtype),
            spec.body23_orient_pT.to(device=device, dtype=dtype),
            spec.body23_local_t_m.to(device=device, dtype=dtype),
        )
        spec._dev_cache[cache_key] = cached
    orient, orient_pT, local_t = cached

    if scale_params is not None:
        sp = scale_params.to(device=device, dtype=dtype)
        idx_map = {b_idx: s_idx for s_idx, b_idx in spec.body23_scale_map}
        if sp.ndim == 1:
            mults = [sp[idx_map[j]].expand(3) if j in idx_map else torch.ones(3, device=device, dtype=dtype) for j in range(23)]
            local_t = local_t * torch.stack(mults, dim=0)
        else:
            ones = torch.ones(*batch_shape, 1, device=device, dtype=dtype)
            mults = [sp[..., idx_map[j] : idx_map[j] + 1] if j in idx_map else ones for j in range(23)]
            local_t = local_t.expand(*batch_shape, 23, 3) * torch.stack(mults, dim=-2)

    # Convert T-pose-relative -> absolute local: R_abs = O_p^T @ R_rel @ O_j
    abs_local = torch.matmul(torch.matmul(orient_pT, rel_local_rots), orient)

    world_rots_list: list[torch.Tensor] = []
    world_pos_list: list[torch.Tensor] = []
    for j in range(23):
        p = SOMA_BODY_23_PARENTS[j]
        if p < 0:
            # Root is identity; Hips world rot = abs_local[0], world pos = transl
            world_rots_list.append(abs_local[..., 0, :, :])
            world_pos_list.append(transl)
        else:
            Rp = world_rots_list[p]
            Pp = world_pos_list[p]
            lj = local_t[..., j, :]
            world_rots_list.append(torch.matmul(Rp, abs_local[..., j, :, :]))
            world_pos_list.append(Pp + torch.einsum("...ij,...j->...i", Rp, lj))

    world_rots = torch.stack(world_rots_list, dim=-3)
    world_pos = torch.stack(world_pos_list, dim=-2)
    world_rg_delta = torch.matmul(world_rots, orient.transpose(-1, -2))
    return world_rots, world_pos, world_rg_delta


def body23_to_full77_aa(poses_b23_aa: np.ndarray, spec: SOMARestSpec) -> np.ndarray:
    """Embed (T, 23, 3) axis-angle poses into (T, 77, 3) SOMA poses (unmapped joints = 0)."""
    T = poses_b23_aa.shape[0]
    out = np.zeros((T, 77, 3), dtype=np.float32)
    for bi, pub_i in enumerate(spec.body23_to_pub):
        out[:, pub_i - 1] = poses_b23_aa[:, bi]
    return out


def full77_to_body23_aa(poses_77_aa: np.ndarray, spec: SOMARestSpec) -> np.ndarray:
    return poses_77_aa[:, [p - 1 for p in spec.body23_to_pub]].astype(np.float32)


def save_soma_clip_npz(
    out_path: str | Path,
    poses_77_aa: np.ndarray,
    transl: np.ndarray,
    scale_params: np.ndarray,
    spec: SOMARestSpec,
    extra_arrays: dict[str, Any] | None = None,
) -> None:
    """Save official NVlabs/SOMA-X compatible .npz (keep_root=False, T-pose-relative rotvec, meters)."""
    from soma.io import save_soma_npz

    T = poses_77_aa.shape[0]
    poses_78 = np.zeros((T, 78, 3), dtype=np.float32)
    poses_78[:, 1:] = poses_77_aa.astype(np.float32)
    id_coeffs = np.zeros((1, int(spec.n_id)), dtype=np.float32)
    sp = np.asarray(scale_params, dtype=np.float32).reshape(1, -1)
    j_orient = spec.t_pose_orient[1:].cpu().numpy().astype(np.float32)  # (77, 3, 3)

    save_soma_npz(
        out_path,
        poses=poses_78,
        transl=transl.astype(np.float32),
        joint_names=spec.public_names,
        identity_model_type="soma",
        identity_coeffs=id_coeffs,
        scale_params=sp,
        joint_orient=j_orient,
        unit="meters",
        keep_root=False,
        extra_arrays=extra_arrays,
    )


if __name__ == "__main__":
    spec = build_soma_rest_spec("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"SOMARestSpec OK: height={spec.soma_rest_height_m:.4f}m, hips_y={spec.soma_hips_rest_y_m:.4f}m, scales={len(spec.scale_param_names)}")
    # Verify exact FK equivalence vs SOMALayer.pose with random poses & scales!
    from soma import SOMALayer
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    layer = SOMALayer(identity_model_type="soma", device=dev, lod="xlo", correctives_model_path=None)
    sp = torch.ones(1, len(spec.scale_param_names), device=dev)
    for si in spec.body_scale_indices:
        sp[0, si] = 0.85 + 0.3 * torch.rand(1, device=dev).item()
    layer.prepare_identity(torch.zeros(1, 128, device=dev), sp)
    T = 16
    p23_aa = torch.randn(T, 23, 3, device=dev) * 0.4
    p77_aa = torch.zeros(T, 77, 3, device=dev)
    for bi, pi in enumerate(spec.body23_to_pub):
        p77_aa[:, pi - 1] = p23_aa[:, bi]
    tr = torch.randn(T, 3, device=dev) * 0.5
    with torch.no_grad():
        out = layer.pose(poses=p77_aa, transl=tr, apply_correctives=False)
        tf_ref = out["transforms"][:, spec.body23_to_pub]
        wr, wp, _ = body23_fk_torch(axis_angle_to_mat(p23_aa), tr, spec, scale_params=sp[0])
    pos_err_mm = (wp - tf_ref[:, :, :3, 3]).norm(dim=-1).max().item() * 1000.0
    rot_err = (wr - tf_ref[:, :, :3, :3]).abs().max().item()
    print(f"Equivalence check (with random scales): max_pos_err={pos_err_mm:.4f}mm, max_rot_err={rot_err:.6f}")
