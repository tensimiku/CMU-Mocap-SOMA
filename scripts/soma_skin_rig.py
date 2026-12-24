#!/usr/bin/env python3
"""Zero-CUDA, pure-NumPy 55-bone SOMA-X FK + procedural twist evaluator.

Matches `SOMALayer(identity_model_type='soma', lod='low', apply_correctives=False)`
including all 32 internal procedural twist joints (`aligned_x_swing_twist`), with
only `numpy` + `scipy` required at runtime.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def _q_normalize(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(n > eps, n, 1.0)
    out = q / safe
    ident = np.zeros_like(out)
    ident[..., 3] = 1.0
    return np.where(n > eps, out, ident)


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def _q_conj(q: np.ndarray) -> np.ndarray:
    return np.concatenate([-q[..., :3], q[..., 3:]], axis=-1)


def _q_twist_x(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Exact match to SOMA `quaternion_twist_angle_xyzw(q, axis=0)`."""
    qn = _q_normalize(q, eps=eps)
    sign = np.where(qn[..., 3:4] < 0.0, -1.0, 1.0)
    qs = qn * sign
    q_half = _q_normalize(np.concatenate([qs[..., :3], qs[..., 3:] + 1.0], axis=-1), eps=eps)
    return 4.0 * np.arctan2(q_half[..., 0], q_half[..., 3])


def _mat_to_q_xyzw(R: np.ndarray) -> np.ndarray:
    shape = R.shape[:-2]
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()  # xyzw
    return q.reshape(shape + (4,)).astype(np.float64)


def _rot_x(angles: np.ndarray) -> np.ndarray:
    c = np.cos(angles)
    s = np.sin(angles)
    z = np.zeros_like(angles)
    o = np.ones_like(angles)
    return np.stack([
        np.stack([o, z, z], axis=-1),
        np.stack([z, c, -s], axis=-1),
        np.stack([z, s, c], axis=-1),
    ], axis=-2)


def _rot_y(angles: np.ndarray) -> np.ndarray:
    c = np.cos(angles)
    s = np.sin(angles)
    z = np.zeros_like(angles)
    o = np.ones_like(angles)
    return np.stack([
        np.stack([c, z, s], axis=-1),
        np.stack([z, o, z], axis=-1),
        np.stack([-s, z, c], axis=-1),
    ], axis=-2)


def _rot_z(angles: np.ndarray) -> np.ndarray:
    c = np.cos(angles)
    s = np.sin(angles)
    z = np.zeros_like(angles)
    o = np.ones_like(angles)
    return np.stack([
        np.stack([c, -s, z], axis=-1),
        np.stack([s, c, z], axis=-1),
        np.stack([z, z, o], axis=-1),
    ], axis=-2)


def is_procedural_rig(rig: Any) -> bool:
    return "n_bones" in rig and int(rig["n_bones"]) == 55 and "twist_parent_b23" in rig


def compute_soma_skin_matrices(
    rig: Any,
    poses77: np.ndarray,
    transl: np.ndarray,
    scale_params: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(M (T, n_bones, 3, 4) float32, wp_b23 (T, 23, 3) float32)` for LBS skinning.

    Supports both the upgraded 55-bone procedural-twist rig and legacy 23-bone rigs.
    """
    b23_to_77 = rig["body23_to_poses77"].astype(np.int32)
    b23_parents = rig["body23_parents"].astype(np.int32)
    b23_orient = rig["body23_orient"].astype(np.float32)
    b23_orient_pT = rig["body23_orient_pT"].astype(np.float32)
    b23_local_t = rig["body23_local_t_m"].astype(np.float32).copy()
    b23_rest_wp = rig["body23_rest_world_pos"].astype(np.float32)
    b23_rest_wR = rig["body23_rest_world_rot"].astype(np.float32)
    b23_scale_map = rig["body23_scale_map"].astype(np.int32)

    T = poses77.shape[0]
    sp = None
    if scale_params is not None:
        sp = scale_params.astype(np.float32).reshape(-1)
        for si, bi in b23_scale_map:
            b23_local_t[bi] *= sp[si]

    p23 = poses77[:, b23_to_77].astype(np.float32)  # (T, 23, 3)
    R_rel = Rotation.from_rotvec(p23.reshape(-1, 3)).as_matrix().astype(np.float32).reshape(T, 23, 3, 3)
    abs_loc = np.einsum("jab,tjbc,jcd->tjad", b23_orient_pT, R_rel, b23_orient)

    wR = np.empty((T, 23, 3, 3), dtype=np.float32)
    wp = np.empty((T, 23, 3), dtype=np.float32)
    for j in range(23):
        p = int(b23_parents[j])
        if p < 0:
            wR[:, j] = abs_loc[:, j]
            wp[:, j] = transl.astype(np.float32)
        else:
            wR[:, j] = np.einsum("tab,tbc->tac", wR[:, p], abs_loc[:, j])
            wp[:, j] = wp[:, p] + np.einsum("tab,b->ta", wR[:, p], b23_local_t[j])

    if not is_procedural_rig(rig):
        M_R = np.einsum("tjab,jcb->tjac", wR, b23_rest_wR)
        M_t = wp - np.einsum("tjab,jb->tja", M_R, b23_rest_wp)
        return np.concatenate([M_R, M_t[..., None]], axis=-1).astype(np.float32), wp

    # 32 procedural twist bones matching SOMA `aligned_x_swing_twist` exactly
    seg_start_b23 = rig["seg_start_b23"].astype(np.int32)    # (8,)
    seg_end_b23 = rig["seg_end_b23"].astype(np.int32)        # (8,)
    seg_parent_b23 = rig["seg_parent_b23"].astype(np.int32)  # (8,)
    seg_reverse = rig["seg_reverse_mask"].astype(bool)       # (8,)
    seg_align_q = rig["seg_bind_align_q"].astype(np.float64) # (8, 4) xyzw
    b23_bind_q = rig["b23_bind_q"].astype(np.float64)        # (23, 4) xyzw
    tw_param_mat = rig["tw_param_mat_b23"].astype(np.float64)  # (32, 23)
    tw_parent_b23 = rig["twist_parent_b23"].astype(np.int32)   # (32,)
    tw_base_loc_R = rig["twist_base_local_R"].astype(np.float64)  # (32, 3, 3)
    tw_base_loc_t = rig["twist_base_local_t"].astype(np.float64)  # (32, 3)
    tw_rest_wR = rig["twist_rest_world_rot"].astype(np.float32)   # (32, 3, 3)
    tw_rest_wp = rig["twist_rest_world_pos"].astype(np.float32)   # (32, 3)
    tw_axis_ids = rig["twist_axis_ids"].astype(np.int32)          # (32,)
    tw_axis_signs = rig["twist_axis_signs"].astype(np.float64)    # (32,)
    tw_scale_info = rig["twist_t_scale_info"].astype(np.float32)  # (32, 3): (scale_idx_or_-1, child_weight, 0)

    # Virtual aligned quaternions for (end, start, parent) of each of 8 segments
    wR64 = wR.astype(np.float64)
    q_all = _mat_to_q_xyzw(wR64)  # (T, 23, 4)

    def _virt(j_ids: np.ndarray) -> np.ndarray:
        q_cur = q_all[:, j_ids]                                   # (T, 8, 4)
        q_bi = _q_conj(b23_bind_q[j_ids])[None]                   # (1, 8, 4)
        q_al = seg_align_q[None]                                  # (1, 8, 4)
        return _q_normalize(_q_mul(_q_mul(q_cur, q_bi), q_al))

    q_end = _virt(seg_end_b23)
    q_start = _virt(seg_start_b23)
    q_par = _virt(seg_parent_b23)

    seg_loc_tw = _q_twist_x(_q_normalize(_q_mul(_q_conj(q_start), q_end)))     # (T, 8)
    seg_inh_tw = _q_twist_x(_q_normalize(_q_mul(_q_conj(q_par), q_start)))     # (T, 8)

    tw_vals = np.zeros((T, 23), dtype=np.float64)
    tw_vals[:, seg_end_b23] = seg_loc_tw
    if np.any(seg_reverse):
        tw_vals[:, seg_start_b23[seg_reverse]] = seg_inh_tw[:, seg_reverse]

    tw_angles = tw_vals @ tw_param_mat.T  # (T, 32)
    signed = tw_angles * tw_axis_signs[None]
    # Build twist helper rotation matrices (all X in SOMA, generalized for safety)
    if np.all(tw_axis_ids == 0):
        R_tw_hlp = _rot_x(signed)  # (T, 32, 3, 3)
    else:
        R_tw_hlp = np.empty((T, 32, 3, 3), dtype=np.float64)
        for ax, fn in ((0, _rot_x), (1, _rot_y), (2, _rot_z)):
            sel = tw_axis_ids == ax
            if np.any(sel):
                R_tw_hlp[:, sel] = fn(signed[:, sel])

    tw_loc_R = np.einsum("kij,tkjl->tkil", tw_base_loc_R, R_tw_hlp).astype(np.float32)  # (T, 32, 3, 3)

    # Local translation for twist joints: stays interpolated along scaled segment when scale_params != 1
    tw_loc_t = tw_base_loc_t.astype(np.float32).copy()
    if sp is not None:
        for k in range(32):
            si = int(round(float(tw_scale_info[k, 0])))
            if si >= 0:
                # Match SOMA's linear translation parameter interpolation: t = w * child_local_t_scaled
                tw_loc_t[k] *= sp[si]

    tw_wR = np.einsum("tkab,tkbc->tkac", wR[:, tw_parent_b23], tw_loc_R)
    tw_wp = wp[:, tw_parent_b23] + np.einsum("tkab,kb->tka", wR[:, tw_parent_b23], tw_loc_t)

    all_wR = np.concatenate([wR, tw_wR], axis=1)             # (T, 55, 3, 3)
    all_wp = np.concatenate([wp, tw_wp], axis=1)             # (T, 55, 3)
    all_rest_wR = np.concatenate([b23_rest_wR, tw_rest_wR], axis=0)  # (55, 3, 3)
    all_rest_wp = np.concatenate([b23_rest_wp, tw_rest_wp], axis=0)  # (55, 3)

    M_R = np.einsum("tjab,jcb->tjac", all_wR, all_rest_wR)
    M_t = all_wp - np.einsum("tjab,jb->tja", M_R, all_rest_wp)
    return np.concatenate([M_R, M_t[..., None]], axis=-1).astype(np.float32), wp


def skin_vertices_lbs(rig: Any, M_bones: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Skin `(T, V, 3)` vertices from `M_bones (T, n_bones, 3, 4)` in bounded-RAM chunks."""
    rv = rig["rest_vertices"].astype(np.float32)
    sj = rig["skin_joints"].astype(np.int32)
    sw = rig["skin_weights"].astype(np.float32)
    T = M_bones.shape[0]
    V = rv.shape[0]
    out = np.zeros((T, V, 3), dtype=np.float32)
    K = sj.shape[1]
    for s in range(0, T, max(1, chunk_size)):
        e = min(T, s + max(1, chunk_size))
        M_R = M_bones[s:e, :, :, :3]
        M_t = M_bones[s:e, :, :, 3]
        buf = np.zeros((e - s, V, 3), dtype=np.float32)
        for k in range(K):
            jk = sj[:, k]
            wk = sw[None, :, k : k + 1]
            buf += wk * (np.einsum("tvij,vj->tvi", M_R[:, jk], rv) + M_t[:, jk])
        out[s:e] = buf
    return out
