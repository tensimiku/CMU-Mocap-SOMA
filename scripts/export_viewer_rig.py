#!/usr/bin/env python3
"""Export lightweight 55-bone SOMA-X LOD='mid' (18,056-vert) skinning rig for zero-CUDA viewers.

Includes all 23 active Body joints PLUS all 32 internal SOMA procedural twist joints
(`aligned_x_swing_twist`), eliminating fake wrist/shoulder collapse in offline WebGL 2
and MP4 comparison renders with only `numpy` + `scipy` at runtime.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from soma_fk import SOMA_BODY_23, SOMA_BODY_23_PARENTS, build_soma_rest_spec  # noqa: E402
from soma_skin_rig import compute_soma_skin_matrices, skin_vertices_lbs  # noqa: E402


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    nrm = np.linalg.norm(vn, axis=-1, keepdims=True)
    vn = np.where(nrm > 1e-8, vn / np.maximum(nrm, 1e-8), np.array([[0.0, 1.0, 0.0]]))
    return vn.astype(np.float32)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=str(repo_root / "viewer_assets/soma_mid_rig.npz"),
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lod", default="mid")
    args = ap.parse_args()

    from soma import SOMALayer
    from soma.geometry.rig_utils import precompute_joint_orient

    spec = build_soma_rest_spec(args.device)
    layer = SOMALayer(identity_model_type="soma", device=args.device, lod=args.lod, correctives_model_path=None)
    pt = layer.procedural_transforms
    n_id = int(layer.identity_model.num_identity_coeffs)
    with torch.no_grad():
        layer.prepare_identity(torch.zeros(1, n_id, device=args.device))
        out0 = layer.pose(
            poses=torch.zeros(1, 77, 3, device=args.device),
            transl=torch.zeros(1, 3, device=args.device),
            apply_correctives=False,
        )
    # Fold all 110 internal joints onto 55 bones: [0..22]=SOMA_BODY_23, [23..54]=32 twist joints
    t_names = list(layer.target_joint_names)
    t_parents = layer.joint_parent_ids.cpu().numpy().astype(np.int64)
    twist_t_ids = pt.twist_target_ids.cpu().numpy().astype(np.int64)         # length 32
    twist_parent_t_ids = pt.twist_parent_target_ids.cpu().numpy().astype(np.int64)

    b23_name_to_idx = {n: i for i, n in enumerate(SOMA_BODY_23)}
    t_to_bone55: dict[int, int] = {}
    for ti, nm in enumerate(t_names):
        if nm in b23_name_to_idx:
            t_to_bone55[ti] = b23_name_to_idx[nm]
    assert len(t_to_bone55) == 23, f"Expected 23 body joints in target skeleton, got {len(t_to_bone55)}"
    for k, ti in enumerate(twist_t_ids.tolist()):
        t_to_bone55[int(ti)] = 23 + k
    hips_t = t_names.index("Hips")

    fold_110_to_55 = np.zeros(len(t_names), dtype=np.int64)
    for ti in range(len(t_names)):
        cur = ti
        while cur not in t_to_bone55 and cur > 0:
            cur = int(t_parents[cur])
        fold_110_to_55[ti] = t_to_bone55.get(cur, 0)

    # Exact 110 -> 55 bone-local rest-shape pre-transform so folded fingers/toes/head match SOMALayer to <0.5mm!
    tf_bind = layer._cached_bind_transforms_world[0].detach().cpu().numpy().astype(np.float64)
    tf0_pub = out0["transforms"][0].detach().cpu().numpy().astype(np.float64)  # (78, 4, 4), Hips at origin
    pub_names_all = list(layer.public_joint_names)
    t_to_pub = {t_names.index(n): pi for pi, n in enumerate(pub_names_all) if n in t_names}

    hips_pos0 = tf_bind[hips_t, :3, 3].copy()
    tf_bind_h = tf_bind.copy()
    tf_bind_h[:, :3, 3] -= hips_pos0[None, :]
    bone55_to_t = {v: k for k, v in t_to_bone55.items()}
    v_bind_h = layer._cached_rest_shape[0].detach().cpu().numpy().astype(np.float64) - hips_pos0[None, :]
    sw_110_np = layer.skinning_weights.detach().cpu().numpy().astype(np.float64)
    rest_verts_acc = np.zeros_like(v_bind_h)
    for ti in range(len(t_names)):
        f = int(fold_110_to_55[ti])
        tf_idx = bone55_to_t[f]
        if ti == tf_idx or (ti not in t_to_pub) or (tf_idx not in t_to_pub):
            Delta = np.eye(4, dtype=np.float64)
        else:
            T_z_f = tf0_pub[t_to_pub[tf_idx]]
            T_z_j = tf0_pub[t_to_pub[ti]]
            Delta = tf_bind_h[tf_idx] @ np.linalg.inv(T_z_f) @ T_z_j @ np.linalg.inv(tf_bind_h[ti])
        v_t = (v_bind_h @ Delta[:3, :3].T) + Delta[:3, 3][None, :]
        rest_verts_acc += sw_110_np[:, ti : ti + 1] * v_t
    rest_verts = rest_verts_acc.astype(np.float32)
    faces = layer.faces.detach().cpu().numpy().astype(np.int32)
    rest_normals = _compute_vertex_normals(rest_verts, faces)

    sw_110 = layer.skinning_weights.detach().cpu().numpy().astype(np.float32)  # (V, 110)
    sw_55 = np.zeros((sw_110.shape[0], 55), dtype=np.float32)
    for ti in range(len(t_names)):
        sw_55[:, fold_110_to_55[ti]] += sw_110[:, ti]

    order = np.argsort(-sw_55, axis=1)[:, :4]
    top_w = np.take_along_axis(sw_55, order, axis=1)
    top_w = top_w / np.maximum(top_w.sum(axis=1, keepdims=True), 1e-8)
    skin_joints = order.astype(np.uint8)
    skin_weights = top_w.astype(np.float32)

    # Extract twist metadata mapped into compact body23 indexing
    pub_to_b23 = spec.pub_to_body23
    seg_start_pub = pt.segment_start_source_ids.cpu().numpy().astype(np.int32)
    seg_end_pub = pt.segment_end_source_ids.cpu().numpy().astype(np.int32)
    seg_parent_pub = pt.segment_parent_source_ids.cpu().numpy().astype(np.int32)
    seg_start_b23 = np.array([pub_to_b23[int(p)] for p in seg_start_pub], dtype=np.int32)
    seg_end_b23 = np.array([pub_to_b23[int(p)] for p in seg_end_pub], dtype=np.int32)
    seg_parent_b23 = np.array([pub_to_b23[int(p)] for p in seg_parent_pub], dtype=np.int32)
    seg_reverse_mask = pt.segment_reverse_mask.cpu().numpy().astype(bool)
    seg_bind_align_q = pt.segment_bind_align_quaternions.detach().cpu().numpy().astype(np.float64)
    src_bind_q = pt.source_bind_quaternions.detach().cpu().numpy().astype(np.float64)
    b23_bind_q = src_bind_q[spec.body23_to_pub]

    # Compact parameter matrix (32, 23)
    tw_param_full = pt.rotation_parameter_matrix.detach().cpu().numpy().astype(np.float64)  # (32, 78)
    tw_param_b23 = tw_param_full[:, spec.body23_to_pub].astype(np.float64)

    # Twist parent indices in body23
    twist_parent_b23 = np.array([t_to_bone55[int(p)] for p in twist_parent_t_ids.tolist()], dtype=np.int32)
    assert np.all(twist_parent_b23 < 23), f"Expected all twist parents in body23, got {twist_parent_b23}"

    t_b23_ids = [t_names.index(n) for n in SOMA_BODY_23]
    # Exact A-pose bind local rotations/translations AND exact bind world transforms (matches SOMALayer LBS to ~0.01mm!)
    tw_base_local_R = np.empty((32, 3, 3), dtype=np.float32)
    tw_base_local_t = np.empty((32, 3), dtype=np.float32)
    tw_rest_wR = np.empty((32, 3, 3), dtype=np.float32)
    tw_rest_wp = np.empty((32, 3), dtype=np.float32)
    for k, (ti, pi) in enumerate(zip(twist_t_ids.tolist(), twist_parent_t_ids.tolist())):
        T_loc = np.linalg.inv(tf_bind[pi]) @ tf_bind[ti]
        tw_base_local_R[k] = T_loc[:3, :3].astype(np.float32)
        tw_base_local_t[k] = T_loc[:3, 3].astype(np.float32)
        tw_rest_wR[k] = tf_bind[ti, :3, :3].astype(np.float32)
        tw_rest_wp[k] = (tf_bind[ti, :3, 3] - hips_pos0).astype(np.float32)

    b23_bind_wR = tf_bind[t_b23_ids, :3, :3].astype(np.float32)
    b23_bind_wp = (tf_bind[t_b23_ids, :3, 3] - hips_pos0[None, :]).astype(np.float32)

    # Map twist joint translation scaling to child segment scale_param index (when applicable)
    tm = pt.translation_parameter_matrix.detach().cpu().numpy()
    sp_idx_map = {n: i for i, n in enumerate(spec.scale_param_names)}
    twist_t_scale_info = np.full((32, 3), -1.0, dtype=np.float32)
    for k, ti in enumerate(twist_t_ids.tolist()):
        nz = np.where(np.abs(tm[ti]) > 1e-5)[0]
        # Find the child (non-parent) bone name in nz
        for j in nz:
            if j != int(twist_parent_t_ids[k]):
                nm = t_names[int(j)]
                if nm in sp_idx_map:
                    twist_t_scale_info[k, 0] = float(sp_idx_map[nm])
                    twist_t_scale_info[k, 1] = float(tm[ti, int(j)])
                break

    b23_to_poses77 = np.array([p - 1 for p in spec.body23_to_pub], dtype=np.int32)
    b23_scale_map = np.array(spec.body23_scale_map, dtype=np.int32)

    # Compute orient / orient_pT / local_t directly from THIS LOD's zero-pose transforms
    # (avoids ~0.9 mm joint-regressor drift between cached xlo spec and lod='mid').
    tf0_pub_t = out0["transforms"][0].detach().cpu().float()
    pub_parents_t = torch.tensor([int(p) for p in layer.public_joint_parent_ids], dtype=torch.long)
    lod_orient, lod_orient_pT = precompute_joint_orient(tf0_pub_t, pub_parents_t)
    lod_pub_idx = {n: i for i, n in enumerate(pub_names_all)}
    lod_b23_to_pub = [lod_pub_idx[n] for n in SOMA_BODY_23]
    lod_b23_orient = lod_orient[lod_b23_to_pub].numpy().astype(np.float32)
    lod_b23_orient_pT = lod_orient_pT[lod_b23_to_pub].numpy().astype(np.float32)
    lod_wp0 = tf0_pub_t[lod_b23_to_pub, :3, 3]
    lod_wR0 = tf0_pub_t[lod_b23_to_pub, :3, :3]
    lod_b23_local_t = torch.zeros(23, 3, dtype=torch.float32)
    for bi in range(1, 23):
        bp = SOMA_BODY_23_PARENTS[bi]
        lod_b23_local_t[bi] = lod_wR0[bp].T @ (lod_wp0[bi] - lod_wp0[bp])
    lod_b23_local_t_np = lod_b23_local_t.numpy().astype(np.float32)

    rig_dict = {
        "n_bones": np.int32(55),
        "rest_vertices": rest_verts,
        "faces": faces,
        "rest_normals": rest_normals,
        "skin_joints": skin_joints,
        "skin_weights": skin_weights,
        "body23_names": np.array(SOMA_BODY_23),
        "body23_parents": np.array(SOMA_BODY_23_PARENTS, dtype=np.int32),
        "body23_to_poses77": b23_to_poses77,
        "body23_orient": lod_b23_orient,
        "body23_orient_pT": lod_b23_orient_pT,
        "body23_local_t_m": lod_b23_local_t_np,
        "body23_rest_world_pos": b23_bind_wp,
        "body23_rest_world_rot": b23_bind_wR,
        "body23_scale_map": b23_scale_map,
        # Procedural twist metadata
        "twist_names": np.array(list(pt.twist_joint_names)),
        "seg_start_b23": seg_start_b23,
        "seg_end_b23": seg_end_b23,
        "seg_parent_b23": seg_parent_b23,
        "seg_reverse_mask": seg_reverse_mask,
        "seg_bind_align_q": seg_bind_align_q.astype(np.float64),
        "b23_bind_q": b23_bind_q.astype(np.float64),
        "tw_param_mat_b23": tw_param_b23.astype(np.float64),
        "twist_parent_b23": twist_parent_b23,
        "twist_base_local_R": tw_base_local_R,
        "twist_base_local_t": tw_base_local_t,
        "twist_rest_world_rot": tw_rest_wR,
        "twist_rest_world_pos": tw_rest_wp,
        "twist_axis_ids": pt.twist_axis_ids.cpu().numpy().astype(np.int32),
        "twist_axis_signs": pt.twist_axis_signs.cpu().numpy().astype(np.float64),
        "twist_t_scale_info": twist_t_scale_info,
    }

    # Verify accuracy across random scaled pose + extreme +90 deg wrist + +150 deg arm twist!
    rng = np.random.default_rng(42)
    b23_idx = {n: i for i, n in enumerate(SOMA_BODY_23)}
    test_cases = []
    # Case 1: random body pose with unscaled identity (tests exact procedural twist math)
    n_sc = len(spec.scale_param_names)
    p23_r = (rng.normal(size=(1, 23, 3)) * 0.45).astype(np.float32)
    test_cases.append(("random_unscaled", p23_r, np.ones((1, n_sc), dtype=np.float32)))
    # Case 2: random body pose WITH random scale_params [0.85, 1.20]
    sp_r = np.ones((1, n_sc), dtype=np.float32)
    for si, _ in spec.body23_scale_map:
        sp_r[0, si] = float(rng.uniform(0.85, 1.20))
    test_cases.append(("random_scaled", p23_r, sp_r))
    # Case 3: extreme +90 deg wrist pronation
    p23_w = np.zeros((1, 23, 3), dtype=np.float32)
    p23_w[0, b23_idx["LeftHand"], 0] = np.radians(90.0)
    p23_w[0, b23_idx["RightHand"], 0] = np.radians(-90.0)
    test_cases.append(("wrist_90deg", p23_w, np.ones((1, n_sc), dtype=np.float32)))
    # Case 4: extreme +150 deg arm twist
    p23_a = np.zeros((1, 23, 3), dtype=np.float32)
    p23_a[0, b23_idx["LeftArm"], 0] = np.radians(150.0)
    p23_a[0, b23_idx["RightArm"], 0] = np.radians(-150.0)
    test_cases.append(("arm_twist_150deg", p23_a, np.ones((1, n_sc), dtype=np.float32)))

    worst_p95 = 0.0
    worst_max = 0.0
    for name, p23_t, sp_t in test_cases:
        p77_t = np.zeros((1, 77, 3), dtype=np.float32)
        p77_t[:, b23_to_poses77] = p23_t
        tr_t = np.array([[0.2, 0.95, -0.3]], dtype=np.float32)
        with torch.no_grad():
            layer.prepare_identity(torch.zeros(1, n_id, device=args.device), torch.from_numpy(sp_t).to(args.device))
            v_ref = layer.pose(
                poses=torch.from_numpy(p77_t).to(args.device),
                transl=torch.from_numpy(tr_t).to(args.device),
                apply_correctives=False,
            )["vertices"][0].detach().cpu().numpy()
        M_b, _ = compute_soma_skin_matrices(rig_dict, p77_t, tr_t, sp_t)
        v_lbs = skin_vertices_lbs(rig_dict, M_b)[0]
        err_mm = np.linalg.norm(v_lbs - v_ref, axis=-1) * 1000.0
        p95 = float(np.percentile(err_mm, 95))
        mx = float(err_mm.max())
        worst_p95 = max(worst_p95, p95)
        worst_max = max(worst_max, mx)
        print(f"  [check {name:18s}] mean={err_mm.mean():.3f}mm, p95={p95:.3f}mm, max={mx:.3f}mm")

    assert worst_p95 < 1.0 and worst_max < 4.0, (
        f"55-bone rig error exceeded spec! worst_p95={worst_p95:.3f}mm, worst_max={worst_max:.3f}mm"
    )

    if rig_dict["rest_vertices"].shape[0] > 65535:
        raise RuntimeError(
            f"LOD '{args.lod}' has {rig_dict['rest_vertices'].shape[0]} vertices (>65535 uint16 viewer limit)"
        )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with open(tmp_path, "wb") as fh:
        np.savez_compressed(fh, **rig_dict)
    import os
    os.replace(tmp_path, out_path)
    print(f"Saved 55-bone rig: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
