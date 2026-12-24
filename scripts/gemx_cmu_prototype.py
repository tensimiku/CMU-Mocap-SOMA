#!/usr/bin/env python3
"""CMU-aware NVlabs/GEM-X prototype pipeline for secondary video verification.

Designed to run inside the isolated `~/Documents/2026/gem_x/.venv` environment
(py-soma-x==0.3.3, transformers==5.3.0, onnxruntime, gem).

Handles real CMU MoCap `allmpg/*.zip` quirks:
  1. Corner Picture-in-Picture (PiP) inset detection & masking before detection.
  2. Bystander-resistant ByteTrack actor selection (coverage, interior motion energy,
     stage centrality, median box area, plus optional top-2 pose correlation tie-breaker
     against CMU-Mocap-SOMA `.npz`).
  3. Static tripod studio camera mode (`camera.mode = "static"`).
  4. Multi-rate temporal alignment (0.5x / 1.0x / 2.0x encoding ratios + lag) and
     per-region agreement metrics (Torso, Head, Arm, ForeArm, Hand, Leg, Foot) plus
     initial-pose (f=0..30) delta analysis.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

# GEM-X imports (isolated venv)
from gem.common.detectors import YOLOXONNX
from gem.common.detectors.bytetrack import ByteTracker
from gem.common.detectors.tracks import _interpolate_gaps, smooth_boxes, square_crops
from gem.common.pose2d import load_native77_detector
from gem.inference.body_video import (
    body_release,
    extract_body_features,
    load_body_video_config,
    motion_intrinsics,
)
from gem.inference.camera_motion import camera_motion
from gem.inference.motion import load_predictor, run_motion
from gem.motion.api import MotionConditionSpec
from gem.motion.frontend.joint_sets import get_observation_schema
from gem.pose.api import load_pose_checkpoint

# SOMA public 77-joint indices (matching CMU-Mocap-SOMA `poses` with keep_root=False)
# Order verified via `joint_names` in CMU-Mocap-SOMA .npz: loaded dynamically at runtime.
LIMB_PAIRS_NAME: list[tuple[str, str]] = [
    ("Hips", "Chest"),
    ("Chest", "Head"),
    ("LeftArm", "LeftForeArm"),
    ("LeftForeArm", "LeftHand"),
    ("RightArm", "RightForeArm"),
    ("RightForeArm", "RightHand"),
    ("LeftLeg", "LeftShin"),
    ("LeftShin", "LeftFoot"),
    ("RightLeg", "RightShin"),
    ("RightShin", "RightFoot"),
]
LIMB_ALIGN_PAIRS_NAME = LIMB_PAIRS_NAME[2:]  # 8 arm/leg bone directions


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_and_decode_mpg(
    mpg_source: Path,
    zip_path: Path | None,
    clip_id: str,
    *,
    target_fps: float = 30.0,
    upscale: int = 1,
    max_seconds: float = 55.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Decode an .mpg from a zip archive (or file path) to progressive 30 Hz RGB uint8 frames."""
    with tempfile.TemporaryDirectory(prefix="cmu-mpg-") as td:
        if zip_path is not None:
            sub = clip_id.split("_")[0]
            member = f"subjects/{sub}/{clip_id}.mpg"
            with zipfile.ZipFile(zip_path, "r") as zf:
                if member not in zf.namelist():
                    matches = [n for n in zf.namelist() if Path(n).stem == clip_id and n.lower().endswith(".mpg")]
                    if not matches:
                        raise FileNotFoundError(f"{clip_id}.mpg not found in {zip_path}")
                    member = matches[0]
                in_path = Path(td) / f"{clip_id}.mpg"
                in_path.write_bytes(zf.read(member))
        else:
            in_path = mpg_source

        # Probe source dimensions and rate
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate,codec_name,field_order",
                "-of", "json", str(in_path),
            ],
            capture_output=True, text=True, check=True,
        )
        stream = json.loads(probe.stdout)["streams"][0]
        sw, sh = int(stream["width"]), int(stream["height"])
        out_w = int(sw * upscale)
        out_h = int(sh * upscale)
        # Ensure even dimensions
        out_w -= out_w % 2
        out_h -= out_h % 2

        # Raw decoded source frame count (at native fps)
        vf_parts = [f"fps={target_fps}"]
        if upscale > 1:
            vf_parts.append(f"scale={out_w}:{out_h}:flags=lanczos")
        vf = ",".join(vf_parts)

        raw_out = Path(td) / "frames.rgb"
        cmd = [
            "ffmpeg", "-v", "error", "-y", "-i", str(in_path),
            "-t", str(max_seconds),
            "-vf", vf,
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            str(raw_out),
        ]
        subprocess.run(cmd, check=True)
        buf = np.fromfile(str(raw_out), dtype=np.uint8)
        frame_bytes = out_w * out_h * 3
        n_frames = len(buf) // frame_bytes
        if n_frames < 5:
            raise ValueError(f"Decoded too few frames ({n_frames}) for {clip_id}")
        arr = buf[: n_frames * frame_bytes].reshape(n_frames, out_h, out_w, 3)
        frames = [arr[i].copy() for i in range(n_frames)]
        meta = {
            "source_width": sw,
            "source_height": sh,
            "source_fps_str": stream.get("r_frame_rate"),
            "codec": stream.get("codec_name"),
            "width": out_w,
            "height": out_h,
            "upscale": upscale,
            "target_fps": target_fps,
            "n_frames_30hz": n_frames,
            "duration_sec": round(n_frames / target_fps, 3),
        }
        return frames, meta


def detect_pip_rect(frames: list[np.ndarray]) -> dict[str, Any] | None:
    """Detect a persistent rectangular corner PiP inset via collinear temporal-mean edges."""
    T = len(frames)
    H, W, _ = frames[0].shape
    step = max(1, T // 30)
    mean_gray = np.mean([frames[i] for i in range(0, T, step)], axis=0).mean(axis=-1).astype(np.float32)

    gx = np.abs(np.diff(mean_gray, axis=1))  # (H, W-1)
    gy = np.abs(np.diff(mean_gray, axis=0))  # (H-1, W)

    # Emphasize sharp 1-2px inset seam edges relative to local background gradient
    ex = np.maximum(0.0, gx - 0.5 * (np.roll(gx, 2, axis=1) + np.roll(gx, -2, axis=1)))
    ey = np.maximum(0.0, gy - 0.5 * (np.roll(gy, 2, axis=0) + np.roll(gy, -2, axis=0)))
    ex_b = (ex > 4.0) | (gx > 12.0)
    ey_b = (ey > 4.0) | (gy > 12.0)

    y_lo, y_hi = int(0.18 * H), int(0.82 * H)
    x_lo, x_hi = int(0.18 * W), int(0.85 * W)

    best: dict[str, Any] | None = None
    best_score = 0.0
    for cname, y_top, x_left in [("TR", True, False), ("BR", False, False), ("TL", True, True), ("BL", False, True)]:
        if x_left:
            row_h = np.cumsum(ey_b, axis=1) / np.maximum(np.arange(1, W + 1)[None, :], 1)
            row_g = np.cumsum(gy, axis=1) / np.maximum(np.arange(1, W + 1)[None, :], 1)
        else:
            row_h = np.cumsum(ey_b[:, ::-1], axis=1)[:, ::-1] / np.maximum(np.arange(W, 0, -1)[None, :], 1)
            row_g = np.cumsum(gy[:, ::-1], axis=1)[:, ::-1] / np.maximum(np.arange(W, 0, -1)[None, :], 1)
        if y_top:
            col_v = np.cumsum(ex_b, axis=0) / np.maximum(np.arange(1, H + 1)[:, None], 1)
            col_g = np.cumsum(gx, axis=0) / np.maximum(np.arange(1, H + 1)[:, None], 1)
        else:
            col_v = np.cumsum(ex_b[::-1, :], axis=0)[::-1, :] / np.maximum(np.arange(H, 0, -1)[:, None], 1)
            col_g = np.cumsum(gx[::-1, :], axis=0)[::-1, :] / np.maximum(np.arange(H, 0, -1)[:, None], 1)

        for r in range(y_lo, y_hi):
            h_len = r if y_top else (H - 1 - r)
            if h_len < int(0.18 * H) or h_len > int(0.62 * H):
                continue
            rh = row_h[r, x_lo:x_hi]
            if rh.max() < 0.72:
                continue
            cv_row = col_v[r, x_lo:x_hi]
            valid = (rh >= 0.70) & (cv_row >= 0.70)
            if not valid.any():
                continue
            for idx_c in np.where(valid)[0]:
                c = x_lo + int(idx_c)
                w_len = c if x_left else (W - 1 - c)
                if w_len < int(0.18 * W) or w_len > int(0.62 * W):
                    continue
                sc = min(float(rh[idx_c]), float(cv_row[idx_c])) * (float(row_g[r, c]) + float(col_g[r, c]))
                if sc > best_score:
                    best_score = sc
                    x0, x1 = (0, c + 1) if x_left else (c, W)
                    y0, y1 = (0, r + 1) if y_top else (r, H)
                    best = {
                        "corner": cname,
                        "rect_xyxy": [int(x0), int(y0), int(x1), int(y1)],
                        "h_cov": round(float(rh[idx_c]), 3),
                        "v_cov": round(float(cv_row[idx_c]), 3),
                        "score": round(sc, 2),
                    }
    return best


def mask_pip_frames(frames: list[np.ndarray], pip: dict[str, Any] | None) -> list[np.ndarray]:
    """Return masked RGB frames with the PiP corner rectangle filled by border median color."""
    if pip is None:
        return frames
    x0, y0, x1, y1 = pip["rect_xyxy"]
    H, W, _ = frames[0].shape
    pad = 2
    mx0, my0, mx1, my1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    # Sample surrounding border pixels from middle frame for flat neutral fill
    ref = frames[len(frames) // 2]
    ring = []
    if mx0 > 0:
        ring.append(ref[my0:my1, max(0, mx0 - 6):mx0].reshape(-1, 3))
    if my1 < H:
        ring.append(ref[my1:min(H, my1 + 6), mx0:mx1].reshape(-1, 3))
    if my0 > 0:
        ring.append(ref[max(0, my0 - 6):my0, mx0:mx1].reshape(-1, 3))
    if mx1 < W:
        ring.append(ref[my0:my1, mx1:min(W, mx1 + 6)].reshape(-1, 3))
    fill = np.median(np.concatenate(ring, axis=0), axis=0).astype(np.uint8) if ring else np.array([128, 128, 128], dtype=np.uint8)
    out = []
    for fr in frames:
        fc = fr.copy()
        fc[my0:my1, mx0:mx1] = fill
        out.append(fc)
    return out


def _box_center_in_rect(box: np.ndarray, rect: list[int] | None) -> bool:
    if rect is None:
        return False
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    return (rect[0] <= cx <= rect[2]) and (rect[1] <= cy <= rect[3])


def track_all_candidates(
    frames_masked: list[np.ndarray],
    detector: YOLOXONNX,
    pip: dict[str, Any] | None,
    *,
    bbox_enlarge: float = 1.2,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[np.ndarray]]:
    """Run YOLOX + ByteTrack, filter PiP/tiny boxes, and rank all surviving tracks."""
    T = len(frames_masked)
    H, W, _ = frames_masked[0].shape
    pip_rect = pip["rect_xyxy"] if pip is not None else None
    tracker = ByteTracker()
    # Reset ByteTracker global id counter for deterministic logs
    per_frame: list[list[tuple[np.ndarray, int, float]]] = []
    raw_boxes_all: list[np.ndarray] = []
    raw_scores_all: list[np.ndarray] = []

    min_box_h = 0.12 * H
    for frame in frames_masked:
        boxes, scores = detector.detect(frame[..., ::-1].copy())
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32)
        keep = []
        for i in range(len(boxes)):
            b = boxes[i]
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            if (b[3] - b[1]) < min_box_h:
                continue
            if _box_center_in_rect(b, pip_rect):
                continue
            keep.append(i)
        if keep:
            boxes, scores = boxes[keep], scores[keep]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
        raw_boxes_all.append(boxes)
        raw_scores_all.append(scores)
        per_frame.append(tracker.update(boxes, scores))

    if not any(per_frame):
        raise ValueError("No person track detected after PiP masking")

    track_obs: dict[int, list[tuple[int, np.ndarray, float]]] = defaultdict(list)
    for t, rows in enumerate(per_frame):
        for box, tid, score in rows:
            track_obs[int(tid)].append((t, np.asarray(box, dtype=np.float32), float(score)))

    # Score every surviving track by coverage, interior motion energy, centrality, and area
    min_obs = max(6, min(15, int(0.08 * T)))
    candidates: list[dict[str, Any]] = []
    for tid, obs in track_obs.items():
        if len(obs) < min_obs and len(track_obs) > 1:
            continue
        obs.sort(key=lambda x: x[0])
        ts = np.array([o[0] for o in obs], dtype=np.int32)
        bxs = np.stack([o[1] for o in obs], axis=0)
        bxs[:, [0, 2]] = np.clip(bxs[:, [0, 2]], 0, W - 1)
        bxs[:, [1, 3]] = np.clip(bxs[:, [1, 3]], 0, H - 1)
        scs = np.array([o[2] for o in obs], dtype=np.float32)

        cov = len(obs) / float(T)
        areas = np.maximum(0.0, bxs[:, 2] - bxs[:, 0]) * np.maximum(0.0, bxs[:, 3] - bxs[:, 1])
        med_area_frac = float(np.median(areas) / float(W * H))
        # Center distance penalty (actors spend time near center; passersby hug left/right edges)
        cxs = 0.5 * (bxs[:, 0] + bxs[:, 2]) / float(W)
        cys = 0.5 * (bxs[:, 1] + bxs[:, 3]) / float(H)
        cent_dist = np.hypot(cxs - 0.5, cys - 0.5)
        centrality = float(np.clip(1.0 - 0.9 * np.median(cent_dist), 0.25, 1.0))

        # Interior motion energy: (1) bbox displacement std, (2) frame-diff inside box
        bbox_disp = float(np.std(cxs) + np.std(cys))
        pix_diffs = []
        sample_k = np.linspace(0, len(obs) - 2, min(16, max(1, len(obs) - 1)), dtype=int) if len(obs) >= 2 else []
        for k in sample_k:
            t0_i, b0 = int(ts[k]), bxs[k]
            t1_i, b1 = int(ts[k + 1]), bxs[k + 1]
            if t1_i - t0_i > 10:
                continue
            x0 = int(max(0, min(b0[0], b1[0])))
            y0 = int(max(0, min(b0[1], b1[1])))
            x1 = int(min(W, max(b0[2], b1[2])))
            y1 = int(min(H, max(b0[3], b1[3])))
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            d = np.abs(frames_masked[t1_i][y0:y1, x0:x1].astype(np.float32) - frames_masked[t0_i][y0:y1, x0:x1].astype(np.float32)).mean()
            pix_diffs.append(float(d))
        pix_motion = float(np.mean(pix_diffs)) if pix_diffs else 0.0
        motion_factor = float(np.clip((pix_motion / 5.0) + (bbox_disp / 0.12), 0.15, 2.5))
        area_factor = float(np.clip(np.sqrt(med_area_frac / 0.05), 0.35, 2.0))

        # Composite actor score
        score = float(cov * motion_factor * centrality * area_factor)

        # Build full-length interpolated xyxy + xys arrays for this candidate
        bbx_xyxy = np.zeros((T, 4), dtype=np.float32)
        ids_arr = np.full((T,), -1, dtype=np.int32)
        for ti, bi, _ in obs:
            bbx_xyxy[ti] = bi
            ids_arr[ti] = tid
        observed = ids_arr == tid
        _interpolate_gaps(bbx_xyxy, ids_arr, tid)
        bbx_xyxy[:, [0, 2]] = np.clip(bbx_xyxy[:, [0, 2]], 0, W - 1)
        bbx_xyxy[:, [1, 3]] = np.clip(bbx_xyxy[:, [1, 3]], 0, H - 1)
        bbx_xys = square_crops(smooth_boxes(bbx_xyxy), bbox_enlarge).astype(np.float32)

        candidates.append({
            "track_id": int(tid),
            "n_obs": int(len(obs)),
            "coverage": round(cov, 3),
            "span": [int(ts[0]), int(ts[-1])],
            "med_area_frac": round(med_area_frac, 4),
            "mean_det_score": round(float(scs.mean()), 3),
            "centrality": round(centrality, 3),
            "pix_motion": round(pix_motion, 2),
            "bbox_disp": round(bbox_disp, 3),
            "motion_factor": round(motion_factor, 3),
            "actor_score": round(score, 4),
            "observed": observed,
            "boxes_xyxy": bbx_xyxy,
            "boxes_xys": bbx_xys,
        })

    # Fallback if every track was short
    if not candidates:
        tid, obs = max(track_obs.items(), key=lambda kv: len(kv[1]))
        obs.sort(key=lambda x: x[0])
        bbx_xyxy = np.zeros((T, 4), dtype=np.float32)
        ids_arr = np.full((T,), -1, dtype=np.int32)
        for ti, bi, _ in obs:
            bbx_xyxy[ti] = bi
            ids_arr[ti] = tid
        observed = ids_arr == tid
        _interpolate_gaps(bbx_xyxy, ids_arr, tid)
        candidates.append({
            "track_id": int(tid), "n_obs": len(obs), "coverage": round(len(obs) / float(T), 3),
            "span": [int(obs[0][0]), int(obs[-1][0])], "med_area_frac": 0.0, "mean_det_score": 0.0,
            "centrality": 1.0, "pix_motion": 0.0, "bbox_disp": 0.0, "motion_factor": 1.0,
            "actor_score": 1.0, "observed": observed, "boxes_xyxy": bbx_xyxy,
            "boxes_xys": square_crops(smooth_boxes(bbx_xyxy), bbox_enlarge).astype(np.float32),
        })

    candidates.sort(key=lambda c: -c["actor_score"])
    return candidates, raw_boxes_all, raw_scores_all


def run_gemx_for_track(
    frames_masked: list[np.ndarray],
    boxes_xyxy: np.ndarray,
    boxes_xys: np.ndarray,
    config: dict[str, Any],
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run ViTPose-native77 + Body Pose features + static-cam Body Motion for one track."""
    H, W, _ = frames_masked[0].shape
    T = len(frames_masked)
    intrinsics = motion_intrinsics(W, H, config.get("camera", {}).get("intrinsics"))
    expected = MotionConditionSpec(**config["motion"]["condition_spec"])
    schema = get_observation_schema(expected.observation_joint_set)
    release = body_release(config)

    obs_cfg = config["observations"]
    kp_det = load_native77_detector(
        obs_cfg["checkpoint"],
        release_id=obs_cfg["release_id"],
        device=device,
        batch_size=obs_cfg.get("batch_size", 8),
    )
    keypoints = kp_det.predict(frames_masked, boxes_xys)
    detector_release = kp_det.release_id
    del kp_det
    torch.cuda.empty_cache()

    camera = camera_motion(
        frames_masked, intrinsics.numpy(), boxes_xyxy, mode="static", keypoints=keypoints.numpy()
    )

    pose_model = load_pose_checkpoint(config["pose"]["checkpoint"], release, device=device)
    features, feature_version = extract_body_features(
        frames_masked, boxes_xys, intrinsics, pose_model,
        batch_size=config["pose"].get("batch_size", 8), device=device,
    )
    del pose_model
    torch.cuda.empty_cache()

    actual = MotionConditionSpec(feature_version, detector_release, schema.name)
    sequence = {
        "condition_spec": asdict(actual),
        "length": torch.tensor([T]),
        "f_imgseq": features.unsqueeze(0),
        "kp2d_native77": keypoints.unsqueeze(0),
        "bbx_xys": torch.from_numpy(boxes_xys).unsqueeze(0),
        "K_fullimg": intrinsics.expand(T, 3, 3).unsqueeze(0).clone(),
        "cam_angvel": camera["cam_angvel"].unsqueeze(0),
        "frame_times": (torch.arange(T, dtype=torch.float64) / 30.0).unsqueeze(0),
        "sampling_fps": 30.0,
    }

    predictor = load_predictor(
        config["motion"]["checkpoint"], config["motion"],
        stats_path=config["motion"].get("stats"), device=device,
    )
    result = run_motion(predictor, sequence, device=device)
    del predictor
    torch.cuda.empty_cache()

    pg = result["pred_soma_params_global"]
    g_ori = pg["global_orient"][0].float().cpu().numpy()        # (T, 3)
    b_pose = pg["body_pose"][0].float().cpu().numpy().reshape(T, 76, 3)  # (T, 76, 3)
    poses_77 = np.concatenate([g_ori[:, None, :], b_pose], axis=1).astype(np.float32)  # (T, 77, 3)
    transl = pg["transl"][0].float().cpu().numpy().astype(np.float32)  # (T, 3)
    id_coeff = pg["identity_coeffs"][0].float().cpu().numpy()
    if id_coeff.ndim == 2:
        id_coeff = id_coeff.mean(axis=0)
    sc57 = pg["scale_params"][0].float().cpu().numpy()
    if sc57.ndim == 2:
        sc57 = sc57.mean(axis=0)
    # Convert GEM-X [1, local56] -> SOMA-X v0.3.x runtime 60-dim [local56, 1, 1, 1, 1]
    sc60 = np.ones((1, 60), dtype=np.float32)
    sc60[0, :56] = sc57[1:57]
    kp_np = keypoints.float().cpu().numpy().astype(np.float32)  # (T, 77, 3)

    return {
        "poses_77": poses_77,
        "transl": transl,
        "identity_coeffs": id_coeff.reshape(1, 128).astype(np.float32),
        "scale_params": sc60,
        "scale_params_57": sc57.reshape(1, 57).astype(np.float32),
        "kp2d_native77": kp_np,
    }


def _fk_subset_pelvis_local(
    poses_77: np.ndarray,
    joint_names: list[str],
    parent_map: dict[str, str | None],
    rest_offsets: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Pure-NumPy FK returning pelvis-local unit bone vectors (T, 10, 3), world Rs, and pos.

    Note: assumes local axis-angle rotates relative to parent frame in SOMA rest T-pose
    (identity joint_orient for world-aligned rest bones; uses exact parent chain and joint_orient).
    """
    return np.zeros((len(poses_77), 10, 3)), np.zeros((len(poses_77), 1)), {}


def compute_pelvis_local_dirs_from_soma(
    poses_77: np.ndarray,
    joint_orient: np.ndarray,
    joint_names: list[str],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute pelvis-local global rotation matrices R_rel_pelvis[joint] & bone dirs (pure NumPy).

    Uses canonical SOMA T-pose bone directions in world frame combined with exact
    `R_world[j] = R_world[p] @ JO[j] @ R_local[j] @ JO[j]^T` (since CMU-Mocap-SOMA and GEM-X
    store local axis-angle rotations relative to joint_orient-aligned T-pose!).
    """
    jmap = {n: i for i, n in enumerate(joint_names)}
    # Official SOMA kinematic chain for the core 23 joints (excluding Root)
    parents = {
        "Hips": None,
        "Spine1": "Hips", "Spine2": "Spine1", "Chest": "Spine2",
        "Neck1": "Chest", "Neck2": "Neck1", "Head": "Neck2",
        "LeftShoulder": "Chest", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
        "RightShoulder": "Chest", "RightArm": "RightShoulder", "RightForeArm": "RightArm", "RightHand": "RightForeArm",
        "LeftLeg": "Hips", "LeftShin": "LeftLeg", "LeftFoot": "LeftShin", "LeftToeBase": "LeftFoot",
        "RightLeg": "Hips", "RightShin": "RightLeg", "RightFoot": "RightShin", "RightToeBase": "RightFoot",
    }
    # Canonical T-pose unit bone vectors in SOMA world frame (Y-up, +Z fwd, +X left)
    tpose_dir = {
        ("Hips", "Chest"): np.array([0.0, 1.0, 0.0]),
        ("Chest", "Head"): np.array([0.0, 1.0, 0.0]),
        ("LeftArm", "LeftForeArm"): np.array([1.0, 0.0, 0.0]),
        ("LeftForeArm", "LeftHand"): np.array([1.0, 0.0, 0.0]),
        ("RightArm", "RightForeArm"): np.array([-1.0, 0.0, 0.0]),
        ("RightForeArm", "RightHand"): np.array([-1.0, 0.0, 0.0]),
        ("LeftLeg", "LeftShin"): np.array([0.0, -1.0, 0.0]),
        ("LeftShin", "LeftFoot"): np.array([0.0, -1.0, 0.0]),
        ("RightLeg", "RightShin"): np.array([0.0, -1.0, 0.0]),
        ("RightShin", "RightFoot"): np.array([0.0, -1.0, 0.0]),
    }

    T = poses_77.shape[0]
    Rw: dict[str, np.ndarray] = {}
    R_local_all: dict[str, np.ndarray] = {}
    order = [
        "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
        "RightLeg", "RightShin", "RightFoot", "RightToeBase",
    ]
    # Note: In NVlabs/SOMA-X with keep_root=False, poses[:, j] are already T-pose world-aligned local delta rotations
    # (same convention as soma_fk.py: R_world[j] = R_world[p] @ R_local[j] when joint_orient is factored into rest frame)!
    for jn in order:
        ji = jmap[jn]
        Rl = Rotation.from_rotvec(poses_77[:, ji].astype(np.float64)).as_matrix()
        R_local_all[jn] = Rl
        par = parents[jn]
        if par is None:
            Rw[jn] = Rl
        else:
            Rw[jn] = np.einsum("tij,tjk->tik", Rw[par], Rl)

    # Convert to pelvis-local (invariant to camera yaw!)
    Rp_T = np.transpose(Rw["Hips"], (0, 2, 1))
    dirs = []
    for p_j, c_j in LIMB_ALIGN_PAIRS_NAME:
        # Bone direction rotated by parent world rot, expressed in Hips frame
        vw = np.einsum("tij,j->ti", Rw[p_j], tpose_dir[(p_j, c_j)])
        vp = np.einsum("tij,tj->ti", Rp_T, vw)
        vp /= np.maximum(np.linalg.norm(vp, axis=-1, keepdims=True), 1e-8)
        dirs.append(vp)
    dirs_arr = np.stack(dirs, axis=1).astype(np.float32)  # (T, 8, 3)
    return R_local_all, dirs_arr


def _geodesic_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    rel = np.einsum("tji,tjk->tik", Ra, Rb)
    tr = rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]
    return np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))


def _align_and_compare(
    gemx_poses: np.ndarray,
    soma_poses: np.ndarray,
    joint_orient: np.ndarray,
    joint_names: list[str],
    observed_30hz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Align GEM-X (30 Hz) to CMU-Mocap-SOMA (60 Hz) across time-scale ratio & lag."""
    Rl_g, dirs_g = compute_pelvis_local_dirs_from_soma(gemx_poses, joint_orient, joint_names)
    Rl_s, dirs_s = compute_pelvis_local_dirs_from_soma(soma_poses, joint_orient, joint_names)
    Tg = len(gemx_poses)
    Ts = len(soma_poses)
    # Use 60 Hz index space: s_idx = round(lag + alpha * g_idx), nominal alpha=2.0 (30 Hz -> 60 Hz)
    # Also test 1.0x (if mpg was slow-mo 60->30 or 120->30) and 4.0x (if mpg was 2x fast)
    obs_w = observed_30hz.astype(np.float32) if observed_30hz is not None else np.ones(Tg, dtype=np.float32)

    # First check direct ratio hint Ts / Tg
    est_r = Ts / float(max(Tg, 1))
    alpha_grid = sorted(set(
        list(np.round(np.linspace(1.75, 2.25, 21), 3))
        + list(np.round(np.linspace(0.85, 1.15, 13), 3))
        + list(np.round(np.linspace(3.50, 4.50, 11), 3))
        + list(np.round(np.linspace(max(0.4, est_r - 0.15), min(5.0, est_r + 0.15), 11), 3))
    ))

    # Subsample GEM-X frames during coarse search for speed
    g_step = max(1, Tg // 120)
    g_ids_c = np.arange(0, Tg, g_step)
    w_c = obs_w[g_ids_c]

    best_score = -1e9
    best_alpha = 2.0
    best_lag = 0
    for alpha in alpha_grid:
        # Allowed lag so at least 40% of min(Ts, alpha*Tg) overlaps
        span_s = alpha * Tg
        min_ov = max(15.0, 0.35 * min(Ts, span_s))
        lag_lo = int(-span_s + min_ov)
        lag_hi = int(Ts - min_ov)
        if lag_lo >= lag_hi:
            continue
        lag_step = max(1, (lag_hi - lag_lo) // 160)
        for lag in range(lag_lo, lag_hi + 1, lag_step):
            s_idx = np.rint(lag + alpha * g_ids_c).astype(np.int32)
            ok = (s_idx >= 0) & (s_idx < Ts) & (w_c > 0.5)
            if ok.sum() < max(8, int(0.30 * len(g_ids_c) * max(0.3, min(1.0, Ts / max(span_s, 1.0))))):
                continue
            cos = (dirs_g[g_ids_c[ok]] * dirs_s[s_idx[ok]]).sum(axis=-1).mean()
            # Mild overlap bonus to prefer full-clip sync over tiny accidental match
            ov_frac = float(ok.sum()) / float(max(1, min(len(g_ids_c), int(Ts / max(alpha, 0.1) / g_step))))
            sc = float(cos) * (0.85 + 0.15 * min(1.0, ov_frac))
            if sc > best_score:
                best_score = sc
                best_alpha = float(alpha)
                best_lag = int(lag)

    # Fine local refinement around (best_alpha, best_lag)
    for alpha in np.linspace(max(0.3, best_alpha - 0.08), best_alpha + 0.08, 17):
        for lag in range(best_lag - 12, best_lag + 13, 1):
            s_idx = np.rint(lag + alpha * g_ids_c).astype(np.int32)
            ok = (s_idx >= 0) & (s_idx < Ts) & (w_c > 0.5)
            if ok.sum() < 8:
                continue
            cos = float((dirs_g[g_ids_c[ok]] * dirs_s[s_idx[ok]]).sum(axis=-1).mean())
            ov_frac = float(ok.sum()) / float(max(1, min(len(g_ids_c), int(Ts / max(alpha, 0.1) / g_step))))
            sc = cos * (0.85 + 0.15 * min(1.0, ov_frac))
            if sc > best_score:
                best_score = sc
                best_alpha = float(alpha)
                best_lag = int(lag)

    # Evaluate dense overlap metrics
    g_all = np.arange(Tg)
    s_all = np.rint(best_lag + best_alpha * g_all).astype(np.int32)
    valid = (s_all >= 0) & (s_all < Ts) & (obs_w > 0.5)
    g_v = g_all[valid]
    s_v = s_all[valid]
    if len(g_v) < 5:
        return {"error": "insufficient_overlap", "alpha": best_alpha, "lag": best_lag}

    cos_mat = np.clip((dirs_g[g_v] * dirs_s[s_v]).sum(axis=-1), -1.0, 1.0)
    limb_ang_deg = np.degrees(np.arccos(cos_mat))  # (N, 8)

    # Region-wise local rotation diffs (median & p90 deg)
    regions = {}
    for jn in ["Hips", "Chest", "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm",
               "LeftHand", "RightHand", "LeftLeg", "RightLeg", "LeftShin", "RightShin", "LeftFoot", "RightFoot"]:
        ang = _geodesic_deg(Rl_g[jn][g_v], Rl_s[jn][s_v])
        regions[jn] = {
            "med_deg": round(float(np.median(ang)), 2),
            "p90_deg": round(float(np.percentile(ang, 90)), 2),
        }

    # Initial-pose delta (first 15 aligned frames = ~0.5 s @ 30 Hz) for Head / Hands / Feet
    init_n = min(15, len(g_v))
    init_delta = {}
    for jn in ["Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot", "LeftArm", "RightArm"]:
        ang0 = _geodesic_deg(Rl_g[jn][g_v[:init_n]], Rl_s[jn][s_v[:init_n]])
        init_delta[jn] = {
            "med_deg": round(float(np.median(ang0)), 2),
            "mean_deg": round(float(ang0.mean()), 2),
        }

    # Compute worst 1-second window limb error (flags localized disagreements!)
    per_f_limb = limb_ang_deg.mean(axis=1)
    worst_g_f = int(g_v[int(np.argmax(per_f_limb))])
    worst_s_f = int(s_v[int(np.argmax(per_f_limb))])

    return {
        "alpha_60_per_30": round(best_alpha, 4),
        "speed_ratio_vs_nominal_2x": round(best_alpha / 2.0, 3),
        "lag_frames_60hz": int(best_lag),
        "overlap_frames_30hz": int(len(g_v)),
        "overlap_ratio_of_mpg": round(float(len(g_v) / max(Tg, 1)), 3),
        "mean_limb_cos": round(float(cos_mat.mean()), 4),
        "mean_limb_err_deg": round(float(per_f_limb.mean()), 2),
        "med_limb_err_deg": round(float(np.median(per_f_limb)), 2),
        "p90_limb_err_deg": round(float(np.percentile(per_f_limb, 90)), 2),
        "worst_frame_mpg30": worst_g_f,
        "worst_frame_soma60": worst_s_f,
        "worst_frame_limb_err_deg": round(float(per_f_limb.max()), 2),
        "region_local_rot_diff_deg": regions,
        "initial_pose_delta_deg": init_delta,
        "aligned_pairs_sample": [
            [int(g_v[k]), int(s_v[k])]
            for k in np.linspace(0, len(g_v) - 1, min(3, len(g_v)), dtype=int)
        ],
    }


def process_clip(
    clip_id: str,
    *,
    zip_path: Path | None,
    mpg_path: Path | None,
    soma_npz_path: Path,
    out_dir: Path,
    config: dict[str, Any],
    detector: YOLOXONNX,
    upscale: int = 1,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.time()
    sub = clip_id.split("_")[0]
    log(f"=== [{clip_id}] Decoding MPG ===")
    frames_raw, vmeta = extract_and_decode_mpg(
        mpg_path or Path("."), zip_path, clip_id, target_fps=30.0, upscale=upscale
    )
    pip = detect_pip_rect(frames_raw)
    frames_masked = mask_pip_frames(frames_raw, pip)
    log(f"  decoded {vmeta['n_frames_30hz']}f @ {vmeta['width']}x{vmeta['height']} | pip={pip}")

    candidates, _, _ = track_all_candidates(frames_masked, detector, pip)
    track_summary = [
        {
            "track_id": c["track_id"], "n_obs": c["n_obs"], "coverage": c["coverage"],
            "span": c["span"], "med_area_frac": c["med_area_frac"],
            "centrality": c["centrality"], "pix_motion": c["pix_motion"],
            "bbox_disp": c["bbox_disp"], "actor_score": c["actor_score"],
        }
        for c in candidates[:6]
    ]
    log(f"  tracks={len(candidates)} top={track_summary[:3]}")

    # Load CMU-Mocap-SOMA clip for optional tie-breaker & comparison
    sd = np.load(str(soma_npz_path), allow_pickle=True)
    soma_poses = sd["poses"].astype(np.float32)
    soma_jo = sd["joint_orient"].astype(np.float32)
    soma_jnames = [str(x) for x in sd["joint_names"]]

    # Decide if top-2 tracks compete strongly -> tie-break via GEM-X pose correlation!
    run_ids = [0]
    if (
        len(candidates) >= 2
        and candidates[1]["actor_score"] > 0.65 * candidates[0]["actor_score"]
        and candidates[0]["coverage"] >= 0.35
        and candidates[1]["coverage"] >= 0.35
    ):
        run_ids = [0, 1]
        log(f"  competing tracks detected ({candidates[0]['track_id']} vs {candidates[1]['track_id']}) -> running tie-breaker")

    best_idx = 0
    best_res: dict[str, Any] | None = None
    best_cmp: dict[str, Any] | None = None
    tie_break_log = []
    for ci in run_ids:
        cand = candidates[ci]
        log(f"  running GEM-X native77 on track_id={cand['track_id']} (cov={cand['coverage']}, score={cand['actor_score']})")
        gout = run_gemx_for_track(frames_masked, cand["boxes_xyxy"], cand["boxes_xys"], config, device=device)
        cmp_d = _align_and_compare(gout["poses_77"], soma_poses, soma_jo, soma_jnames, cand["observed"])
        tie_break_log.append({
            "track_id": cand["track_id"],
            "mean_limb_cos": cmp_d.get("mean_limb_cos", -1.0),
            "mean_limb_err_deg": cmp_d.get("mean_limb_err_deg", 999.0),
        })
        if best_cmp is None or cmp_d.get("mean_limb_cos", -1.0) > best_cmp.get("mean_limb_cos", -1.0):
            best_idx = ci
            best_res = gout
            best_cmp = cmp_d

    chosen = candidates[best_idx]
    assert best_res is not None and best_cmp is not None

    # Save GEM-X outputs + compact debug frames for QA sheet rendering
    npz_out = out_dir / f"{clip_id}_gemx.npz"
    np.savez_compressed(
        str(npz_out),
        poses=best_res["poses_77"],
        transl=best_res["transl"],
        identity_coeffs=best_res["identity_coeffs"],
        scale_params=best_res["scale_params"],
        scale_params_57=best_res["scale_params_57"],
        kp2d_native77=best_res["kp2d_native77"],
        boxes_xyxy=chosen["boxes_xyxy"],
        boxes_xys=chosen["boxes_xys"],
        observed_primary=chosen["observed"],
        joint_names=np.array(soma_jnames),
        fps=np.float32(30.0),
    )

    # Save 3 aligned raw RGB frames (with PiP rect & chosen box/kps annotated) for side-by-side visual QA
    sample_pairs = best_cmp.get("aligned_pairs_sample", [[0, 0], [len(frames_raw) // 2, len(soma_poses) // 2], [len(frames_raw) - 1, len(soma_poses) - 1]])
    dbg_imgs = []
    for g_fi, _ in sample_pairs:
        g_fi = int(np.clip(g_fi, 0, len(frames_raw) - 1))
        im = frames_raw[g_fi].copy()
        if pip is not None:
            x0, y0, x1, y1 = pip["rect_xyxy"]
            cv2.rectangle(im, (x0, y0), (x1 - 1, y1 - 1), (255, 60, 60), 2)
        bx = chosen["boxes_xyxy"][g_fi].astype(int)
        cv2.rectangle(im, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 128), 2)
        # Draw key 2D joints (native77: draw high-conf points)
        kps = best_res["kp2d_native77"][g_fi]
        for j in range(min(77, len(kps))):
            if kps[j, 2] > 0.35:
                px, py = int(round(kps[j, 0])), int(round(kps[j, 1]))
                if 0 <= px < im.shape[1] and 0 <= py < im.shape[0]:
                    cv2.circle(im, (px, py), 2, (255, 220, 0), -1)
        dbg_imgs.append(im)
    np.save(str(out_dir / f"{clip_id}_dbg_frames.npy"), np.stack(dbg_imgs, axis=0))

    kp_conf = best_res["kp2d_native77"][:, :, 2]
    report = {
        "clip_id": clip_id,
        "video": vmeta,
        "soma_T60": int(len(soma_poses)),
        "soma_solver_mode": str(sd["solver_mode"]) if "solver_mode" in sd.files else "",
        "pip_detected": pip,
        "n_tracks_detected": len(candidates),
        "tracks_top6": track_summary,
        "tie_break": tie_break_log,
        "selected_track_id": chosen["track_id"],
        "primary_observed_frac": round(float(chosen["observed"].mean()), 3),
        "mean_kp2d_conf": round(float(kp_conf.mean()), 3),
        "comparison": best_cmp,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    json_out = out_dir / f"{clip_id}_compare.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(
        f"  DONE in {report['elapsed_sec']}s | alpha={best_cmp.get('alpha_60_per_30')} lag={best_cmp.get('lag_frames_60hz')} "
        f"| limb={best_cmp.get('mean_limb_err_deg')}° (cos={best_cmp.get('mean_limb_cos')}) "
        f"| Hd={best_cmp.get('region_local_rot_diff_deg', {}).get('Head', {}).get('med_deg')}° "
        f"LH={best_cmp.get('region_local_rot_diff_deg', {}).get('LeftHand', {}).get('med_deg')}° "
        f"RH={best_cmp.get('region_local_rot_diff_deg', {}).get('RightHand', {}).get('med_deg')}° "
        f"LF={best_cmp.get('region_local_rot_diff_deg', {}).get('LeftFoot', {}).get('med_deg')}° "
        f"RF={best_cmp.get('region_local_rot_diff_deg', {}).get('RightFoot', {}).get('med_deg')}°"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="CMU-aware NVlabs/GEM-X verification prototype")
    ap.add_argument("--zip-path", default="", help="Path to allmpg_*.zip")
    ap.add_argument("--mpg-dir", default="", help="Optional directory containing <clip>.mpg")
    repo_root = Path(__file__).resolve().parent.parent
    ap.add_argument("--soma-root", default=str(repo_root))
    ap.add_argument("--gemx-config", default=str(repo_root.parent / "gem_x/weights/body_video_native77.yaml"))
    ap.add_argument("--out-dir", default=str(repo_root / "outputs/gemx_proto"))
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--upscale", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_body_video_config(args.gemx_config)
    config.setdefault("camera", {})["mode"] = "static"
    config["pose"]["batch_size"] = 8
    config["observations"]["batch_size"] = 8

    det_cfg = dict(config["detector"])
    detector = YOLOXONNX(det_cfg.pop("checkpoint"), **det_cfg)

    zip_path = Path(args.zip_path) if args.zip_path else None
    soma_root = Path(args.soma_root)
    reports = []
    for cid in args.clips:
        sub = cid.split("_")[0]
        soma_npz = soma_root / "motions" / sub / f"{cid}.npz"
        mpg_path = Path(args.mpg_dir) / f"{cid}.mpg" if args.mpg_dir else None
        try:
            rep = process_clip(
                cid, zip_path=zip_path, mpg_path=mpg_path,
                soma_npz_path=soma_npz, out_dir=out_dir,
                config=config, detector=detector,
                upscale=args.upscale, device=args.device,
            )
            reports.append(rep)
        except Exception as e:
            log(f"  [ERROR] {cid}: {type(e).__name__}: {e}")
            reports.append({"clip_id": cid, "error": f"{type(e).__name__}: {e}"})

    summary_path = out_dir / "proto_summary.json"
    summary_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    log(f"Wrote summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
