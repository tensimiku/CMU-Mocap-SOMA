#!/usr/bin/env python3
"""CMU-aware NVlabs/GEM-X verification & alignment pipeline (GPU-accelerated).

Runs inside the isolated `~/Documents/2026/gem_x/.venv` environment
(py-soma-x==0.3.3, transformers==5.3.0, onnxruntime-gpu, gem).

Features:
  1. Persistent GPU ModelBundle (YOLOX-X CUDA + ViTPose-native77 + Body Pose + Motion).
  2. Corner Picture-in-Picture (PiP) inset detection & masking before detection.
  3. Bystander-resistant ByteTrack scoring + temporal non-overlapping track stitching
     (restores occluded single-actor sequences like `01_14` without merging bystanders like `05_16`).
  4. Static tripod studio camera mode (`camera.mode = "static"`).
  5. Multi-rate temporal alignment (0.5x / 1.0x / 2.0x encoding ratios + lag) and
     twist-split-invariant pelvis-local direction/normal metrics (Head, Elbow/Knee poles,
     Palm normals, Foot sole/forward, plus signed clip-median & initial-frame biases).
  6. Multi-GPU sharded batch runner with resume safety and corpus audit aggregation.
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# GEM-X imports (isolated venv)
import onnxruntime as ort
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


def _atomic_write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class ModelBundle:
    """Keep YOLOX-GPU, ViTPose-native77, Body Pose, and Body Motion resident (~7.3 GB VRAM)."""

    def __init__(self, config: dict[str, Any], device: str = "cuda:0") -> None:
        self.config = config
        self.device = device
        self.expected_spec = MotionConditionSpec(**config["motion"]["condition_spec"])
        self.schema = get_observation_schema(self.expected_spec.observation_joint_set)
        self.release = body_release(config)

        # Preload CUDA/cuDNN shared libraries from venv nvidia/* packages for onnxruntime-gpu
        if device.startswith("cuda") and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as e:
                log(f"  [warn] ort.preload_dlls(): {e}")

        det_cfg = dict(config["detector"])
        det_ckpt = det_cfg.pop("checkpoint")
        det_cfg["device"] = device
        try:
            self.detector = YOLOXONNX(det_ckpt, **det_cfg)
            log(f"  YOLOX ready on {device}: providers={self.detector.execution_providers}")
        except Exception as e:
            log(f"  [warn] YOLOX GPU init failed ({e}); falling back to CPU")
            det_cfg["device"] = "cpu"
            self.detector = YOLOXONNX(det_ckpt, **det_cfg)

        obs_cfg = config["observations"]
        self.kp_det = load_native77_detector(
            obs_cfg["checkpoint"],
            release_id=obs_cfg["release_id"],
            device=device,
            batch_size=obs_cfg.get("batch_size", 8),
        )
        self.pose_model = load_pose_checkpoint(
            config["pose"]["checkpoint"], self.release, device=device
        )
        self.predictor = load_predictor(
            config["motion"]["checkpoint"],
            config["motion"],
            stats_path=config["motion"].get("stats"),
            device=device,
        )
        self.pose_batch_size = int(config["pose"].get("batch_size", 8))
        if device.startswith("cuda"):
            gpu_i = int(device.split(":")[1]) if ":" in device else 0
            mem_gb = torch.cuda.memory_allocated(gpu_i) / 1e9
            log(f"  ModelBundle loaded on {device} (VRAM allocated={mem_gb:.2f} GB)")


def extract_and_decode_mpg(
    mpg_source: Path | None,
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
                    matches = [
                        n for n in zf.namelist()
                        if Path(n).stem == clip_id and n.lower().endswith(".mpg")
                    ]
                    if not matches:
                        raise FileNotFoundError(f"{clip_id}.mpg not found in {zip_path}")
                    member = matches[0]
                in_path = Path(td) / f"{clip_id}.mpg"
                in_path.write_bytes(zf.read(member))
        else:
            assert mpg_source is not None
            in_path = mpg_source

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
        out_w -= out_w % 2
        out_h -= out_h % 2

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

    gx = np.abs(np.diff(mean_gray, axis=1))
    gy = np.abs(np.diff(mean_gray, axis=0))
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
    if pip is None:
        return frames
    x0, y0, x1, y1 = pip["rect_xyxy"]
    H, W, _ = frames[0].shape
    pad = 2
    mx0, my0, mx1, my1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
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
    fill = (
        np.median(np.concatenate(ring, axis=0), axis=0).astype(np.uint8)
        if ring
        else np.array([128, 128, 128], dtype=np.uint8)
    )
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


def _build_track_arrays(
    obs_dict: dict[int, np.ndarray],
    T: int,
    H: int,
    W: int,
    bbox_enlarge: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bbx_xyxy = np.zeros((T, 4), dtype=np.float32)
    ids_arr = np.full((T,), -1, dtype=np.int32)
    for ti, bi in obs_dict.items():
        bbx_xyxy[ti] = bi
        ids_arr[ti] = 1
    observed = ids_arr == 1
    _interpolate_gaps(bbx_xyxy, ids_arr, 1)
    bbx_xyxy[:, [0, 2]] = np.clip(bbx_xyxy[:, [0, 2]], 0, W - 1)
    bbx_xyxy[:, [1, 3]] = np.clip(bbx_xyxy[:, [1, 3]], 0, H - 1)
    bbx_xys = square_crops(smooth_boxes(bbx_xyxy), bbox_enlarge).astype(np.float32)
    return observed, bbx_xyxy, bbx_xys


def stitch_actor_tracks(
    candidates: list[dict[str, Any]],
    max_simultaneous: int,
    T: int,
    H: int,
    W: int,
    bbox_enlarge: float,
) -> list[dict[str, Any]]:
    """Iteratively merge sequential non-overlapping segments of the primary actor.

    Rejects static/small bystanders and tracks that significantly overlap in time with
    the primary actor (e.g., seated bystander on `05_16`), while reconnecting occlusion
    breaks (e.g., monkey bars climb/hang on `01_14`: 0 -> 4 -> 6).
    """
    if len(candidates) <= 1:
        if candidates:
            candidates[0]["stitched_track_ids"] = [candidates[0]["track_id"]]
        return candidates

    primary = candidates[0]
    merged_obs: dict[int, np.ndarray] = dict(primary["obs_dict"])
    merged_ids: list[int] = [primary["track_id"]]
    consumed: set[int] = {0}

    changed = True
    while changed:
        changed = False
        p_frames = sorted(merged_obs.keys())
        p_set = set(p_frames)
        for ci, q in enumerate(candidates):
            if ci in consumed:
                continue
            # Reject static/tiny bystanders
            if q["motion_factor"] < 0.45:
                continue
            if q["med_area_frac"] < 0.25 * primary["med_area_frac"]:
                continue
            if q["actor_score"] < 0.15 * primary["actor_score"]:
                continue

            q_frames = sorted(q["obs_dict"].keys())
            q_set = set(q_frames)
            ov = len(p_set & q_set)
            max_ov = min(12, int(0.15 * min(len(p_set), len(q_set))))
            if ov > max_ov:
                continue

            # Nearest temporal gap & normalized endpoint center distance
            p_start, p_end = p_frames[0], p_frames[-1]
            q_start, q_end = q_frames[0], q_frames[-1]
            if q_end <= p_start + max_ov:
                gap = max(0, p_start - q_end)
                b_a = q["obs_dict"][q_end]
                b_b = merged_obs[p_start]
            elif p_end <= q_start + max_ov:
                gap = max(0, q_start - p_end)
                b_a = merged_obs[p_end]
                b_b = q["obs_dict"][q_start]
            else:
                # Nested inside an internal occlusion hole of merged_obs
                before = [t for t in p_frames if t <= q_start]
                after = [t for t in p_frames if t >= q_end]
                gap_l = (q_start - before[-1]) if before else 0
                gap_r = (after[0] - q_end) if after else 0
                gap = max(gap_l, gap_r)
                b_a = merged_obs[before[-1]] if before else q["obs_dict"][q_start]
                b_b = q["obs_dict"][q_start]

            ca = np.array([0.5 * (b_a[0] + b_a[2]) / W, 0.5 * (b_a[1] + b_a[3]) / H])
            cb = np.array([0.5 * (b_b[0] + b_b[2]) / W, 0.5 * (b_b[1] + b_b[3]) / H])
            dist = float(np.linalg.norm(ca - cb))

            ok_spatial = dist <= (0.40 + 0.004 * gap)
            ok_solo_gap = (max_simultaneous <= 1) and (gap <= 300)
            if ok_spatial or ok_solo_gap:
                for ti, bi in q["obs_dict"].items():
                    if ti not in merged_obs:
                        merged_obs[ti] = bi
                merged_ids.append(q["track_id"])
                consumed.add(ci)
                changed = True
                break

    if len(merged_ids) > 1:
        obs_arr, bxy, bxys = _build_track_arrays(merged_obs, T, H, W, bbox_enlarge)
        ts_m = sorted(merged_obs.keys())
        primary_stitched = dict(primary)
        primary_stitched.update({
            "obs_dict": merged_obs,
            "n_obs": len(merged_obs),
            "coverage": round(len(merged_obs) / float(T), 3),
            "span": [int(ts_m[0]), int(ts_m[-1])],
            "observed": obs_arr,
            "boxes_xyxy": bxy,
            "boxes_xys": bxys,
            "stitched_track_ids": sorted(merged_ids),
        })
        remaining = [c for ci, c in enumerate(candidates) if ci not in consumed]
        for r in remaining:
            r["stitched_track_ids"] = [r["track_id"]]
        return [primary_stitched] + remaining

    for c in candidates:
        c["stitched_track_ids"] = [c["track_id"]]
    return candidates


def track_all_candidates(
    frames_masked: list[np.ndarray],
    detector: YOLOXONNX,
    pip: dict[str, Any] | None,
    *,
    bbox_enlarge: float = 1.2,
) -> tuple[list[dict[str, Any]], int]:
    """Run YOLOX + ByteTrack, filter PiP/tiny boxes, rank candidates, and stitch sequential actor segments."""
    T = len(frames_masked)
    H, W, _ = frames_masked[0].shape
    pip_rect = pip["rect_xyxy"] if pip is not None else None
    tracker = ByteTracker()
    per_frame: list[list[tuple[np.ndarray, int, float]]] = []
    min_box_h = 0.12 * H
    max_simultaneous = 0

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
        rows = tracker.update(boxes, scores)
        if len(rows) > max_simultaneous:
            max_simultaneous = len(rows)
        per_frame.append(rows)

    if not any(per_frame):
        raise ValueError("No person track detected after PiP masking")

    track_obs: dict[int, list[tuple[int, np.ndarray, float]]] = defaultdict(list)
    for t, rows in enumerate(per_frame):
        for box, tid, score in rows:
            track_obs[int(tid)].append((t, np.asarray(box, dtype=np.float32), float(score)))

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
        cxs = 0.5 * (bxs[:, 0] + bxs[:, 2]) / float(W)
        cys = 0.5 * (bxs[:, 1] + bxs[:, 3]) / float(H)
        cent_dist = np.hypot(cxs - 0.5, cys - 0.5)
        centrality = float(np.clip(1.0 - 0.9 * np.median(cent_dist), 0.25, 1.0))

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
            d = np.abs(
                frames_masked[t1_i][y0:y1, x0:x1].astype(np.float32)
                - frames_masked[t0_i][y0:y1, x0:x1].astype(np.float32)
            ).mean()
            pix_diffs.append(float(d))
        pix_motion = float(np.mean(pix_diffs)) if pix_diffs else 0.0
        motion_factor = float(np.clip((pix_motion / 5.0) + (bbox_disp / 0.12), 0.15, 2.5))
        area_factor = float(np.clip(np.sqrt(med_area_frac / 0.05), 0.35, 2.0))
        score = float(cov * motion_factor * centrality * area_factor)

        obs_dict = {int(ti): bi.copy() for ti, bi, _ in obs}
        obs_arr, bxy, bxys = _build_track_arrays(obs_dict, T, H, W, bbox_enlarge)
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
            "obs_dict": obs_dict,
            "observed": obs_arr,
            "boxes_xyxy": bxy,
            "boxes_xys": bxys,
        })

    if not candidates:
        tid, obs = max(track_obs.items(), key=lambda kv: len(kv[1]))
        obs.sort(key=lambda x: x[0])
        obs_dict = {int(ti): np.asarray(bi, dtype=np.float32) for ti, bi, _ in obs}
        obs_arr, bxy, bxys = _build_track_arrays(obs_dict, T, H, W, bbox_enlarge)
        candidates.append({
            "track_id": int(tid), "n_obs": len(obs), "coverage": round(len(obs) / float(T), 3),
            "span": [int(obs[0][0]), int(obs[-1][0])], "med_area_frac": 0.0, "mean_det_score": 0.0,
            "centrality": 1.0, "pix_motion": 0.0, "bbox_disp": 0.0, "motion_factor": 1.0,
            "actor_score": 1.0, "obs_dict": obs_dict, "observed": obs_arr,
            "boxes_xyxy": bxy, "boxes_xys": bxys,
        })

    candidates.sort(key=lambda c: -c["actor_score"])
    stitched = stitch_actor_tracks(candidates, max_simultaneous, T, H, W, bbox_enlarge)
    return stitched, max_simultaneous


def run_gemx_for_track(
    frames_masked: list[np.ndarray],
    boxes_xyxy: np.ndarray,
    boxes_xys: np.ndarray,
    bundle: ModelBundle,
) -> dict[str, Any]:
    """Run ViTPose-native77 + Body Pose features + static-cam Body Motion using cached ModelBundle."""
    H, W, _ = frames_masked[0].shape
    T = len(frames_masked)
    intrinsics = motion_intrinsics(W, H, bundle.config.get("camera", {}).get("intrinsics"))

    keypoints = bundle.kp_det.predict(frames_masked, boxes_xys)
    detector_release = bundle.kp_det.release_id

    camera = camera_motion(
        frames_masked, intrinsics.numpy(), boxes_xyxy, mode="static", keypoints=keypoints.numpy()
    )
    features, feature_version = extract_body_features(
        frames_masked, boxes_xys, intrinsics, bundle.pose_model,
        batch_size=bundle.pose_batch_size, device=bundle.device,
    )

    actual = MotionConditionSpec(feature_version, detector_release, bundle.schema.name)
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
    result = run_motion(bundle.predictor, sequence, device=bundle.device)

    pg = result["pred_soma_params_global"]
    g_ori = pg["global_orient"][0].float().cpu().numpy()
    b_pose = pg["body_pose"][0].float().cpu().numpy().reshape(T, 76, 3)
    poses_77 = np.concatenate([g_ori[:, None, :], b_pose], axis=1).astype(np.float32)
    transl = pg["transl"][0].float().cpu().numpy().astype(np.float32)
    id_coeff = pg["identity_coeffs"][0].float().cpu().numpy()
    if id_coeff.ndim == 2:
        id_coeff = id_coeff.mean(axis=0)
    sc57 = pg["scale_params"][0].float().cpu().numpy()
    if sc57.ndim == 2:
        sc57 = sc57.mean(axis=0)
    sc60 = np.ones((1, 60), dtype=np.float32)
    sc60[0, :56] = sc57[1:57]
    kp_np = keypoints.float().cpu().numpy().astype(np.float32)

    return {
        "poses_77": poses_77,
        "transl": transl,
        "identity_coeffs": id_coeff.reshape(1, 128).astype(np.float32),
        "scale_params": sc60,
        "scale_params_57": sc57.reshape(1, 57).astype(np.float32),
        "kp2d_native77": kp_np,
    }


def compute_pelvis_local_kinematics(
    poses_77: np.ndarray,
    joint_names: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Return `(R_local, R_pelvis_world, limb_dirs_8)` in pelvis-local SOMA frame (Y-up, +Z fwd, +X left)."""
    jmap = {n: i for i, n in enumerate(joint_names)}
    parents = {
        "Hips": None,
        "Spine1": "Hips", "Spine2": "Spine1", "Chest": "Spine2",
        "Neck1": "Chest", "Neck2": "Neck1", "Head": "Neck2",
        "LeftShoulder": "Chest", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
        "RightShoulder": "Chest", "RightArm": "RightShoulder", "RightForeArm": "RightArm", "RightHand": "RightForeArm",
        "LeftLeg": "Hips", "LeftShin": "LeftLeg", "LeftFoot": "LeftShin", "LeftToeBase": "LeftFoot",
        "RightLeg": "Hips", "RightShin": "RightLeg", "RightFoot": "RightShin", "RightToeBase": "RightFoot",
    }
    tpose_dir = {
        ("LeftArm", "LeftForeArm"): np.array([1.0, 0.0, 0.0]),
        ("LeftForeArm", "LeftHand"): np.array([1.0, 0.0, 0.0]),
        ("RightArm", "RightForeArm"): np.array([-1.0, 0.0, 0.0]),
        ("RightForeArm", "RightHand"): np.array([-1.0, 0.0, 0.0]),
        ("LeftLeg", "LeftShin"): np.array([0.0, -1.0, 0.0]),
        ("LeftShin", "LeftFoot"): np.array([0.0, -1.0, 0.0]),
        ("RightLeg", "RightShin"): np.array([0.0, -1.0, 0.0]),
        ("RightShin", "RightFoot"): np.array([0.0, -1.0, 0.0]),
    }
    order = list(parents.keys())
    Rw: dict[str, np.ndarray] = {}
    Rl_all: dict[str, np.ndarray] = {}
    for jn in order:
        Rl = Rotation.from_rotvec(poses_77[:, jmap[jn]].astype(np.float64)).as_matrix()
        Rl_all[jn] = Rl
        par = parents[jn]
        Rw[jn] = Rl if par is None else np.einsum("tij,tjk->tik", Rw[par], Rl)

    Rp_T = np.transpose(Rw["Hips"], (0, 2, 1))
    Rw_p = {jn: np.einsum("tij,tjk->tik", Rp_T, Rw[jn]) for jn in order}

    dirs = []
    for p_j, c_j in LIMB_ALIGN_PAIRS_NAME:
        vp = np.einsum("tij,j->ti", Rw_p[p_j], tpose_dir[(p_j, c_j)])
        vp /= np.maximum(np.linalg.norm(vp, axis=-1, keepdims=True), 1e-8)
        dirs.append(vp)
    return Rl_all, Rw_p, np.stack(dirs, axis=1).astype(np.float32)


def _vec_ang_deg(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
    na = va / np.maximum(np.linalg.norm(va, axis=-1, keepdims=True), 1e-8)
    nb = vb / np.maximum(np.linalg.norm(vb, axis=-1, keepdims=True), 1e-8)
    return np.degrees(np.arccos(np.clip((na * nb).sum(axis=-1), -1.0, 1.0)))


def _signed_twist_delta_deg(va: np.ndarray, vb: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Signed angle from SOMA vector `vb` to GEM-X vector `va` around unit bone axis `axis`."""
    ax = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-8)
    # Project both onto plane perpendicular to axis
    pa = va - (va * ax).sum(axis=-1, keepdims=True) * ax
    pb = vb - (vb * ax).sum(axis=-1, keepdims=True) * ax
    na = np.linalg.norm(pa, axis=-1, keepdims=True)
    nb = np.linalg.norm(pb, axis=-1, keepdims=True)
    pa = pa / np.maximum(na, 1e-8)
    pb = pb / np.maximum(nb, 1e-8)
    dot = np.clip((pb * pa).sum(axis=-1), -1.0, 1.0)
    sin = (np.cross(pb, pa) * ax).sum(axis=-1)
    return np.degrees(np.arctan2(sin, dot))


def _stat_pair(arr: np.ndarray) -> dict[str, float]:
    if len(arr) == 0:
        return {"med_deg": 0.0, "p90_deg": 0.0, "n": 0}
    return {
        "med_deg": round(float(np.median(arr)), 2),
        "p90_deg": round(float(np.percentile(arr, 90)), 2),
        "n": int(len(arr)),
    }


def compute_hips_tilt_and_spine_pitch_deg(
    poses_77: np.ndarray,
    joint_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute yaw-invariant sagittal Hips forward tilt and Spine1+Spine2+Chest counter-pitch (deg)."""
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


def _pole_angle_deg(
    u_up_g: np.ndarray, u_dn_g: np.ndarray,
    u_up_s: np.ndarray, u_dn_s: np.ndarray,
    min_bend_deg: float = 25.0,
) -> np.ndarray:
    bend_g = np.degrees(np.arccos(np.clip((u_up_g * u_dn_g).sum(axis=-1), -1.0, 1.0)))
    bend_s = np.degrees(np.arccos(np.clip((u_up_s * u_dn_s).sum(axis=-1), -1.0, 1.0)))
    ok = (bend_g > min_bend_deg) & (bend_s > min_bend_deg)
    if not ok.any():
        return np.zeros((0,), dtype=np.float32)
    pg = np.cross(u_up_g[ok], u_dn_g[ok])
    ps = np.cross(u_up_s[ok], u_dn_s[ok])
    return _vec_ang_deg(pg, ps)


def _align_and_compare(
    gemx_poses: np.ndarray,
    soma_poses: np.ndarray,
    joint_names: list[str],
    observed_30hz: np.ndarray,
    mean_kp2d_conf: float,
) -> dict[str, Any]:
    Rl_g, Rw_g, dirs_g = compute_pelvis_local_kinematics(gemx_poses, joint_names)
    Rl_s, Rw_s, dirs_s = compute_pelvis_local_kinematics(soma_poses, joint_names)
    Tg = len(gemx_poses)
    Ts = len(soma_poses)
    obs_w = observed_30hz.astype(np.float32)

    est_r = Ts / float(max(Tg, 1))
    alpha_grid = sorted(set(
        list(np.round(np.linspace(1.75, 2.25, 21), 3))
        + list(np.round(np.linspace(0.85, 1.15, 13), 3))
        + list(np.round(np.linspace(3.50, 4.50, 11), 3))
        + list(np.round(np.linspace(max(0.4, est_r - 0.15), min(5.0, est_r + 0.15), 11), 3))
    ))

    g_step = max(1, Tg // 120)
    g_ids_c = np.arange(0, Tg, g_step)
    w_c = obs_w[g_ids_c]

    best_score = -1e9
    best_alpha = 2.0
    best_lag = 0
    for alpha in alpha_grid:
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
            cos = float((dirs_g[g_ids_c[ok]] * dirs_s[s_idx[ok]]).sum(axis=-1).mean())
            ov_frac = float(ok.sum()) / float(max(1, min(len(g_ids_c), int(Ts / max(alpha, 0.1) / g_step))))
            sc = cos * (0.85 + 0.15 * min(1.0, ov_frac))
            if sc > best_score:
                best_score = sc
                best_alpha = float(alpha)
                best_lag = int(lag)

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

    g_all = np.arange(Tg)
    s_all = np.rint(best_lag + best_alpha * g_all).astype(np.int32)
    valid = (s_all >= 0) & (s_all < Ts) & (obs_w > 0.5)
    g_v, s_v = g_all[valid], s_all[valid]
    if len(g_v) < 5:
        return {"error": "insufficient_overlap", "alpha_60_per_30": best_alpha, "lag_frames_60hz": best_lag}

    cos_mat = np.clip((dirs_g[g_v] * dirs_s[s_v]).sum(axis=-1), -1.0, 1.0)
    limb_ang_deg = np.degrees(np.arccos(cos_mat))
    per_f_limb = limb_ang_deg.mean(axis=1)

    # Twist-split-invariant pelvis-local direction & normal comparisons
    y_up = np.array([0.0, 1.0, 0.0])
    y_dn = np.array([0.0, -1.0, 0.0])
    z_fw = np.array([0.0, 0.0, 1.0])
    x_l = np.array([1.0, 0.0, 0.0])
    x_r = np.array([-1.0, 0.0, 0.0])

    hd_up_g = np.einsum("tij,j->ti", Rw_g["Head"][g_v], y_up)
    hd_up_s = np.einsum("tij,j->ti", Rw_s["Head"][s_v], y_up)
    hd_fw_g = np.einsum("tij,j->ti", Rw_g["Head"][g_v], z_fw)
    hd_fw_s = np.einsum("tij,j->ti", Rw_s["Head"][s_v], z_fw)

    lp_n_g = np.einsum("tij,j->ti", Rw_g["LeftHand"][g_v], y_dn)
    lp_n_s = np.einsum("tij,j->ti", Rw_s["LeftHand"][s_v], y_dn)
    rp_n_g = np.einsum("tij,j->ti", Rw_g["RightHand"][g_v], y_dn)
    rp_n_s = np.einsum("tij,j->ti", Rw_s["RightHand"][s_v], y_dn)

    lh_d_g = np.einsum("tij,j->ti", Rw_g["LeftHand"][g_v], x_l)
    lh_d_s = np.einsum("tij,j->ti", Rw_s["LeftHand"][s_v], x_l)
    rh_d_g = np.einsum("tij,j->ti", Rw_g["RightHand"][g_v], x_r)
    rh_d_s = np.einsum("tij,j->ti", Rw_s["RightHand"][s_v], x_r)

    lf_n_g = np.einsum("tij,j->ti", Rw_g["LeftFoot"][g_v], y_dn)
    lf_n_s = np.einsum("tij,j->ti", Rw_s["LeftFoot"][s_v], y_dn)
    rf_n_g = np.einsum("tij,j->ti", Rw_g["RightFoot"][g_v], y_dn)
    rf_n_s = np.einsum("tij,j->ti", Rw_s["RightFoot"][s_v], y_dn)

    lf_f_g = np.einsum("tij,j->ti", Rw_g["LeftFoot"][g_v], z_fw)
    lf_f_s = np.einsum("tij,j->ti", Rw_s["LeftFoot"][s_v], z_fw)
    rf_f_g = np.einsum("tij,j->ti", Rw_g["RightFoot"][g_v], z_fw)
    rf_f_s = np.einsum("tij,j->ti", Rw_s["RightFoot"][s_v], z_fw)

    chest_up_g = np.einsum("tij,j->ti", Rw_g["Chest"][g_v], y_up)
    chest_up_s = np.einsum("tij,j->ti", Rw_s["Chest"][s_v], y_up)

    # Bone directions (dirs_* order: L_upArm, L_foreArm, R_upArm, R_foreArm, L_thigh, L_shin, R_thigh, R_shin)
    dg, ds = dirs_g[g_v], dirs_s[s_v]
    inv_metrics = {
        "chest_up": _stat_pair(_vec_ang_deg(chest_up_g, chest_up_s)),
        "head_up": _stat_pair(_vec_ang_deg(hd_up_g, hd_up_s)),
        "head_fwd": _stat_pair(_vec_ang_deg(hd_fw_g, hd_fw_s)),
        "l_arm_dir": _stat_pair(limb_ang_deg[:, 0]),
        "l_forearm_dir": _stat_pair(limb_ang_deg[:, 1]),
        "r_arm_dir": _stat_pair(limb_ang_deg[:, 2]),
        "r_forearm_dir": _stat_pair(limb_ang_deg[:, 3]),
        "l_thigh_dir": _stat_pair(limb_ang_deg[:, 4]),
        "l_shin_dir": _stat_pair(limb_ang_deg[:, 5]),
        "r_thigh_dir": _stat_pair(limb_ang_deg[:, 6]),
        "r_shin_dir": _stat_pair(limb_ang_deg[:, 7]),
        "l_elbow_pole": _stat_pair(_pole_angle_deg(dg[:, 0], dg[:, 1], ds[:, 0], ds[:, 1])),
        "r_elbow_pole": _stat_pair(_pole_angle_deg(dg[:, 2], dg[:, 3], ds[:, 2], ds[:, 3])),
        "l_knee_pole": _stat_pair(_pole_angle_deg(dg[:, 4], dg[:, 5], ds[:, 4], ds[:, 5])),
        "r_knee_pole": _stat_pair(_pole_angle_deg(dg[:, 6], dg[:, 7], ds[:, 6], ds[:, 7])),
        "l_palm_normal": _stat_pair(_vec_ang_deg(lp_n_g, lp_n_s)),
        "r_palm_normal": _stat_pair(_vec_ang_deg(rp_n_g, rp_n_s)),
        "l_hand_dir": _stat_pair(_vec_ang_deg(lh_d_g, lh_d_s)),
        "r_hand_dir": _stat_pair(_vec_ang_deg(rh_d_g, rh_d_s)),
        "l_foot_sole": _stat_pair(_vec_ang_deg(lf_n_g, lf_n_s)),
        "r_foot_sole": _stat_pair(_vec_ang_deg(rf_n_g, rf_n_s)),
        "l_foot_fwd": _stat_pair(_vec_ang_deg(lf_f_g, lf_f_s)),
        "r_foot_fwd": _stat_pair(_vec_ang_deg(rf_f_g, rf_f_s)),
    }

    # Signed clip-median & initial-window (first 15 aligned frames) static bias deltas (GEM-X minus SOMA)
    l_palm_tw_d = _signed_twist_delta_deg(lp_n_g, lp_n_s, lh_d_s)
    r_palm_tw_d = _signed_twist_delta_deg(rp_n_g, rp_n_s, rh_d_s)
    l_foot_rl_d = _signed_twist_delta_deg(lf_n_g, lf_n_s, lf_f_s)
    r_foot_rl_d = _signed_twist_delta_deg(rf_n_g, rf_n_s, rf_f_s)
    hd_yaw_d = _signed_twist_delta_deg(hd_fw_g, hd_fw_s, y_up[None, :])
    hd_pit_d = _signed_twist_delta_deg(hd_fw_g, hd_fw_s, x_l[None, :])
    init_n = min(15, len(g_v))

    ht_g, sp_g = compute_hips_tilt_and_spine_pitch_deg(gemx_poses[g_v], joint_names)
    ht_s, sp_s = compute_hips_tilt_and_spine_pitch_deg(soma_poses[s_v], joint_names)
    delta_ht = ht_s - ht_g
    hips_tilt_summary = {
        "soma_med": round(float(np.median(ht_s)), 2),
        "gemx_med": round(float(np.median(ht_g)), 2),
        "delta_med": round(float(np.median(delta_ht)), 2),
        "delta_p25": round(float(np.percentile(delta_ht, 25)), 2),
        "delta_p75": round(float(np.percentile(delta_ht, 75)), 2),
        "soma_spine_pitch_med": round(float(np.median(sp_s)), 2),
        "gemx_spine_pitch_med": round(float(np.median(sp_g)), 2),
        "n": int(len(g_v)),
    }

    signed_bias = {
        "clip_median": {
            "l_palm_twist_deg": round(float(np.median(l_palm_tw_d)), 2),
            "r_palm_twist_deg": round(float(np.median(r_palm_tw_d)), 2),
            "l_foot_roll_deg": round(float(np.median(l_foot_rl_d)), 2),
            "r_foot_roll_deg": round(float(np.median(r_foot_rl_d)), 2),
            "head_yaw_deg": round(float(np.median(hd_yaw_d)), 2),
            "head_pitch_deg": round(float(np.median(hd_pit_d)), 2),
        },
        "initial_15f_median": {
            "l_palm_twist_deg": round(float(np.median(l_palm_tw_d[:init_n])), 2),
            "r_palm_twist_deg": round(float(np.median(r_palm_tw_d[:init_n])), 2),
            "l_foot_roll_deg": round(float(np.median(l_foot_rl_d[:init_n])), 2),
            "r_foot_roll_deg": round(float(np.median(r_foot_rl_d[:init_n])), 2),
            "head_yaw_deg": round(float(np.median(hd_yaw_d[:init_n])), 2),
            "head_pitch_deg": round(float(np.median(hd_pit_d[:init_n])), 2),
        },
    }

    # Automated confidence tier & anomaly flags
    obs_frac = float(observed_30hz.mean())
    mean_cos = float(cos_mat.mean())
    ov_n = int(len(g_v))
    if obs_frac >= 0.50 and mean_kp2d_conf >= 0.65 and mean_cos >= 0.88 and ov_n >= 30:
        conf_tier = "high"
    elif obs_frac >= 0.30 and mean_kp2d_conf >= 0.50 and ov_n >= 20:
        conf_tier = "medium"
    else:
        conf_tier = "low"

    flags: list[str] = []
    if conf_tier == "high":
        if float(per_f_limb.mean()) > 22.0:
            flags.append("limb_err>22")
        if inv_metrics["head_fwd"]["med_deg"] > 35.0:
            flags.append("head_fwd>35")
        if max(inv_metrics["l_elbow_pole"]["med_deg"], inv_metrics["r_elbow_pole"]["med_deg"]) > 45.0:
            flags.append("elbow_pole>45")
        if max(inv_metrics["l_knee_pole"]["med_deg"], inv_metrics["r_knee_pole"]["med_deg"]) > 45.0:
            flags.append("knee_pole>45")
        if max(inv_metrics["l_palm_normal"]["med_deg"], inv_metrics["r_palm_normal"]["med_deg"]) > 60.0:
            flags.append("palm_norm>60")
        if max(inv_metrics["l_foot_fwd"]["med_deg"], inv_metrics["r_foot_fwd"]["med_deg"]) > 40.0:
            flags.append("foot_fwd>40")
        if max(inv_metrics["l_foot_sole"]["med_deg"], inv_metrics["r_foot_sole"]["med_deg"]) > 35.0:
            flags.append("foot_sole>35")

    worst_i = int(np.argmax(per_f_limb))
    return {
        "alpha_60_per_30": round(best_alpha, 4),
        "speed_ratio_vs_nominal_2x": round(best_alpha / 2.0, 3),
        "lag_frames_60hz": int(best_lag),
        "overlap_frames_30hz": ov_n,
        "overlap_ratio_of_mpg": round(float(ov_n / max(Tg, 1)), 3),
        "mean_limb_cos": round(mean_cos, 4),
        "mean_limb_err_deg": round(float(per_f_limb.mean()), 2),
        "med_limb_err_deg": round(float(np.median(per_f_limb)), 2),
        "p90_limb_err_deg": round(float(np.percentile(per_f_limb, 90)), 2),
        "worst_frame_mpg30": int(g_v[worst_i]),
        "worst_frame_soma60": int(s_v[worst_i]),
        "worst_frame_limb_err_deg": round(float(per_f_limb[worst_i]), 2),
        "confidence_tier": conf_tier,
        "flags": flags,
        "invariant_metrics_deg": inv_metrics,
        "signed_bias_deg": signed_bias,
        "hips_tilt_deg": hips_tilt_summary,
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
    bundle: ModelBundle,
    upscale: int = 1,
    save_dbg: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    frames_raw, vmeta = extract_and_decode_mpg(
        mpg_path, zip_path, clip_id, target_fps=30.0, upscale=upscale
    )
    pip = detect_pip_rect(frames_raw)
    frames_masked = mask_pip_frames(frames_raw, pip)

    candidates, max_simul = track_all_candidates(frames_masked, bundle.detector, pip)
    track_summary = [
        {
            "track_id": c["track_id"], "stitched_ids": c.get("stitched_track_ids", [c["track_id"]]),
            "n_obs": c["n_obs"], "coverage": c["coverage"], "span": c["span"],
            "med_area_frac": c["med_area_frac"], "centrality": c["centrality"],
            "pix_motion": c["pix_motion"], "bbox_disp": c["bbox_disp"], "actor_score": c["actor_score"],
        }
        for c in candidates[:6]
    ]

    sd = np.load(str(soma_npz_path), allow_pickle=True)
    soma_poses = sd["poses"].astype(np.float32)
    soma_jnames = [str(x) for x in sd["joint_names"]]

    run_ids = [0]
    if (
        len(candidates) >= 2
        and candidates[1]["actor_score"] > 0.65 * candidates[0]["actor_score"]
        and candidates[0]["coverage"] >= 0.35
        and candidates[1]["coverage"] >= 0.35
    ):
        run_ids = [0, 1]

    best_idx = 0
    best_res: dict[str, Any] | None = None
    best_cmp: dict[str, Any] | None = None
    tie_break_log = []
    for ci in run_ids:
        cand = candidates[ci]
        gout = run_gemx_for_track(frames_masked, cand["boxes_xyxy"], cand["boxes_xys"], bundle)
        kp_mean = float(gout["kp2d_native77"][:, :, 2].mean())
        cmp_d = _align_and_compare(gout["poses_77"], soma_poses, soma_jnames, cand["observed"], kp_mean)
        tie_break_log.append({
            "track_id": cand["track_id"],
            "stitched_ids": cand.get("stitched_track_ids", [cand["track_id"]]),
            "mean_limb_cos": cmp_d.get("mean_limb_cos", -1.0),
            "mean_limb_err_deg": cmp_d.get("mean_limb_err_deg", 999.0),
        })
        if best_cmp is None or cmp_d.get("mean_limb_cos", -1.0) > best_cmp.get("mean_limb_cos", -1.0):
            best_idx = ci
            best_res = gout
            best_cmp = cmp_d

    chosen = candidates[best_idx]
    assert best_res is not None and best_cmp is not None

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

    if save_dbg:
        sample_pairs = best_cmp.get(
            "aligned_pairs_sample",
            [[0, 0], [len(frames_raw) // 2, len(soma_poses) // 2], [len(frames_raw) - 1, len(soma_poses) - 1]],
        )
        dbg_imgs = []
        for g_fi, _ in sample_pairs:
            g_fi = int(np.clip(g_fi, 0, len(frames_raw) - 1))
            im = frames_raw[g_fi].copy()
            if pip is not None:
                x0, y0, x1, y1 = pip["rect_xyxy"]
                cv2.rectangle(im, (x0, y0), (x1 - 1, y1 - 1), (255, 60, 60), 2)
            bx = chosen["boxes_xyxy"][g_fi].astype(int)
            cv2.rectangle(im, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 128), 2)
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
        "max_simultaneous_tracks": max_simul,
        "stitched_track_ids": chosen.get("stitched_track_ids", [chosen["track_id"]]),
        "tracks_top6": track_summary,
        "tie_break": tie_break_log,
        "selected_track_id": chosen["track_id"],
        "primary_observed_frac": round(float(chosen["observed"].mean()), 3),
        "mean_kp2d_conf": round(float(kp_conf.mean()), 3),
        "comparison": best_cmp,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(out_dir / f"{clip_id}_compare.json", report)
    im_d = best_cmp.get("invariant_metrics_deg", {})
    log(
        f"[{clip_id}] {report['elapsed_sec']:5.1f}s | {best_cmp.get('confidence_tier','?'):6s} | "
        f"pip={pip['corner'] if pip else '- ':2s} st={report['stitched_track_ids']} obs={report['primary_observed_frac']:.2f} "
        f"kp={report['mean_kp2d_conf']:.2f} | a={best_cmp.get('alpha_60_per_30')} lag={best_cmp.get('lag_frames_60hz')} "
        f"| limb={best_cmp.get('mean_limb_err_deg')}° HdF={im_d.get('head_fwd',{}).get('med_deg')}° "
        f"PN={im_d.get('l_palm_normal',{}).get('med_deg')}/{im_d.get('r_palm_normal',{}).get('med_deg')}° "
        f"FF={im_d.get('l_foot_fwd',{}).get('med_deg')}/{im_d.get('r_foot_fwd',{}).get('med_deg')}° "
        f"flags={best_cmp.get('flags',[])}"
    )
    return report


def aggregate_audit(out_dir: Path, clips: list[str], out_name: str = "audit_summary.json") -> dict[str, Any]:
    rows = []
    errors = []
    for cid in clips:
        p = out_dir / f"{cid}_compare.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if "error" in r or "error" in r.get("comparison", {}):
            errors.append(r)
        else:
            rows.append(r)

    def _q(vals: list[float]) -> dict[str, float]:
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

    tiers = {"high": 0, "medium": 0, "low": 0}
    for r in rows:
        t = r["comparison"].get("confidence_tier", "low")
        tiers[t] = tiers.get(t, 0) + 1
    high_rows = [r for r in rows if r["comparison"].get("confidence_tier") == "high"]

    def _collect(sub: list[dict[str, Any]], key: str) -> list[float]:
        out = []
        for r in sub:
            d = r["comparison"]["invariant_metrics_deg"].get(key, {})
            if d.get("n", 0) > 0:
                out.append(float(d["med_deg"]))
        return out

    quantiles = {
        "limb_err_deg": _q([float(r["comparison"]["mean_limb_err_deg"]) for r in high_rows]),
        "chest_up": _q(_collect(high_rows, "chest_up")),
        "head_up": _q(_collect(high_rows, "head_up")),
        "head_fwd": _q(_collect(high_rows, "head_fwd")),
        "l_elbow_pole": _q(_collect(high_rows, "l_elbow_pole")),
        "r_elbow_pole": _q(_collect(high_rows, "r_elbow_pole")),
        "l_knee_pole": _q(_collect(high_rows, "l_knee_pole")),
        "r_knee_pole": _q(_collect(high_rows, "r_knee_pole")),
        "l_palm_normal": _q(_collect(high_rows, "l_palm_normal")),
        "r_palm_normal": _q(_collect(high_rows, "r_palm_normal")),
        "l_foot_sole": _q(_collect(high_rows, "l_foot_sole")),
        "r_foot_sole": _q(_collect(high_rows, "r_foot_sole")),
        "l_foot_fwd": _q(_collect(high_rows, "l_foot_fwd")),
        "r_foot_fwd": _q(_collect(high_rows, "r_foot_fwd")),
    }
    flagged = [
        {
            "clip_id": r["clip_id"],
            "soma_mode": r["soma_solver_mode"],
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
            "obs": r["primary_observed_frac"],
            "kp": r["mean_kp2d_conf"],
            "stitched": r["stitched_track_ids"],
            "pip": r["pip_detected"]["corner"] if r["pip_detected"] else None,
        }
        for r in high_rows
        if r["comparison"].get("flags")
    ]
    flagged.sort(key=lambda x: (-len(x["flags"]), -x["limb_err"]))

    by_sub_ht: dict[str, list[dict[str, float]]] = defaultdict(list)
    for r in high_rows:
        if r.get("soma_solver_mode") == "c3d_neural_pure":
            continue
        ht = r["comparison"].get("hips_tilt_deg")
        if not ht or ht.get("n", 0) <= 0:
            continue
        sub = str(r["clip_id"]).split("_")[0]
        by_sub_ht[sub].append(ht)

    per_subject_hips_tilt: dict[str, dict[str, Any]] = {}
    for sub, items in sorted(by_sub_ht.items()):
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
        meets = bool(
            len(items) >= 3
            and abs(med_d) >= 10.0
            and iqr <= 12.0
            and sign_agree >= 0.80
            and abs(sp_soma_med) >= 8.0
            and (med_d * sp_soma_med < 0.0)
        )
        per_subject_hips_tilt[sub] = {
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

    audit = {
        "n_clips_requested": len(clips),
        "n_completed": len(rows),
        "n_errors": len(errors),
        "confidence_tiers": tiers,
        "n_pip_detected": sum(1 for r in rows if r.get("pip_detected") is not None),
        "n_multi_track_simultaneous": sum(1 for r in rows if r.get("max_simultaneous_tracks", 0) > 1),
        "n_stitched_clips": sum(1 for r in rows if len(r.get("stitched_track_ids", [])) > 1),
        "high_conf_quantiles_deg": quantiles,
        "per_subject_hips_tilt": per_subject_hips_tilt,
        "flagged_high_conf": flagged,
        "errors": [{"clip_id": e["clip_id"], "error": e.get("error")} for e in errors],
    }
    _atomic_write_json(out_dir / out_name, audit)
    return audit


def _list_clips_in_zip(zip_path: Path) -> list[str]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        return sorted(
            Path(n).stem for n in zf.namelist() if n.lower().endswith(".mpg")
        )


def launch_multi_gpu(args: argparse.Namespace, clips: list[str]) -> int:
    from gpu_health import is_gpu_smi_healthy, probe_healthy_gpus

    raw_gpus = args.gpus.strip().lower()
    if raw_gpus == "auto":
        healthy_ints = probe_healthy_gpus()
    else:
        req_ints = [int(g.strip().replace("cuda:", "")) for g in args.gpus.split(",") if g.strip()]
        healthy_ints = probe_healthy_gpus(requested=req_ints)
        if not healthy_ints:
            log(f"[warn] None of requested GPUs {req_ints} are healthy; probing all GPUs...")
            healthy_ints = probe_healthy_gpus()
    if not healthy_ints:
        raise RuntimeError("No healthy CUDA GPUs detected for GEM-X")

    gpus = [str(g) for g in healthy_ints]
    num_shards = len(gpus)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    t0 = time.time()
    last_prog: dict[int, float] = {}
    killed_shards: set[int] = set()
    failed_gpu_ids: set[int] = set()
    log(f"Launching {num_shards} GEM-X shard workers across healthy GPUs {gpus} for {len(clips)} clips...")
    for si, gpu_id in enumerate(gpus):
        shard_log = out_dir / f"_shard_{si}.log"
        fh = open(shard_log, "w", encoding="utf-8")
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--zip-path", args.zip_path,
            "--soma-root", args.soma_root,
            "--gemx-config", args.gemx_config,
            "--out-dir", args.out_dir,
            "--upscale", str(args.upscale),
            "--device", "cuda:0",
            "--shard", str(si),
            "--num-shards", str(num_shards),
        ]
        if args.all_in_zip:
            cmd.append("--all-in-zip")
        else:
            cmd.extend(["--clips", *args.clips])
        if args.overwrite:
            cmd.append("--overwrite")
        if args.no_dbg:
            cmd.append("--no-dbg")
        worker_env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id}
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=worker_env)
        procs.append((si, gpu_id, shard_log, p, fh))
        last_prog[si] = t0
        log(f"  spawned shard {si} on cuda:{gpu_id} (CUDA_VISIBLE_DEVICES={gpu_id}, pid={p.pid}) -> {shard_log}")

    while True:
        now = time.time()
        for si, gpu_id, shard_log, p, fh in procs:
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
                log(f"[watchdog] Killing shard {si} on GPU {gpu_id} (pid={p.pid}): {why}")
                try:
                    p.kill()
                except OSError:
                    pass
                killed_shards.add(si)
                failed_gpu_ids.add(int(gpu_id))

        alive = [p for si, _, _, p, _ in procs if si not in killed_shards and p.poll() is None]
        done = sum(1 for c in clips if (out_dir / f"{c}_compare.json").exists())
        el = time.time() - t0
        log(f"  [progress] {done}/{len(clips)} ({100*done/max(1,len(clips)):.1f}%) | alive={len(alive)}/{len(procs)} | {el/60:.1f}m")
        if not alive:
            break
        time.sleep(20)

    rcs = {}
    for si, gpu_id, _, p, fh in procs:
        try:
            fh.close()
        except OSError:
            pass
        if si in killed_shards:
            rcs[f"shard_{si}_cuda:{gpu_id}"] = -9
            failed_gpu_ids.add(int(gpu_id))
        else:
            rcs[f"shard_{si}_cuda:{gpu_id}"] = p.returncode
            if p.returncode != 0:
                failed_gpu_ids.add(int(gpu_id))

    missing_clips = [c for c in clips if not (out_dir / f"{c}_compare.json").exists()]
    recovery_ok = True
    if failed_gpu_ids or missing_clips:
        if missing_clips:
            surviving = probe_healthy_gpus(exclude=failed_gpu_ids)
            if surviving:
                rec_gpu = str(surviving[-1])
                rec_log = out_dir / "_shard_recovery.log"
                log(
                    f"[recovery] Running {len(missing_clips)} missing clip(s) on surviving GPU {rec_gpu} -> {rec_log}"
                )
                cmd_r = [
                    sys.executable, str(Path(__file__).resolve()),
                    "--zip-path", args.zip_path,
                    "--soma-root", args.soma_root,
                    "--gemx-config", args.gemx_config,
                    "--out-dir", args.out_dir,
                    "--upscale", str(args.upscale),
                    "--device", "cuda:0",
                    "--shard", "0",
                    "--num-shards", "1",
                    "--clips", *missing_clips,
                ]
                if args.no_dbg:
                    cmd_r.append("--no-dbg")
                with open(rec_log, "w", encoding="utf-8") as rfh:
                    rr = subprocess.run(
                        cmd_r,
                        stdout=rfh,
                        stderr=subprocess.STDOUT,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": rec_gpu},
                    )
                rcs[f"recovery_cuda:{rec_gpu}"] = rr.returncode
                recovery_ok = rr.returncode == 0
            else:
                log(f"[recovery] ERROR: no surviving GPUs after failure on {sorted(failed_gpu_ids)}")
                recovery_ok = False

    audit_name = f"{Path(args.zip_path).stem}_audit.json" if args.zip_path else "audit_summary.json"
    audit = aggregate_audit(out_dir, clips, out_name=audit_name)
    still_missing = [c for c in clips if not (out_dir / f"{c}_compare.json").exists()]
    log(
        f"ALL SHARDS DONE in {(time.time()-t0)/60:.2f}m | rcs={rcs} | "
        f"ok={audit['n_completed']}/{len(clips)} err={audit['n_errors']} missing={len(still_missing)} | "
        f"tiers={audit['confidence_tiers']} | flagged_high={len(audit['flagged_high_conf'])} | "
        f"pip={audit['n_pip_detected']} stitched={audit['n_stitched_clips']}"
    )
    if failed_gpu_ids or missing_clips:
        return 0 if (recovery_ok and not still_missing) else 1
    return 0 if all(v == 0 for v in rcs.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="CMU-aware GPU NVlabs/GEM-X verification pipeline")
    ap.add_argument("--zip-path", default="", help="Path to allmpg_*.zip")
    ap.add_argument("--mpg-dir", default="", help="Optional directory containing <clip>.mpg")
    ap.add_argument("--soma-root", default="/home/kakakim/Documents/2026/cmu_soma/release")
    ap.add_argument("--gemx-config", default="/home/kakakim/Documents/2026/gem_x/weights/body_video_native77.yaml")
    ap.add_argument("--out-dir", default="/home/kakakim/Documents/2026/cmu_soma/outputs/gemx_proto")
    ap.add_argument("--clips", nargs="*", default=[])
    ap.add_argument("--all-in-zip", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-dbg", action="store_true")
    ap.add_argument("--upscale", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--launch-multi-gpu", action="store_true")
    ap.add_argument("--gpus", default="auto")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    zip_path = Path(args.zip_path) if args.zip_path else None
    if args.all_in_zip:
        assert zip_path is not None
        clips = _list_clips_in_zip(zip_path)
    else:
        clips = list(args.clips)
    if not clips:
        raise SystemExit("Provide --clips or --all-in-zip")

    if args.launch_multi_gpu:
        return launch_multi_gpu(args, clips)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    soma_root = Path(args.soma_root)
    shard_clips = clips[args.shard :: args.num_shards]
    log(f"[shard {args.shard}/{args.num_shards} @ {args.device}] Assigned {len(shard_clips)} / {len(clips)} clips")

    config = load_body_video_config(args.gemx_config)
    config.setdefault("camera", {})["mode"] = "static"
    config["pose"]["batch_size"] = 8
    config["observations"]["batch_size"] = 8
    bundle = ModelBundle(config, device=args.device)

    n_ok = n_skip = n_err = 0
    for cid in shard_clips:
        cmp_p = out_dir / f"{cid}_compare.json"
        if (not args.overwrite) and cmp_p.exists():
            n_skip += 1
            continue
        sub = cid.split("_")[0]
        soma_npz = soma_root / "motions" / sub / f"{cid}.npz"
        mpg_path = Path(args.mpg_dir) / f"{cid}.mpg" if args.mpg_dir else None
        try:
            process_clip(
                cid, zip_path=zip_path, mpg_path=mpg_path,
                soma_npz_path=soma_npz, out_dir=out_dir,
                bundle=bundle, upscale=args.upscale, save_dbg=(not args.no_dbg),
            )
            n_ok += 1
        except Exception as e:
            n_err += 1
            log(f"[{cid}] ERROR: {type(e).__name__}: {e}")
            _atomic_write_json(cmp_p, {"clip_id": cid, "error": f"{type(e).__name__}: {e}"})

    log(f"[shard {args.shard}] DONE ok={n_ok} skip={n_skip} err={n_err}")
    if args.num_shards == 1:
        audit_name = f"{zip_path.stem}_audit.json" if zip_path else "audit_summary.json"
        aggregate_audit(out_dir, clips, out_name=audit_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
