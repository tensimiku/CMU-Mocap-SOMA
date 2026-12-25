#!/usr/bin/env python3
"""Export CMU-Mocap-SOMA release motions (.npz) to frame-balanced ZSTD Parquet shards.

Produces Hugging Face Dataset Viewer-friendly shards containing metadata columns
and real SOMA-X motion tensors (`poses`, `transl`, `scale_params`, `identity_coeffs`),
plus built-in row/frame count and stratified exact round-trip verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


VERIFY_PRIORITY_CLIPS = (
    "15_05",
    "01_01",
    "05_13",
    "28_05",
    "54_11",
    "79_84",
    "144_01",
)

FLOAT_OPTIONAL_COLS = (
    "marker_rmse_inlier_mm",
    "marker_p95_inlier_mm",
    "limb_dir_err_deg",
    "max_ee_ang_vel_deg_s",
    "max_ee_pos_jerk_m_s3",
    "head_dot_up",
)

BOOL_COLS = (
    "is_duplicate",
    "has_amc",
    "has_c3d",
    "frame_match",
    "walking_like",
)


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    f = float(val)
    return None if not np.isfinite(f) else f


def _opt_str(val: Any) -> str:
    if val is None:
        return ""
    return str(val)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def partition_frame_balanced(clips: list[dict[str, Any]], num_shards: int) -> list[list[dict[str, Any]]]:
    """Greedy LPT partition by n_frames_60fps, then sort each shard by clip_id."""
    if num_shards <= 0 or num_shards > len(clips):
        raise ValueError(f"Invalid num_shards={num_shards} for {len(clips)} clips")
    ordered = sorted(clips, key=lambda r: (-int(r["n_frames_60fps"]), str(r["clip_id"])))
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(num_shards)]
    totals = [0] * num_shards
    for row in ordered:
        idx = min(range(num_shards), key=lambda i: (totals[i], len(buckets[i]), i))
        buckets[idx].append(row)
        totals[idx] += int(row["n_frames_60fps"])
    for b in buckets:
        b.sort(key=lambda r: str(r["clip_id"]))
    return buckets


def build_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("clip_id", pa.string()),
            pa.field("subject", pa.string()),
            pa.field("activity_description", pa.string()),
            pa.field("quality_tier", pa.string()),
            pa.field("solver_mode", pa.string()),
            pa.field("route", pa.string()),
            pa.field("is_duplicate", pa.bool_()),
            pa.field("duplicate_group_id", pa.string()),
            pa.field("canonical_clip_id", pa.string()),
            pa.field("fps", pa.float32()),
            pa.field("source_fps", pa.float32()),
            pa.field("n_frames_60fps", pa.int32()),
            pa.field("duration_sec", pa.float32()),
            pa.field("has_amc", pa.bool_()),
            pa.field("has_c3d", pa.bool_()),
            pa.field("frame_match", pa.bool_()),
            pa.field("walking_like", pa.bool_()),
            pa.field("marker_rmse_inlier_mm", pa.float32()),
            pa.field("marker_p95_inlier_mm", pa.float32()),
            pa.field("limb_dir_err_deg", pa.float32()),
            pa.field("max_ee_ang_vel_deg_s", pa.float32()),
            pa.field("max_ee_pos_jerk_m_s3", pa.float32()),
            pa.field("head_dot_up", pa.float32()),
            pa.field("npz_path", pa.string()),
            pa.field("poses", pa.list_(pa.list_(pa.list_(pa.float32())))),
            pa.field("transl", pa.list_(pa.list_(pa.float32()))),
            pa.field("scale_params", pa.list_(pa.float32())),
            pa.field("identity_coeffs", pa.list_(pa.float32())),
        ]
    )


def build_shard_table(
    release_root: Path,
    shard_clips: list[dict[str, Any]],
    schema: pa.Schema,
) -> tuple[pa.Table, int]:
    poses_list: list[np.ndarray] = []
    transl_list: list[np.ndarray] = []
    scale_list: list[np.ndarray] = []
    id_list: list[np.ndarray] = []
    frame_counts: list[int] = []

    meta_cols: dict[str, list[Any]] = {
        "clip_id": [],
        "subject": [],
        "activity_description": [],
        "quality_tier": [],
        "solver_mode": [],
        "route": [],
        "is_duplicate": [],
        "duplicate_group_id": [],
        "canonical_clip_id": [],
        "fps": [],
        "source_fps": [],
        "n_frames_60fps": [],
        "duration_sec": [],
        "has_amc": [],
        "has_c3d": [],
        "frame_match": [],
        "walking_like": [],
        "marker_rmse_inlier_mm": [],
        "marker_p95_inlier_mm": [],
        "limb_dir_err_deg": [],
        "max_ee_ang_vel_deg_s": [],
        "max_ee_pos_jerk_m_s3": [],
        "head_dot_up": [],
        "npz_path": [],
    }

    for row in shard_clips:
        cid = str(row["clip_id"])
        npz_rel = str(row["npz_path"])
        npz_file = release_root / npz_rel
        if not npz_file.is_file():
            raise FileNotFoundError(f"Missing npz for {cid}: {npz_file}")

        with np.load(npz_file, allow_pickle=False) as z:
            poses = np.ascontiguousarray(z["poses"], dtype=np.float32)
            transl = np.ascontiguousarray(z["transl"], dtype=np.float32)
            scale = np.ascontiguousarray(z["scale_params"], dtype=np.float32).reshape(-1)
            ident = np.ascontiguousarray(z["identity_coeffs"], dtype=np.float32).reshape(-1)

        if poses.ndim != 3 or poses.shape[1:] != (77, 3):
            raise ValueError(f"{cid}: unexpected poses shape {poses.shape}")
        if transl.ndim != 2 or transl.shape != (poses.shape[0], 3):
            raise ValueError(f"{cid}: unexpected transl shape {transl.shape}")
        if scale.shape != (60,):
            raise ValueError(f"{cid}: unexpected scale_params shape {scale.shape}")
        if ident.shape != (128,):
            raise ValueError(f"{cid}: unexpected identity_coeffs shape {ident.shape}")
        if not (
            np.isfinite(poses).all()
            and np.isfinite(transl).all()
            and np.isfinite(scale).all()
            and np.isfinite(ident).all()
        ):
            raise ValueError(f"{cid}: non-finite values detected in motion tensors")

        t_len = int(poses.shape[0])
        expected_t = int(row["n_frames_60fps"])
        if t_len != expected_t:
            raise ValueError(f"{cid}: frame mismatch npz={t_len} vs manifest={expected_t}")

        poses_list.append(poses)
        transl_list.append(transl)
        scale_list.append(scale)
        id_list.append(ident)
        frame_counts.append(t_len)

        meta_cols["clip_id"].append(cid)
        meta_cols["subject"].append(str(row["subject"]))
        meta_cols["activity_description"].append(_opt_str(row.get("activity_description")))
        meta_cols["quality_tier"].append(_opt_str(row.get("quality_tier")))
        meta_cols["solver_mode"].append(_opt_str(row.get("solver_mode")))
        meta_cols["route"].append(_opt_str(row.get("route")))
        for bcol in BOOL_COLS:
            meta_cols[bcol].append(bool(row.get(bcol, False)))
        meta_cols["duplicate_group_id"].append(_opt_str(row.get("duplicate_group_id")))
        meta_cols["canonical_clip_id"].append(_opt_str(row.get("canonical_clip_id")))
        meta_cols["fps"].append(float(row["fps"]))
        meta_cols["source_fps"].append(float(row["source_fps"]))
        meta_cols["n_frames_60fps"].append(expected_t)
        meta_cols["duration_sec"].append(float(row["duration_sec"]))
        for fcol in FLOAT_OPTIONAL_COLS:
            meta_cols[fcol].append(_opt_float(row.get(fcol)))
        meta_cols["npz_path"].append(npz_rel)

    n_rows = len(shard_clips)
    t_arr = np.asarray(frame_counts, dtype=np.int64)
    total_t = int(t_arr.sum())
    if total_t * 77 * 3 >= (1 << 31):
        raise OverflowError(f"Shard too large for int32 list offsets: total_t={total_t}")

    clip_offsets = np.zeros(n_rows + 1, dtype=np.int32)
    clip_offsets[1:] = np.cumsum(t_arr, dtype=np.int32)

    # Zero-copy ListArray construction over contiguous float32 buffers
    poses_flat = np.concatenate([p.reshape(-1) for p in poses_list], axis=0)
    poses_vec_off = np.arange(0, (total_t * 77 + 1) * 3, 3, dtype=np.int32)
    poses_frame_off = np.arange(0, (total_t + 1) * 77, 77, dtype=np.int32)
    poses_arr = pa.ListArray.from_arrays(
        pa.array(clip_offsets, type=pa.int32()),
        pa.ListArray.from_arrays(
            pa.array(poses_frame_off, type=pa.int32()),
            pa.ListArray.from_arrays(
                pa.array(poses_vec_off, type=pa.int32()),
                pa.array(poses_flat, type=pa.float32()),
            ),
        ),
    )

    transl_flat = np.concatenate([t.reshape(-1) for t in transl_list], axis=0)
    transl_vec_off = np.arange(0, (total_t + 1) * 3, 3, dtype=np.int32)
    transl_arr = pa.ListArray.from_arrays(
        pa.array(clip_offsets, type=pa.int32()),
        pa.ListArray.from_arrays(
            pa.array(transl_vec_off, type=pa.int32()),
            pa.array(transl_flat, type=pa.float32()),
        ),
    )

    scale_flat = np.concatenate(scale_list, axis=0)
    scale_off = np.arange(0, (n_rows + 1) * 60, 60, dtype=np.int32)
    scale_arr = pa.ListArray.from_arrays(
        pa.array(scale_off, type=pa.int32()),
        pa.array(scale_flat, type=pa.float32()),
    )

    id_flat = np.concatenate(id_list, axis=0)
    id_off = np.arange(0, (n_rows + 1) * 128, 128, dtype=np.int32)
    id_arr = pa.ListArray.from_arrays(
        pa.array(id_off, type=pa.int32()),
        pa.array(id_flat, type=pa.float32()),
    )

    arrays = [pa.array(meta_cols[schema.field(i).name], type=schema.field(i).type) for i in range(len(schema) - 4)]
    arrays.extend([poses_arr, transl_arr, scale_arr, id_arr])
    return pa.Table.from_arrays(arrays, schema=schema), total_t


def verify_shards(
    release_root: Path,
    shard_paths: list[Path],
    ok_clips: list[dict[str, Any]],
) -> dict[str, Any]:
    clip_map = {str(r["clip_id"]): r for r in ok_clips}
    total_rows = 0
    total_frames = 0
    seen_ids: set[str] = set()
    clip_to_shard: dict[str, Path] = {}

    for sp in shard_paths:
        pf = pq.ParquetFile(sp)
        total_rows += pf.metadata.num_rows
        tbl_meta = pf.read(columns=["clip_id", "n_frames_60fps"])
        cids = tbl_meta["clip_id"].to_pylist()
        fcs = tbl_meta["n_frames_60fps"].to_pylist()
        total_frames += sum(int(x) for x in fcs)
        for cid in cids:
            if cid in seen_ids:
                raise AssertionError(f"Duplicate clip_id across shards: {cid}")
            seen_ids.add(cid)
            clip_to_shard[cid] = sp

    expected_rows = len(ok_clips)
    expected_frames = sum(int(r["n_frames_60fps"]) for r in ok_clips)
    if total_rows != expected_rows:
        raise AssertionError(f"Row count mismatch: parquet={total_rows} vs manifest={expected_rows}")
    if total_frames != expected_frames:
        raise AssertionError(f"Frame count mismatch: parquet={total_frames} vs manifest={expected_frames}")
    if seen_ids != set(clip_map.keys()):
        raise AssertionError("clip_id set mismatch between parquet shards and manifest")

    # Pick 10 stratified clips including required priority clips
    selected: list[str] = [cid for cid in VERIFY_PRIORITY_CLIPS if cid in clip_map]
    by_len = sorted(ok_clips, key=lambda r: (int(r["n_frames_60fps"]), str(r["clip_id"])))
    extras = [
        by_len[0]["clip_id"],                    # shortest
        by_len[len(by_len) // 2]["clip_id"],     # median
        by_len[-1]["clip_id"],                   # longest (15_05 if present)
        by_len[len(by_len) // 4]["clip_id"],     # q25
        by_len[(3 * len(by_len)) // 4]["clip_id"],  # q75
        by_len[1]["clip_id"],
    ]
    for cid in extras:
        if cid not in selected:
            selected.append(cid)
        if len(selected) >= 10:
            break

    checked: list[dict[str, Any]] = []
    for cid in selected:
        sp = clip_to_shard[cid]
        row_tbl = pq.read_table(
            sp,
            columns=["clip_id", "n_frames_60fps", "poses", "transl", "scale_params", "identity_coeffs"],
            filters=[("clip_id", "=", cid)],
        )
        if row_tbl.num_rows != 1:
            raise AssertionError(f"{cid}: expected 1 row in {sp}, got {row_tbl.num_rows}")
        row_py = row_tbl.to_pydict()
        p_pq = np.asarray(row_py["poses"][0], dtype=np.float32)
        t_pq = np.asarray(row_py["transl"][0], dtype=np.float32)
        s_pq = np.asarray(row_py["scale_params"][0], dtype=np.float32)
        i_pq = np.asarray(row_py["identity_coeffs"][0], dtype=np.float32)
        nf_pq = int(row_py["n_frames_60fps"][0])

        npz_path = release_root / str(clip_map[cid]["npz_path"])
        with np.load(npz_path, allow_pickle=False) as z:
            p_np = np.asarray(z["poses"], dtype=np.float32)
            t_np = np.asarray(z["transl"], dtype=np.float32)
            s_np = np.asarray(z["scale_params"], dtype=np.float32).reshape(-1)
            i_np = np.asarray(z["identity_coeffs"], dtype=np.float32).reshape(-1)

        if p_pq.shape != p_np.shape or p_pq.shape[0] != nf_pq:
            raise AssertionError(f"{cid}: poses shape mismatch {p_pq.shape} vs {p_np.shape} (n={nf_pq})")
        if not np.array_equal(p_pq, p_np):
            raise AssertionError(f"{cid}: poses values mismatch")
        if not np.array_equal(t_pq, t_np):
            raise AssertionError(f"{cid}: transl values mismatch")
        if not np.array_equal(s_pq, s_np):
            raise AssertionError(f"{cid}: scale_params values mismatch")
        if not np.array_equal(i_pq, i_np):
            raise AssertionError(f"{cid}: identity_coeffs values mismatch")

        checked.append({"clip_id": cid, "shard": sp.name, "frames": nf_pq, "exact_match": True})

    return {
        "total_rows": total_rows,
        "total_frames": total_frames,
        "checked_clips": checked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path("."), help="Root containing manifest.json and motions/")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for Parquet shards (default: <release-root>/data)")
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--row-group-size", type=int, default=16)
    parser.add_argument("--compression-level", type=int, default=3)
    parser.add_argument("--write-checksums", action="store_true", help="Print SHA-256 checksums for all shards")
    args = parser.parse_args()

    t0 = time.perf_counter()
    release_root = args.release_root.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else release_root / "data").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = release_root / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    clips = manifest["clips"]
    ok_clips = sorted(
        [r for r in clips if r.get("status") == "ok"],
        key=lambda r: str(r["clip_id"]),
    )
    print(f"Loaded {len(ok_clips)} ok clips ({sum(int(r['n_frames_60fps']) for r in ok_clips):,} frames) from {manifest_path}")

    # Remove stale shards with matching pattern so directory stays exact
    for stale in sorted(out_dir.glob("train-*-of-*.parquet")):
        stale.unlink()

    schema = build_schema()
    buckets = partition_frame_balanced(ok_clips, args.num_shards)
    shard_paths: list[Path] = []
    shard_stats: list[dict[str, Any]] = []

    for i, bucket in enumerate(buckets):
        shard_name = f"train-{i:05d}-of-{args.num_shards:05d}.parquet"
        shard_path = out_dir / shard_name
        tmp_path = out_dir / f".{shard_name}.tmp"
        table, n_frames = build_shard_table(release_root, bucket, schema)
        pq.write_table(
            table,
            tmp_path,
            row_group_size=args.row_group_size,
            compression="zstd",
            compression_level=args.compression_level,
            write_statistics=True,
            use_dictionary=False,
        )
        os.replace(tmp_path, shard_path)
        size_bytes = shard_path.stat().st_size
        shard_paths.append(shard_path)
        stat = {
            "name": shard_name,
            "rows": table.num_rows,
            "frames": n_frames,
            "bytes": size_bytes,
            "mb": round(size_bytes / (1024 * 1024), 2),
        }
        if args.write_checksums:
            stat["sha256"] = _sha256_file(shard_path)
        shard_stats.append(stat)
        print(
            f"[{i + 1:02d}/{args.num_shards:02d}] {shard_name}: "
            f"rows={table.num_rows:3d}, frames={n_frames:6d}, size={stat['mb']:6.2f} MB"
        )

    total_bytes = sum(s["bytes"] for s in shard_stats)
    print(f"\nTotal Parquet size: {total_bytes / (1024 * 1024):.2f} MB across {len(shard_paths)} shards")
    print("\nSchema:")
    print(schema)

    print("\nRunning round-trip verification...")
    verify = verify_shards(release_root, shard_paths, ok_clips)
    elapsed = time.perf_counter() - t0
    summary = {
        "pyarrow_version": pa.__version__,
        "num_shards": args.num_shards,
        "row_group_size": args.row_group_size,
        "compression": f"zstd(level={args.compression_level})",
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "total_rows": verify["total_rows"],
        "total_frames": verify["total_frames"],
        "elapsed_sec": round(elapsed, 2),
        "checked_clips": verify["checked_clips"],
        "shards": shard_stats,
    }
    print(json.dumps(summary, indent=2))
    print(f"\nOK: verified {verify['total_rows']} rows, {verify['total_frames']:,} frames, {len(verify['checked_clips'])} exact round-trip clips in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
