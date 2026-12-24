#!/usr/bin/env python3
"""Compute a single unified L/R-symmetric scale_params vector for C3D-only Subject 144."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

CLEAN_144_CLIPS = [
    "144_03", "144_04", "144_07", "144_08", "144_11",
    "144_26", "144_27", "144_33", "144_34",
]
LR_PAIRS = [
    (0, 27),   # LeftArm, RightArm
    (1, 28),   # LeftForeArm, RightForeArm
    (2, 29),   # LeftHand, RightHand
    (54, 55),  # LeftShin, RightShin
    (56, 57),  # LeftFoot, RightFoot
    (58, 59),  # LeftToeBase, RightToeBase
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motions-dir", default=str(REPO_ROOT / "motions/144"))
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/subject_144_scale_params.npy"))
    args = ap.parse_args()

    mdir = Path(args.motions_dir)
    sps = []
    for cid in CLEAN_144_CLIPS:
        p = mdir / f"{cid}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as d:
            sps.append(d["scale_params"].reshape(-1).astype(np.float32))
    if len(sps) < 3:
        raise RuntimeError(f"Too few clean Subject 144 clips found in {mdir} (found {len(sps)})")
    med = np.median(np.stack(sps, axis=0), axis=0).astype(np.float32)
    for li, ri in LR_PAIRS:
        m = 0.5 * (float(med[li]) + float(med[ri]))
        med[li] = m
        med[ri] = m
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_p, med)
    print(f"Unified Subject 144 scale_params (from {len(sps)} clean clips) -> {out_p}")
    for li, ri in LR_PAIRS:
        print(f"  idx {li:2d}/{ri:2d}: {med[li]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
