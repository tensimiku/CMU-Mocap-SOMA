#!/usr/bin/env python3
"""Interactive Offline WebGL 2 3D Comparison Viewer for CMU-Mocap-SOMA (all 2,546 clips).

Runs on any machine with only Python stdlib + `numpy` + `scipy` (zero CDN, zero CUDA, zero py-soma-x).
Uses `viewer_assets/soma_mid_rig.npz` (fallback: `soma_low_rig.npz`) for real-time 60 FPS GPU-skinned SOMA-X rendering side-by-side
or overlaid with the aligned original CMU ASF/AMC skeleton (and optional C3D optical markers).

Usage:
    python scripts/compare_viewer.py --root . --port 8765
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cmu_io import load_cmu_asf_amc  # noqa: E402
from soma_skin_rig import compute_soma_skin_matrices  # noqa: E402
from viewer_common import (  # noqa: E402
    find_asf_root,
    find_c3d_root,
    load_aligned_c3d_clip,
)


# ---------------------------------------------------------------------------
# NumPy Rig + Raw CMU Indexer
# ---------------------------------------------------------------------------

class ViewerBackend:
    def __init__(
        self,
        root: Path,
        cmu_asf_dir: str = "",
        cmu_c3d_dir: str = "",
        rig_path: str = "",
    ) -> None:
        self.root = root.resolve()
        self.manifest_path = self.root / "manifest.json"
        self.summary_path = self.root / "dataset_summary.json"
        if rig_path:
            self.rig_path = Path(rig_path).resolve()
        else:
            mid_rig = self.root / "viewer_assets" / "soma_mid_rig.npz"
            low_rig = self.root / "viewer_assets" / "soma_low_rig.npz"
            self.rig_path = mid_rig if mid_rig.exists() else low_rig

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest.json at {self.manifest_path}")
        if not self.rig_path.exists():
            raise FileNotFoundError(f"Missing viewer rig (.npz) at {self.rig_path}")

        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.summary = json.loads(self.summary_path.read_text(encoding="utf-8")) if self.summary_path.exists() else {}
        self.clip_map: dict[str, dict[str, Any]] = {
            r["clip_id"]: r for r in self.manifest["clips"] if r.get("status") == "ok" and r.get("npz_path")
        }

        rig = np.load(self.rig_path, allow_pickle=False)
        self.rig_data: dict[str, np.ndarray] = {k: rig[k] for k in rig.files}
        self.n_bones = int(self.rig_data["n_bones"]) if "n_bones" in self.rig_data else 23
        self.rest_verts = rig["rest_vertices"].astype(np.float32)
        self.faces = rig["faces"].astype(np.int32)
        self.rest_normals = rig["rest_normals"].astype(np.float32)
        self.skin_joints = rig["skin_joints"].astype(np.uint8)
        self.skin_weights = rig["skin_weights"].astype(np.float32)
        self.b23_names = [str(x) for x in rig["body23_names"]]
        self.b23_idx = {n: i for i, n in enumerate(self.b23_names)}
        self.b23_parents = rig["body23_parents"].astype(np.int32)

        # Pre-encode rig JSON once
        assert self.rest_verts.shape[0] <= 65535, (
            f"Viewer rig has {self.rest_verts.shape[0]} vertices (>65535 uint16 WebGL limit)"
        )
        self.rig_json_bytes = json.dumps({
            "n_bones": self.n_bones,
            "rest_vertices": self._b64(self.rest_verts),
            "faces": self._b64(self.faces.astype(np.uint16)),
            "n_verts": int(self.rest_verts.shape[0]),
            "n_faces": int(self.faces.shape[0]),
            "rest_normals": self._b64(self.rest_normals),
            "skin_joints": self._b64(self.skin_joints.astype(np.float32)),
            "skin_weights": self._b64(self.skin_weights),
            "body23_names": self.b23_names,
            "body23_parents": self.b23_parents.tolist(),
        }).encode("utf-8")

        # Auto-detect raw CMU ASF/AMC and C3D directories
        self.asf_map: dict[str, str] = {}
        self.amc_map: dict[str, str] = {}
        self.c3d_map: dict[str, str] = {}
        self.asf_root = self._find_asf_root(cmu_asf_dir)
        if self.asf_root is not None:
            for dp, _, files in os.walk(self.asf_root):
                sub = os.path.basename(dp)
                for fn in files:
                    low = fn.lower()
                    full = os.path.join(dp, fn)
                    if low.endswith(".asf"):
                        self.asf_map[sub] = full
                        self.asf_map[sub.lstrip("0") or "0"] = full
                    elif low.endswith(".amc"):
                        stem = os.path.splitext(fn)[0]
                        self.amc_map[stem] = full

        self.c3d_root = self._find_c3d_root(cmu_c3d_dir)
        self._has_c3d_pkg = False
        if self.c3d_root is not None:
            try:
                import c3d  # noqa: F401
                self._has_c3d_pkg = True
                for dp, _, files in os.walk(self.c3d_root):
                    for fn in files:
                        if fn.lower().endswith(".c3d"):
                            self.c3d_map[os.path.splitext(fn)[0]] = os.path.join(dp, fn)
            except ImportError:
                self.c3d_root = None

        self._lock = threading.Lock()
        self._manifest_mtime_ns = self.manifest_path.stat().st_mtime_ns
        self._summary_mtime_ns = self.summary_path.stat().st_mtime_ns if self.summary_path.exists() else 0
        self.manifest_json_bytes = self._build_manifest_bytes()
        self._clip_cache: dict[str, tuple[int, bytes]] = {}
        self._cache_order: list[str] = []

    def _build_manifest_bytes(self) -> bytes:
        return json.dumps({
            "dataset": self.manifest.get("dataset", "CMU-Mocap-SOMA"),
            "summary": {
                "total_converted": self.summary.get("total_clips_converted", len(self.clip_map)),
                "total_hours": self.summary.get("total_hours"),
                "quality_tiers": self.summary.get("quality_tiers", {}),
                "solver_modes": self.summary.get("solver_modes", {}),
                "duplicate_clips_tagged": self.summary.get("duplicate_clips_tagged"),
            },
            "has_raw_asf": len(self.amc_map) > 0,
            "raw_asf_count": len(self.amc_map),
            "has_raw_c3d": len(self.c3d_map) > 0,
            "raw_c3d_count": len(self.c3d_map),
            "clips": [r for r in self.manifest["clips"] if r.get("status") == "ok"],
        }).encode("utf-8")

    def get_manifest_bytes(self) -> bytes:
        man_mt = self.manifest_path.stat().st_mtime_ns
        sum_mt = self.summary_path.stat().st_mtime_ns if self.summary_path.exists() else 0
        with self._lock:
            if man_mt != self._manifest_mtime_ns or sum_mt != self._summary_mtime_ns:
                self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self.summary = json.loads(self.summary_path.read_text(encoding="utf-8")) if self.summary_path.exists() else {}
                self.clip_map = {
                    r["clip_id"]: r for r in self.manifest["clips"] if r.get("status") == "ok" and r.get("npz_path")
                }
                self._manifest_mtime_ns = man_mt
                self._summary_mtime_ns = sum_mt
                self.manifest_json_bytes = self._build_manifest_bytes()
                self._clip_cache.clear()
                self._cache_order.clear()
            return self.manifest_json_bytes

    @staticmethod
    def _b64(arr: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

    def _find_asf_root(self, hint: str) -> Path | None:
        return find_asf_root(self.root, hint)

    def _find_c3d_root(self, hint: str) -> Path | None:
        return find_c3d_root(self.root, hint)

    def _soma_fk_and_skin(self, npz_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
        d = np.load(npz_path, allow_pickle=False)
        poses77 = d["poses"].astype(np.float32)       # (T, 77, 3)
        transl = d["transl"].astype(np.float32)       # (T, 3)
        sp = d["scale_params"].astype(np.float32).reshape(-1)  # (60,)
        M, wp = compute_soma_skin_matrices(self.rig_data, poses77, transl, sp)
        return M, wp.astype(np.float32), int(poses77.shape[0])

    def _load_aligned_cmu(self, rec: dict[str, Any]) -> dict[str, Any] | None:
        cid = rec["clip_id"]
        sub = rec["subject"]
        amc_p = self.amc_map.get(cid)
        asf_p = self.asf_map.get(sub) or self.asf_map.get(sub.lstrip("0") or "0")
        if not amc_p or not asf_p:
            return None
        cmu = load_cmu_asf_amc(asf_p, amc_p)
        gp = cmu["global_positions"].astype(np.float64)
        gr = cmu["global_rotations"].astype(np.float64)
        idx = cmu["idx"]
        F = gp.shape[0]
        if F < 2:
            return None

        # Same leading/trailing zero-frame trim as asf_cleaner.py
        root_p = gp[:, idx["root"]]
        root_norm = np.linalg.norm(root_p, axis=-1)
        root_dp = np.linalg.norm(np.diff(root_p, axis=0), axis=-1)
        ts = 0
        te = F
        k = 0
        while k < F - 1 and root_norm[k] < 1e-4:
            k += 1
        if 0 < k < F - 1 and root_dp[k - 1] > 0.15:
            ts = k
        elif F > 4 and root_dp[0] > 0.25:
            ts = 1
        ke = F - 1
        while ke > ts + 1 and root_norm[ke] < 1e-4:
            ke -= 1
        if ke < F - 1 and root_dp[ke] > 0.15:
            te = ke + 1
        elif te - ts > 4 and root_dp[te - 2] > 0.25:
            te -= 1

        gp = gp[ts:te]
        gr = gr[ts:te]
        stride = 2 if rec.get("source_fps", 120.0) >= 100.0 else 1
        gp = gp[::stride]
        gr = gr[::stride]

        # Frame-0 horizontal facing onto +Z
        lat0 = 0.5 * ((gp[0, idx["lfemur"]] - gp[0, idx["rfemur"]]) + (gp[0, idx["lhumerus"]] - gp[0, idx["rhumerus"]]))
        fwd0 = np.cross(lat0, np.array([0.0, 1.0, 0.0]))
        if np.linalg.norm(fwd0) < 1e-6:
            fwd0 = np.array([0.0, 0.0, 1.0])
        yaw0 = math.atan2(float(fwd0[0]), float(fwd0[2]))
        c, s = math.cos(-yaw0), math.sin(-yaw0)
        Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        gp = np.einsum("ij,tnj->tni", Ry, gp)
        gr = np.einsum("ij,tnjk->tnik", Ry, gr)

        xz0 = gp[0, idx["root"], [0, 2]].copy()
        gp[:, :, 0] -= xz0[0]
        gp[:, :, 2] -= xz0[1]
        foot_ids = [idx[j] for j in ("lfoot", "ltoes", "rfoot", "rtoes") if j in idx]
        min_y = float(np.percentile(gp[:, foot_ids, 1], 1.0)) if foot_ids else float(gp[:, :, 1].min())
        gp[:, :, 1] -= min_y

        hi = idx["head"]
        return {
            "names": cmu["names"],
            "parents": cmu["parents"],
            "jp": gp.astype(np.float32),
            "head_up": gr[:, hi, :, 1].astype(np.float32),
            "head_fwd": gr[:, hi, :, 2].astype(np.float32),
            "trim_start": int(ts),
            "trim_end": int(te),
            "stride": int(stride),
        }

    def _load_aligned_c3d(
        self,
        rec: dict[str, Any],
        soma_jp: np.ndarray,
        cmu_info: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if not self._has_c3d_pkg:
            return None
        c3d_p = self.c3d_map.get(rec["clip_id"])
        if not c3d_p:
            return None
        return load_aligned_c3d_clip(
            c3d_p,
            rec,
            soma_jp,
            self.b23_idx,
            cmu_trim_start=(cmu_info["trim_start"] if cmu_info is not None else 0),
            cmu_trim_end=(cmu_info["trim_end"] if cmu_info is not None else 0),
            cmu_stride=(cmu_info["stride"] if cmu_info is not None else 0),
            cmu_root_pos=(cmu_info["jp"][:, 0] if cmu_info is not None else None),
        )

    def get_clip_payload(self, cid: str) -> bytes | None:
        self.get_manifest_bytes()
        rec = self.clip_map.get(cid)
        if rec is None:
            return None
        npz_path = self.root / rec["npz_path"]
        npz_mt = npz_path.stat().st_mtime_ns
        with self._lock:
            cached = self._clip_cache.get(cid)
            if cached is not None and cached[0] == npz_mt:
                return cached[1]

        M, soma_jp, T_soma = self._soma_fk_and_skin(npz_path)

        cmu_info = None
        if rec.get("has_amc"):
            try:
                cmu_info = self._load_aligned_cmu(rec)
            except Exception as e:
                print(f"[WARN] CMU load failed for {cid}: {e}", flush=True)

        c3d_info = None
        if rec.get("has_c3d") and self._has_c3d_pkg:
            try:
                c3d_info = self._load_aligned_c3d(rec, soma_jp, cmu_info)
            except Exception as e:
                print(f"[WARN] C3D load failed for {cid}: {e}", flush=True)

        payload: dict[str, Any] = {
            "clip_id": cid,
            "meta": rec,
            "n_frames": int(T_soma),
            "fps": 60.0,
            "soma_bones": self._b64(M),
            "soma_jp": self._b64(soma_jp),
        }
        if cmu_info is not None:
            # Handle rare partial-length clips cleanly
            T_c = min(T_soma, cmu_info["jp"].shape[0])
            payload["cmu"] = {
                "n_frames": int(T_c),
                "n_joints": int(cmu_info["jp"].shape[1]),
                "names": cmu_info["names"],
                "parents": cmu_info["parents"],
                "jp": self._b64(cmu_info["jp"][:T_c]),
                "head_up": self._b64(cmu_info["head_up"][:T_c]),
                "head_fwd": self._b64(cmu_info["head_fwd"][:T_c]),
            }
        if c3d_info is not None:
            payload["c3d"] = {
                "n_frames": c3d_info["n_frames"],
                "n_markers": c3d_info["n_markers"],
                "pts": self._b64(c3d_info["pts"]),
                "mask": self._b64(c3d_info["mask"]),
            }

        raw = json.dumps(payload).encode("utf-8")
        with self._lock:
            self._clip_cache[cid] = (npz_mt, raw)
            if cid in self._cache_order:
                self._cache_order.remove(cid)
            self._cache_order.append(cid)
            while len(self._cache_order) > 12:
                old = self._cache_order.pop(0)
                self._clip_cache.pop(old, None)
        return raw


# ---------------------------------------------------------------------------
# Zero-CDN Offline WebGL 2 HTML/JS App
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CMU-Mocap-SOMA Interactive 3D Comparison Viewer</title>
<style>
  :root {
    --bg: #0b0f17; --panel: #121824; --panel2: #182132; --border: #263248;
    --text: #e6edf7; --muted: #8ea0bb; --accent: #38bdf8; --accent2: #34d399;
    --gold: #f59e0b; --silver: #94a3b8; --bronze: #ea580c; --danger: #f43f5e;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: var(--bg); color: var(--text); font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; font-size: 13px; }
  #app { display: grid; grid-template-columns: 320px 1fr; height: 100%; }
  #sidebar { background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }
  .sb-head { padding: 12px; border-bottom: 1px solid var(--border); }
  .sb-title { font-size: 15px; font-weight: 700; letter-spacing: -0.02em; display: flex; justify-content: space-between; align-items: center; }
  .sb-sub { font-size: 11px; color: var(--muted); margin-top: 3px; }
  #search { width: 100%; margin-top: 9px; padding: 7px 10px; background: var(--bg); border: 1px solid var(--border); border-radius: 6px; color: var(--text); outline: none; }
  #search:focus { border-color: var(--accent); }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 8px; }
  .chip { font-size: 10.5px; padding: 3px 7px; border-radius: 999px; border: 1px solid var(--border); background: var(--panel2); color: var(--muted); cursor: pointer; user-select: none; }
  .chip.active { background: rgba(56,189,248,0.18); border-color: var(--accent); color: #e0f2fe; }
  .sort-row { display: flex; align-items: center; gap: 6px; margin-top: 8px; }
  #sortSel { flex: 1; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 4px 6px; font-size: 11px; }
  #countLbl { font-size: 11px; color: var(--muted); white-space: nowrap; }
  #clipList { flex: 1; overflow-y: auto; padding: 6px; }
  .citem { padding: 7px 9px; border-radius: 6px; cursor: pointer; margin-bottom: 3px; border: 1px solid transparent; }
  .citem:hover { background: var(--panel2); }
  .citem.active { background: rgba(56,189,248,0.14); border-color: var(--accent); }
  .c-top { display: flex; justify-content: space-between; align-items: center; gap: 4px; }
  .c-id { font-weight: 600; font-family: ui-monospace, monospace; font-size: 12px; }
  .badges { display: flex; gap: 3px; }
  .b { font-size: 9px; font-weight: 700; padding: 1px 4px; border-radius: 3px; text-transform: uppercase; }
  .b-gold { background: rgba(245,158,11,0.22); color: #fcd34d; }
  .b-silver { background: rgba(148,163,184,0.22); color: #cbd5e1; }
  .b-bronze { background: rgba(234,88,12,0.25); color: #fdba74; }
  .b-hd { background: rgba(244,63,94,0.25); color: #fda4af; }
  .b-dup { background: rgba(168,85,247,0.25); color: #d8b4fe; }
  .c-desc { font-size: 10.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 2px; }
  .c-met { font-size: 10px; color: #64748b; margin-top: 1px; font-family: ui-monospace, monospace; }

  #main { display: flex; flex-direction: column; position: relative; min-width: 0; min-height: 0; }
  #toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--border); }
  .btn { padding: 4px 9px; border-radius: 5px; border: 1px solid var(--border); background: var(--panel2); color: var(--text); font-size: 11px; cursor: pointer; }
  .btn:hover { border-color: #4b6186; }
  .btn.active { background: rgba(56,189,248,0.22); border-color: var(--accent); color: #e0f2fe; }
  .sep { width: 1px; height: 18px; background: var(--border); margin: 0 2px; }
  #viewWrap { flex: 1; position: relative; min-height: 0; }
  #gl { width: 100%; height: 100%; display: block; cursor: grab; }
  #gl:active { cursor: grabbing; }
  #hud { position: absolute; top: 12px; left: 12px; background: rgba(12,17,27,0.82); backdrop-filter: blur(8px); border: 1px solid rgba(56,76,108,0.65); border-radius: 8px; padding: 10px 12px; max-width: 440px; pointer-events: none; }
  #hud h2 { font-size: 14px; font-family: ui-monospace, monospace; margin-bottom: 3px; }
  #hud .hdesc { font-size: 11px; color: #b8c7dc; margin-bottom: 6px; }
  #hud table { border-collapse: collapse; font-size: 11px; font-family: ui-monospace, monospace; }
  #hud td { padding: 1px 8px 1px 0; color: var(--muted); }
  #hud td.v { color: var(--text); }
  #legend { position: absolute; top: 12px; right: 12px; background: rgba(12,17,27,0.78); border: 1px solid rgba(56,76,108,0.55); border-radius: 7px; padding: 7px 10px; font-size: 11px; pointer-events: none; color: var(--muted); line-height: 1.5; }
  #legend span.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }
  #loading { position: absolute; inset: 0; display: none; align-items: center; justify-content: center; background: rgba(11,15,23,0.45); font-size: 14px; font-weight: 600; }
  #timeline { display: flex; align-items: center; gap: 10px; padding: 9px 14px; background: var(--panel); border-top: 1px solid var(--border); }
  #scrubber { flex: 1; accent-color: var(--accent); cursor: pointer; }
  #frameLbl { font-family: ui-monospace, monospace; font-size: 11px; color: var(--muted); min-width: 150px; text-align: right; }
</style>
</head>
<body>
<div id="app">
  <aside id="sidebar">
    <div class="sb-head">
      <div class="sb-title"><span>CMU-Mocap-SOMA</span><span id="srcInfo" style="font-size:10px;color:#34d399;"></span></div>
      <div class="sb-sub" id="sbSub">Loading manifest...</div>
      <input id="search" placeholder="Search clip ID, subject, activity..." />
      <div class="chips" id="chips"></div>
      <div class="sort-row">
        <select id="sortSel">
          <option value="id">Sort: Clip ID</option>
          <option value="rmse">Sort: Worst Marker RMSE</option>
          <option value="limb">Sort: Worst Limb Err</option>
          <option value="jerk">Sort: Highest Jerk</option>
          <option value="av">Sort: Highest EE AngVel</option>
          <option value="len">Sort: Longest</option>
        </select>
        <span id="countLbl">0</span>
      </div>
    </div>
    <div id="clipList"></div>
  </aside>

  <section id="main">
    <div id="toolbar">
      <button class="btn active" id="modeSbs">Side-by-Side</button>
      <button class="btn" id="modeOvl">Overlay (O)</button>
      <div class="sep"></div>
      <button class="btn active" id="togCmu">CMU Orig</button>
      <button class="btn active" id="togMesh">SOMA Mesh</button>
      <button class="btn" id="togSomaSkel">SOMA Bones</button>
      <button class="btn active" id="togC3d">C3D Markers</button>
      <button class="btn active" id="togTraj">Trail</button>
      <button class="btn active" id="togFollow">Follow Root</button>
      <button class="btn active" id="togGrid">Grid</button>
      <div class="sep"></div>
      <button class="btn" data-cam="34">3/4 (1)</button>
      <button class="btn" data-cam="front">Front (2)</button>
      <button class="btn" data-cam="side">Side (3)</button>
      <button class="btn" data-cam="back">Back (4)</button>
      <button class="btn" data-cam="top">Top (5)</button>
    </div>

    <div id="viewWrap">
      <canvas id="gl"></canvas>
      <div id="hud"><h2>Select a clip</h2></div>
      <div id="legend">
        <div><span class="dot" style="background:#46dcff"></span>CMU Left &nbsp;<span class="dot" style="background:#ff824b"></span>Right &nbsp;<span class="dot" style="background:#dcefe8"></span>Center</div>
        <div><span class="dot" style="background:#5fff82"></span>Head +Y Up &nbsp;<span class="dot" style="background:#ffeb5a"></span>Head +Z Fwd</div>
        <div><span class="dot" style="background:#34d399"></span>C3D Optical &nbsp;<span class="dot" style="background:#b8cbe0"></span>SOMA-X Mesh</div>
        <div style="margin-top:4px;font-size:10px;color:#64748b">L-drag: Orbit · R/Shift-drag: Pan · Wheel: Zoom</div>
      </div>
      <div id="loading">Loading clip...</div>
    </div>

    <div id="timeline">
      <button class="btn" id="prevClip" title="Prev Clip ([)">⏮</button>
      <button class="btn" id="stepBack" title="Prev Frame (←)">◀</button>
      <button class="btn active" id="playBtn" title="Play/Pause (Space)">Pause</button>
      <button class="btn" id="stepFwd" title="Next Frame (→)">▶</button>
      <button class="btn" id="nextClip" title="Next Clip (])">⏭</button>
      <select id="speedSel" class="btn">
        <option value="0.25">0.25x</option>
        <option value="0.5">0.5x</option>
        <option value="1" selected>1.0x</option>
        <option value="2">2.0x</option>
      </select>
      <input id="scrubber" type="range" min="0" max="1" value="0" step="1" />
      <span id="frameLbl">0 / 0 (0.00s)</span>
    </div>
  </section>
</div>

<script>
"use strict";

function b64ToFloat32(b64) {
  const s = atob(b64); const u8 = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
  return new Float32Array(u8.buffer);
}
function b64ToUint16(b64) {
  const s = atob(b64); const u8 = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
  return new Uint16Array(u8.buffer);
}
function b64ToUint8(b64) {
  const s = atob(b64); const u8 = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
  return u8;
}

// --- Minimal 3D Math (column-major Float32Array mat4) ---
function m4Identity() { const m = new Float32Array(16); m[0]=m[5]=m[10]=m[15]=1; return m; }
function m4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c*4+r] = a[0*4+r]*b[c*4+0] + a[1*4+r]*b[c*4+1] + a[2*4+r]*b[c*4+2] + a[3*4+r]*b[c*4+3];
  }
  return o;
}
function m4Persp(fovDeg, aspect, zn, zf) {
  const f = 1 / Math.tan(fovDeg * Math.PI / 360), m = new Float32Array(16);
  m[0]=f/aspect; m[5]=f; m[10]=(zf+zn)/(zn-zf); m[11]=-1; m[14]=(2*zf*zn)/(zn-zf);
  return m;
}
function v3Sub(a,b){return [a[0]-b[0],a[1]-b[1],a[2]-b[2]];}
function v3Cross(a,b){return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function v3Norm(a){const l=Math.hypot(a[0],a[1],a[2])||1;return [a[0]/l,a[1]/l,a[2]/l];}
function m4LookAt(eye, tgt) {
  const f = v3Norm(v3Sub(tgt, eye)), s = v3Norm(v3Cross(f, [0,1,0])), u = v3Cross(s, f);
  const m = m4Identity();
  m[0]=s[0]; m[4]=s[1]; m[8]=s[2];
  m[1]=u[0]; m[5]=u[1]; m[9]=u[2];
  m[2]=-f[0]; m[6]=-f[1]; m[10]=-f[2];
  m[12]=-(s[0]*eye[0]+s[1]*eye[1]+s[2]*eye[2]);
  m[13]=-(u[0]*eye[0]+u[1]*eye[1]+u[2]*eye[2]);
  m[14]=(f[0]*eye[0]+f[1]*eye[1]+f[2]*eye[2]);
  return m;
}
function buildSegmentMat(p0, p1, radius) {
  const d = v3Sub(p1, p0), len = Math.hypot(d[0],d[1],d[2]);
  if (len < 1e-4) return null;
  const y = [d[0]/len, d[1]/len, d[2]/len];
  const ref = Math.abs(y[1]) < 0.9 ? [0,1,0] : [1,0,0];
  const x = v3Norm(v3Cross(ref, y)), z = v3Cross(x, y);
  const m = new Float32Array(16);
  m[0]=x[0]*radius; m[1]=x[1]*radius; m[2]=x[2]*radius;
  m[4]=y[0]*len;    m[5]=y[1]*len;    m[6]=y[2]*len;
  m[8]=z[0]*radius; m[9]=z[1]*radius; m[10]=z[2]*radius;
  m[12]=p0[0]; m[13]=p0[1]; m[14]=p0[2]; m[15]=1;
  return m;
}
function buildSphereMat(p, r) {
  const m = new Float32Array(16);
  m[0]=r; m[5]=r; m[10]=r; m[12]=p[0]; m[13]=p[1]; m[14]=p[2]; m[15]=1;
  return m;
}

// --- WebGL 2 Setup ---
const canvas = document.getElementById("gl");
const gl = canvas.getContext("webgl2", {antialias: true, alpha: false});
if (!gl) { alert("WebGL 2 is required for compare_viewer.py"); }

function compileShader(type, src) {
  const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
function makeProg(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}

const SKIN_VS = `#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_nrm;
layout(location=2) in vec4 a_j;
layout(location=3) in vec4 a_w;
uniform mat4 u_vp;
uniform mat4 u_bones[55];
uniform vec3 u_offset;
out vec3 v_pos;
out vec3 v_nrm;
void main() {
  int j0 = int(a_j.x + 0.5), j1 = int(a_j.y + 0.5), j2 = int(a_j.z + 0.5), j3 = int(a_j.w + 0.5);
  vec4 p4 = vec4(a_pos, 1.0);
  vec3 wp = a_w.x * (u_bones[j0] * p4).xyz + a_w.y * (u_bones[j1] * p4).xyz
          + a_w.z * (u_bones[j2] * p4).xyz + a_w.w * (u_bones[j3] * p4).xyz;
  vec3 wn = a_w.x * (mat3(u_bones[j0]) * a_nrm) + a_w.y * (mat3(u_bones[j1]) * a_nrm)
          + a_w.z * (mat3(u_bones[j2]) * a_nrm) + a_w.w * (mat3(u_bones[j3]) * a_nrm);
  v_pos = wp + u_offset;
  v_nrm = normalize(wn);
  gl_Position = u_vp * vec4(v_pos, 1.0);
}`;

const LIT_FS = `#version 300 es
precision mediump float;
in vec3 v_pos;
in vec3 v_nrm;
uniform vec3 u_eye;
uniform vec3 u_base;
uniform float u_alpha;
out vec4 fragColor;
void main() {
  vec3 N = normalize(v_nrm);
  vec3 V = normalize(u_eye - v_pos);
  vec3 L1 = normalize(vec3(-0.55, 0.72, 0.55));
  vec3 L2 = normalize(vec3(0.65, 0.30, -0.45));
  float d1 = max(dot(N, L1), 0.0);
  float d2 = max(dot(N, L2), 0.0);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
  vec3 col = u_base * (0.24 + 0.70 * d1) + vec3(0.28,0.38,0.52) * (0.35 * d2) + vec3(0.38,0.68,0.92) * (0.24 * rim);
  fragColor = vec4(col, u_alpha);
}`;

const INST_VS = `#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_nrm;
layout(location=2) in mat4 a_inst;
layout(location=6) in vec3 a_col;
uniform mat4 u_vp;
out vec3 v_pos;
out vec3 v_nrm;
out vec3 v_col;
void main() {
  vec4 wp = a_inst * vec4(a_pos, 1.0);
  v_pos = wp.xyz;
  v_nrm = normalize(mat3(a_inst) * a_nrm);
  v_col = a_col;
  gl_Position = u_vp * wp;
}`;

const INST_FS = `#version 300 es
precision mediump float;
in vec3 v_pos;
in vec3 v_nrm;
in vec3 v_col;
uniform vec3 u_eye;
out vec4 fragColor;
void main() {
  vec3 N = normalize(v_nrm);
  vec3 L = normalize(vec3(-0.45, 0.80, 0.45));
  float d = max(dot(N, L), 0.0);
  fragColor = vec4(v_col * (0.38 + 0.65 * d), 1.0);
}`;

const LINE_VS = `#version 300 es
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_col;
uniform mat4 u_vp;
out vec3 v_col;
void main() { v_col = a_col; gl_Position = u_vp * vec4(a_pos, 1.0); }`;
const LINE_FS = `#version 300 es
precision mediump float;
in vec3 v_col;
out vec4 fragColor;
void main() { fragColor = vec4(v_col, 1.0); }`;

const skinProg = makeProg(SKIN_VS, LIT_FS);
const instProg = makeProg(INST_VS, INST_FS);
const lineProg = makeProg(LINE_VS, LINE_FS);

// Build unit cylinder (Y in [0,1], radius 1) and low-poly sphere
function makeCylinderVAO(segs = 10) {
  const pos = [], nrm = [], idx = [];
  for (let i = 0; i <= segs; i++) {
    const a = i / segs * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
    pos.push(c, 0, s, c, 1, s); nrm.push(c, 0, s, c, 0, s);
  }
  for (let i = 0; i < segs; i++) {
    const k = i * 2; idx.push(k, k+1, k+2, k+2, k+1, k+3);
  }
  return buildInstVAO(new Float32Array(pos), new Float32Array(nrm), new Uint16Array(idx));
}
function makeSphereVAO(lat = 6, lon = 10) {
  const pos = [], nrm = [], idx = [];
  for (let y = 0; y <= lat; y++) {
    const v = y / lat * Math.PI, sy = Math.sin(v), cy = Math.cos(v);
    for (let x = 0; x <= lon; x++) {
      const u = x / lon * Math.PI * 2, cx = Math.cos(u), sx = Math.sin(u);
      pos.push(sy*cx, cy, sy*sx); nrm.push(sy*cx, cy, sy*sx);
    }
  }
  for (let y = 0; y < lat; y++) for (let x = 0; x < lon; x++) {
    const a = y*(lon+1)+x, b = a+lon+1;
    idx.push(a, b, a+1, a+1, b, b+1);
  }
  return buildInstVAO(new Float32Array(pos), new Float32Array(nrm), new Uint16Array(idx));
}
function buildInstVAO(pos, nrm, idx) {
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
  const instMatBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, instMatBuf);
  for (let c = 0; c < 4; c++) {
    gl.enableVertexAttribArray(2+c);
    gl.vertexAttribPointer(2+c, 4, gl.FLOAT, false, 64, c*16);
    gl.vertexAttribDivisor(2+c, 1);
  }
  const instColBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, instColBuf);
  gl.enableVertexAttribArray(6); gl.vertexAttribPointer(6, 3, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(6, 1);
  gl.bindVertexArray(null);
  return {vao, count: idx.length, instMatBuf, instColBuf};
}
const cylMesh = makeCylinderVAO(10);
const sphMesh = makeSphereVAO(6, 10);

// Static floor grid lines
function makeGrid() {
  const verts = [], cols = [];
  const half = 6, step = 0.5;
  for (let i = -half; i <= half; i += step) {
    const major = Math.abs(i % 1.0) < 1e-4;
    const c = (Math.abs(i) < 1e-4) ? [0.32, 0.48, 0.68] : (major ? [0.18, 0.24, 0.34] : [0.12, 0.16, 0.23]);
    verts.push(i, 0, -half, i, 0, half); cols.push(...c, ...c);
    verts.push(-half, 0, i, half, 0, i); cols.push(...c, ...c);
  }
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const cb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, cb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cols), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);
  return {vao, count: verts.length / 3};
}
const gridMesh = makeGrid();
const trajVAO = gl.createVertexArray();
const trajPosBuf = gl.createBuffer();
const trajColBuf = gl.createBuffer();
gl.bindVertexArray(trajVAO);
gl.bindBuffer(gl.ARRAY_BUFFER, trajPosBuf); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
gl.bindBuffer(gl.ARRAY_BUFFER, trajColBuf); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);

// --- Application State ---
const state = {
  rig: null, somaVAO: null, somaIdxCount: 0,
  allClips: [], filtered: [], activeIdx: -1, clip: null, listLimit: 300,
  filter: "all", sort: "id", search: "",
  overlay: false, showCmu: true, showMesh: true, showSomaSkel: false, showC3d: true, showTraj: true, followRoot: true, showGrid: true,
  playing: true, speed: 1.0, frame: 0.0,
  camYaw: 0.65, camPitch: 0.24, camDist: 4.3, camTgt: [0, 0.90, 0],
};

const CMU_LEFT = new Set(["lhipjoint","lfemur","ltibia","lfoot","ltoes","lclavicle","lhumerus","lradius","lwrist","lhand","lfingers","lthumb"]);
const CMU_RIGHT = new Set(["rhipjoint","rfemur","rtibia","rfoot","rtoes","rclavicle","rhumerus","rradius","rwrist","rhand","rfingers","rthumb"]);

const FILTER_DEFS = [
  ["all", "All"], ["gold", "Gold"], ["silver", "Silver"], ["bronze", "Bronze"],
  ["hybrid", "C3D Hybrid"], ["override", "Head Fix"], ["pure", "C3D Pure/144"], ["amc", "AMC-Only"], ["dup", "Duplicates"],
];
const chipsEl = document.getElementById("chips");
FILTER_DEFS.forEach(([k, label]) => {
  const d = document.createElement("span");
  d.className = "chip" + (k === "all" ? " active" : "");
  d.textContent = label;
  d.onclick = () => {
    state.filter = k;
    chipsEl.querySelectorAll(".chip").forEach(x => x.classList.remove("active"));
    d.classList.add("active");
    applyFilter();
  };
  chipsEl.appendChild(d);
});

function applyFilter() {
  const q = state.search.trim().toLowerCase();
  let arr = state.allClips.filter(c => {
    if (state.filter === "gold" && c.quality_tier !== "gold") return false;
    if (state.filter === "silver" && c.quality_tier !== "silver") return false;
    if (state.filter === "bronze" && c.quality_tier !== "bronze") return false;
    if (state.filter === "hybrid" && c.solver_mode !== "c3d_neural_hybrid") return false;
    if (state.filter === "override" && c.solver_mode !== "c3d_neural_override") return false;
    if (state.filter === "pure" && c.solver_mode !== "c3d_neural_pure") return false;
    if (state.filter === "amc" && c.solver_mode !== "asf_amc_temporal") return false;
    if (state.filter === "dup" && !c.is_duplicate) return false;
    if (q) {
      const hay = `${c.clip_id} ${c.subject} ${c.activity_description || ""} ${c.solver_mode}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  const s = state.sort;
  arr.sort((a, b) => {
    if (s === "rmse") return (b.marker_rmse_inlier_mm ?? -1) - (a.marker_rmse_inlier_mm ?? -1);
    if (s === "limb") return (b.limb_dir_err_deg ?? -1) - (a.limb_dir_err_deg ?? -1);
    if (s === "jerk") return (b.max_ee_pos_jerk_m_s3 ?? -1) - (a.max_ee_pos_jerk_m_s3 ?? -1);
    if (s === "av") return (b.max_ee_ang_vel_deg_s ?? -1) - (a.max_ee_ang_vel_deg_s ?? -1);
    if (s === "len") return (b.n_frames_60fps ?? 0) - (a.n_frames_60fps ?? 0);
    return (parseInt(a.subject,10)-parseInt(b.subject,10)) || a.clip_id.localeCompare(b.clip_id);
  });
  state.filtered = arr;
  state.listLimit = 300;
  document.getElementById("countLbl").textContent = `${arr.length}`;
  renderList();
}

function renderList() {
  const list = document.getElementById("clipList");
  const frag = document.createDocumentFragment();
  const activeId = state.clip ? state.clip.clip_id : null;
  const maxShow = Math.min(state.filtered.length, state.listLimit);
  for (let i = 0; i < maxShow; i++) {
    const c = state.filtered[i];
    const el = document.createElement("div");
    el.className = "citem" + (c.clip_id === activeId ? " active" : "");
    const tb = c.quality_tier === "gold" ? "b-gold" : (c.quality_tier === "silver" ? "b-silver" : "b-bronze");
    const metric = c.marker_rmse_inlier_mm != null ? `m=${c.marker_rmse_inlier_mm.toFixed(1)}mm` : `l=${(c.limb_dir_err_deg ?? 0).toFixed(2)}°`;
    el.innerHTML = `
      <div class="c-top">
        <span class="c-id">${c.clip_id}</span>
        <span class="badges">
          ${c.head_inverted_raw ? '<span class="b b-hd">HD</span>' : ''}
          ${c.is_duplicate ? '<span class="b b-dup">DUP</span>' : ''}
          <span class="b ${tb}">${c.quality_tier}</span>
        </span>
      </div>
      <div class="c-desc">${c.activity_description || c.solver_mode}</div>
      <div class="c-met">${c.duration_sec.toFixed(1)}s · ${metric} · j=${Math.round(c.max_ee_pos_jerk_m_s3 ?? 0)}</div>
    `;
    el.onclick = () => selectClipById(c.clip_id);
    frag.appendChild(el);
  }
  if (state.filtered.length > maxShow) {
    const more = document.createElement("div");
    more.style.cssText = "padding:8px;display:flex;gap:6px;justify-content:center;align-items:center;color:#8ea0bb;font-size:11px;";
    const b1 = document.createElement("button");
    b1.className = "btn";
    b1.textContent = `Load more (${maxShow}/${state.filtered.length})`;
    b1.onclick = () => { state.listLimit += 300; renderList(); };
    const b2 = document.createElement("button");
    b2.className = "btn";
    b2.textContent = `Show all ${state.filtered.length}`;
    b2.onclick = () => { state.listLimit = state.filtered.length; renderList(); };
    more.appendChild(b1);
    more.appendChild(b2);
    frag.appendChild(more);
  }
  list.innerHTML = "";
  list.appendChild(frag);
}
document.getElementById("clipList").addEventListener("scroll", e => {
  const el = e.target;
  if (state.listLimit < state.filtered.length && el.scrollTop + el.clientHeight >= el.scrollHeight - 120) {
    state.listLimit += 300;
    renderList();
  }
});

async function selectClipById(cid) {
  document.getElementById("loading").style.display = "flex";
  try {
    const res = await fetch(`/api/clip/${encodeURIComponent(cid)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const d = await res.json();
    const bonesRaw = b64ToFloat32(d.soma_bones);
    const jpRaw = b64ToFloat32(d.soma_jp);
    const clip = {
      clip_id: d.clip_id, meta: d.meta, nFrames: d.n_frames,
      bones: bonesRaw, somaJP: jpRaw, cmu: null, c3d: null,
    };
    if (d.cmu) {
      clip.cmu = {
        nFrames: d.cmu.n_frames, nJoints: d.cmu.n_joints,
        names: d.cmu.names, parents: d.cmu.parents,
        jp: b64ToFloat32(d.cmu.jp), headUp: b64ToFloat32(d.cmu.head_up), headFwd: b64ToFloat32(d.cmu.head_fwd),
      };
    }
    if (d.c3d) {
      clip.c3d = {
        nFrames: d.c3d.n_frames, nMarkers: d.c3d.n_markers,
        pts: b64ToFloat32(d.c3d.pts), mask: b64ToUint8(d.c3d.mask),
      };
    }
    state.clip = clip;
    state.frame = 0;
    const sc = document.getElementById("scrubber");
    sc.max = Math.max(1, clip.nFrames - 1);
    sc.value = 0;
    state.camTgt = [jpRaw[0], 0.90, jpRaw[2]];
    updateHUD(clip.meta);
    renderList();
  } catch (e) {
    alert("Failed to load clip " + cid + ": " + e.message);
  } finally {
    document.getElementById("loading").style.display = "none";
  }
}

function updateHUD(m) {
  const hd = m.head_dot_up_raw != null ? `${m.head_dot_up_raw.toFixed(2)} → ${m.head_dot_up?.toFixed(2)}` : `${m.head_dot_up?.toFixed(2) ?? "N/A"}`;
  const av = m.raw_max_ee_ang_vel_deg_s != null ? `${Math.round(m.raw_max_ee_ang_vel_deg_s)} → ${Math.round(m.max_ee_ang_vel_deg_s)} °/s` : `${Math.round(m.max_ee_ang_vel_deg_s ?? 0)} °/s`;
  const jk = m.raw_max_ee_pos_jerk_m_s3 != null ? `${Math.round(m.raw_max_ee_pos_jerk_m_s3)} → ${Math.round(m.max_ee_pos_jerk_m_s3)} m/s³` : `${Math.round(m.max_ee_pos_jerk_m_s3 ?? 0)} m/s³`;
  const rep = `ft=${m.n_foot_flips_repaired} wr=${m.n_wrist_flips_repaired} spk=${m.n_spikes_repaired} hd=${m.n_head_flipped_frames}`;
  document.getElementById("hud").innerHTML = `
    <h2>${m.clip_id} <span style="font-size:11px;color:#38bdf8">${m.solver_mode}</span> <span style="font-size:11px;color:#f59e0b">${m.quality_tier.toUpperCase()}</span>${m.is_duplicate ? ' <span style="font-size:11px;color:#d8b4fe">DUP('+m.canonical_clip_id+')</span>' : ''}</h2>
    <div class="hdesc">${m.activity_description || "No activity description"}</div>
    <table>
      <tr><td>Frames (60fps)</td><td class="v">${m.n_frames_60fps} (${m.duration_sec.toFixed(2)}s, src ${m.source_fps}Hz)</td></tr>
      <tr><td>Marker RMSE</td><td class="v">${m.marker_rmse_inlier_mm != null ? m.marker_rmse_inlier_mm.toFixed(2) + " mm" : "N/A"} &nbsp;|&nbsp; Limb: ${m.limb_dir_err_deg != null ? m.limb_dir_err_deg.toFixed(2) + "°" : "N/A"}</td></tr>
      <tr><td>Head dot Up</td><td class="v">${hd}</td></tr>
      <tr><td>Max EE AngVel</td><td class="v">${av}</td></tr>
      <tr><td>Max EE Jerk</td><td class="v">${jk}</td></tr>
      <tr><td>Stage-1 Fixes</td><td class="v">${rep}</td></tr>
    </table>`;
}

// --- Bone/Sphere Instance Batcher ---
function drawInstances(mesh, mats, cols, vp, eye) {
  if (!mats.length) return;
  const mb = new Float32Array(mats.length * 16);
  const cb = new Float32Array(cols.length * 3);
  for (let i = 0; i < mats.length; i++) mb.set(mats[i], i * 16);
  for (let i = 0; i < cols.length; i++) cb.set(cols[i], i * 3);
  gl.useProgram(instProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(instProg, "u_vp"), false, vp);
  gl.uniform3fv(gl.getUniformLocation(instProg, "u_eye"), eye);
  gl.bindVertexArray(mesh.vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, mesh.instMatBuf); gl.bufferData(gl.ARRAY_BUFFER, mb, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, mesh.instColBuf); gl.bufferData(gl.ARRAY_BUFFER, cb, gl.DYNAMIC_DRAW);
  gl.drawElementsInstanced(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0, mats.length);
  gl.bindVertexArray(null);
}

const uBonesTmp = new Float32Array(55 * 16);

function renderFrame() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
    canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr);
  }
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(0.055, 0.075, 0.115, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  const clip = state.clip;
  const f = clip ? Math.min(clip.nFrames - 1, Math.max(0, Math.floor(state.frame))) : 0;
  if (clip && state.followRoot) {
    const off = f * 23 * 3;
    const rx = clip.somaJP[off], rz = clip.somaJP[off+2];
    state.camTgt[0] += (rx - state.camTgt[0]) * 0.18;
    state.camTgt[2] += (rz - state.camTgt[2]) * 0.18;
  }
  const cp = Math.cos(state.camPitch), sp = Math.sin(state.camPitch);
  const eye = [
    state.camTgt[0] + state.camDist * cp * Math.sin(state.camYaw),
    state.camTgt[1] + state.camDist * sp,
    state.camTgt[2] + state.camDist * cp * Math.cos(state.camYaw),
  ];
  const vp = m4Mul(m4Persp(42, canvas.width / Math.max(1, canvas.height), 0.1, 60), m4LookAt(eye, state.camTgt));

  if (state.showGrid) {
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "u_vp"), false, vp);
    gl.bindVertexArray(gridMesh.vao);
    gl.drawArrays(gl.LINES, 0, gridMesh.count);
  }

  if (!clip || !state.rig) return;

  // Determine panel offsets cleanly
  const hasCmu = state.showCmu && clip.cmu != null;
  const hasC3d = state.showC3d && clip.c3d != null;
  const hasSoma = state.showMesh || state.showSomaSkel;
  let offCmu = [0,0,0], offC3d = [0,0,0], offSoma = [0,0,0];
  if (!state.overlay) {
    const active = [];
    if (hasCmu) active.push("cmu");
    if (hasC3d) active.push("c3d");
    if (hasSoma) active.push("soma");
    const spacing = active.length >= 3 ? 1.35 : 1.05;
    active.forEach((k, i) => {
      const x = (i - (active.length - 1) * 0.5) * spacing;
      if (k === "cmu") offCmu = [x,0,0];
      if (k === "c3d") offC3d = [x,0,0];
      if (k === "soma") offSoma = [x,0,0];
    });
  }

  // Trajectory ribbon (SOMA Hips XZ)
  if (state.showTraj && clip.nFrames > 2) {
    const tp = new Float32Array(clip.nFrames * 3), tc = new Float32Array(clip.nFrames * 3);
    for (let i = 0; i < clip.nFrames; i++) {
      tp[i*3] = clip.somaJP[i*69] + offSoma[0]; tp[i*3+1] = 0.015; tp[i*3+2] = clip.somaJP[i*69+2] + offSoma[2];
      const u = i / Math.max(1, clip.nFrames-1);
      tc[i*3] = 0.15 + 0.2*u; tc[i*3+1] = 0.55 + 0.35*u; tc[i*3+2] = 0.95;
    }
    gl.useProgram(lineProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, "u_vp"), false, vp);
    gl.bindVertexArray(trajVAO);
    gl.bindBuffer(gl.ARRAY_BUFFER, trajPosBuf); gl.bufferData(gl.ARRAY_BUFFER, tp, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, trajColBuf); gl.bufferData(gl.ARRAY_BUFFER, tc, gl.DYNAMIC_DRAW);
    gl.drawArrays(gl.LINE_STRIP, 0, clip.nFrames);
  }

  // Collect opaque bones & spheres (CMU + SOMA skeleton + C3D markers)
  const bMats = [], bCols = [], sMats = [], sCols = [];
  if (hasCmu) {
    const cf = Math.min(f, clip.cmu.nFrames - 1);
    const J = clip.cmu.nJoints, base = cf * J * 3;
    for (let j = 0; j < J; j++) {
      const x = clip.cmu.jp[base+j*3]+offCmu[0], y = clip.cmu.jp[base+j*3+1], z = clip.cmu.jp[base+j*3+2]+offCmu[2];
      const p = clip.cmu.parents[j];
      const nm = clip.cmu.names[j];
      const col = CMU_LEFT.has(nm) ? [0.27,0.86,1.0] : (CMU_RIGHT.has(nm) ? [1.0,0.51,0.29] : [0.86,0.94,0.91]);
      if (p >= 0) {
        const p0 = [clip.cmu.jp[base+p*3]+offCmu[0], clip.cmu.jp[base+p*3+1], clip.cmu.jp[base+p*3+2]+offCmu[2]];
        const bm = buildSegmentMat(p0, [x,y,z], 0.017);
        if (bm) { bMats.push(bm); bCols.push(col); }
      }
      sMats.push(buildSphereMat([x,y,z], 0.022)); sCols.push([0.92,0.96,1.0]);
    }
    // Head up (+Y green) & forward (+Z yellow) arrows
    const hi = clip.cmu.names.indexOf("head");
    if (hi >= 0) {
      const hp = [clip.cmu.jp[base+hi*3]+offCmu[0], clip.cmu.jp[base+hi*3+1], clip.cmu.jp[base+hi*3+2]+offCmu[2]];
      const up = [hp[0]+clip.cmu.headUp[cf*3]*0.18, hp[1]+clip.cmu.headUp[cf*3+1]*0.18, hp[2]+clip.cmu.headUp[cf*3+2]*0.18];
      const fw = [hp[0]+clip.cmu.headFwd[cf*3]*0.18, hp[1]+clip.cmu.headFwd[cf*3+1]*0.18, hp[2]+clip.cmu.headFwd[cf*3+2]*0.18];
      const mu = buildSegmentMat(hp, up, 0.012); if (mu) { bMats.push(mu); bCols.push([0.37,1.0,0.51]); }
      const mf = buildSegmentMat(hp, fw, 0.012); if (mf) { bMats.push(mf); bCols.push([1.0,0.92,0.35]); }
    }
  }
  if (state.showSomaSkel) {
    const base = f * 23 * 3, par = state.rig.body23_parents;
    for (let j = 0; j < 23; j++) {
      const p1 = [clip.somaJP[base+j*3]+offSoma[0], clip.somaJP[base+j*3+1], clip.somaJP[base+j*3+2]+offSoma[2]];
      if (par[j] >= 0) {
        const pi = par[j];
        const p0 = [clip.somaJP[base+pi*3]+offSoma[0], clip.somaJP[base+pi*3+1], clip.somaJP[base+pi*3+2]+offSoma[2]];
        const bm = buildSegmentMat(p0, p1, 0.013);
        if (bm) { bMats.push(bm); bCols.push([0.22,0.88,0.60]); }
      }
      sMats.push(buildSphereMat(p1, 0.018)); sCols.push([0.22,0.95,0.65]);
    }
  }
  if (hasC3d) {
    const cf = Math.min(f, clip.c3d.nFrames - 1), M = clip.c3d.nMarkers;
    const base = cf * M;
    for (let m = 0; m < M; m++) {
      if (!clip.c3d.mask[base + m]) continue;
      const p = [clip.c3d.pts[(base+m)*3]+offC3d[0], clip.c3d.pts[(base+m)*3+1], clip.c3d.pts[(base+m)*3+2]+offC3d[2]];
      sMats.push(buildSphereMat(p, 0.018)); sCols.push([0.22,0.95,0.68]);
    }
  }
  drawInstances(cylMesh, bMats, bCols, vp, eye);
  drawInstances(sphMesh, sMats, sCols, vp, eye);

  // Skinned SOMA-X mesh (opaque in Side-by-Side, translucent in Overlay!)
  if (state.showMesh) {
    const nBones = (state.rig && state.rig.n_bones) ? state.rig.n_bones : 23;
    const srcOff = f * nBones * 12;
    for (let j = 0; j < nBones; j++) {
      const s = srcOff + j * 12, d = j * 16;
      // Convert row-major 3x4 affine to column-major mat4
      uBonesTmp[d+0]=clip.bones[s+0]; uBonesTmp[d+4]=clip.bones[s+1]; uBonesTmp[d+8]=clip.bones[s+2];  uBonesTmp[d+12]=clip.bones[s+3];
      uBonesTmp[d+1]=clip.bones[s+4]; uBonesTmp[d+5]=clip.bones[s+5]; uBonesTmp[d+9]=clip.bones[s+6];  uBonesTmp[d+13]=clip.bones[s+7];
      uBonesTmp[d+2]=clip.bones[s+8]; uBonesTmp[d+6]=clip.bones[s+9]; uBonesTmp[d+10]=clip.bones[s+10]; uBonesTmp[d+14]=clip.bones[s+11];
      uBonesTmp[d+3]=0; uBonesTmp[d+7]=0; uBonesTmp[d+11]=0; uBonesTmp[d+15]=1;
    }
    gl.useProgram(skinProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(skinProg, "u_vp"), false, vp);
    gl.uniformMatrix4fv(gl.getUniformLocation(skinProg, "u_bones"), false, uBonesTmp);
    gl.uniform3fv(gl.getUniformLocation(skinProg, "u_offset"), offSoma);
    gl.uniform3fv(gl.getUniformLocation(skinProg, "u_eye"), eye);
    gl.uniform3fv(gl.getUniformLocation(skinProg, "u_base"), [0.76, 0.82, 0.89]);
    const alpha = state.overlay ? 0.50 : 1.0;
    gl.uniform1f(gl.getUniformLocation(skinProg, "u_alpha"), alpha);
    if (state.overlay) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); }
    gl.bindVertexArray(state.somaVAO);
    gl.drawElements(gl.TRIANGLES, state.somaIdxCount, gl.UNSIGNED_SHORT, 0);
    gl.bindVertexArray(null);
    if (state.overlay) gl.disable(gl.BLEND);
  }

  document.getElementById("frameLbl").textContent = `${f} / ${clip.nFrames - 1} (${(f / 60).toFixed(2)}s)`;
  document.getElementById("scrubber").value = f;
}

// --- Animation Loop & Controls ---
let lastT = performance.now();
function tick(now) {
  const dt = Math.min((now - lastT) / 1000, 0.1);
  lastT = now;
  if (state.playing && state.clip && state.clip.nFrames > 1) {
    state.frame = (state.frame + dt * 60.0 * state.speed) % state.clip.nFrames;
  }
  renderFrame();
  requestAnimationFrame(tick);
}

// Mouse orbit/pan/zoom
let dragMode = null, lx = 0, ly = 0;
canvas.oncontextmenu = e => e.preventDefault();
canvas.onmousedown = e => { dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit"; lx = e.clientX; ly = e.clientY; };
window.onmouseup = () => { dragMode = null; };
window.onmousemove = e => {
  if (!dragMode) return;
  const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
  if (dragMode === "orbit") {
    state.camYaw -= dx * 0.008;
    state.camPitch = Math.max(-0.35, Math.min(1.45, state.camPitch + dy * 0.008));
  } else {
    const s = state.camDist * 0.0016;
    state.camTgt[0] -= Math.cos(state.camYaw) * dx * s;
    state.camTgt[2] += Math.sin(state.camYaw) * dx * s;
    state.camTgt[1] += dy * s;
  }
};
canvas.onwheel = e => { e.preventDefault(); state.camDist = Math.max(1.2, Math.min(18.0, state.camDist * Math.exp(e.deltaY * 0.0012))); };

function setCamPreset(p) {
  if (p === "34") { state.camYaw = 0.65; state.camPitch = 0.24; state.camDist = 4.3; }
  if (p === "front") { state.camYaw = 0.0; state.camPitch = 0.14; state.camDist = 4.1; }
  if (p === "side") { state.camYaw = Math.PI/2; state.camPitch = 0.14; state.camDist = 4.1; }
  if (p === "back") { state.camYaw = Math.PI; state.camPitch = 0.14; state.camDist = 4.1; }
  if (p === "top") { state.camYaw = 0.0; state.camPitch = 1.42; state.camDist = 5.8; }
}
document.querySelectorAll("[data-cam]").forEach(b => b.onclick = () => setCamPreset(b.dataset.cam));

function bindToggle(id, prop) {
  const el = document.getElementById(id);
  el.onclick = () => { state[prop] = !state[prop]; el.classList.toggle("active", state[prop]); };
}
bindToggle("togCmu", "showCmu"); bindToggle("togMesh", "showMesh"); bindToggle("togSomaSkel", "showSomaSkel");
bindToggle("togC3d", "showC3d"); bindToggle("togTraj", "showTraj"); bindToggle("togFollow", "followRoot"); bindToggle("togGrid", "showGrid");
document.getElementById("modeSbs").onclick = () => { state.overlay = false; modeSbs.classList.add("active"); modeOvl.classList.remove("active"); };
document.getElementById("modeOvl").onclick = () => { state.overlay = true; modeOvl.classList.add("active"); modeSbs.classList.remove("active"); };

document.getElementById("playBtn").onclick = () => { state.playing = !state.playing; playBtn.textContent = state.playing ? "Pause" : "Play"; playBtn.classList.toggle("active", state.playing); };
document.getElementById("stepBack").onclick = () => { state.playing = false; playBtn.textContent = "Play"; playBtn.classList.remove("active"); state.frame = Math.max(0, Math.floor(state.frame) - 1); };
document.getElementById("stepFwd").onclick = () => { state.playing = false; playBtn.textContent = "Play"; playBtn.classList.remove("active"); if (state.clip) state.frame = Math.min(state.clip.nFrames - 1, Math.floor(state.frame) + 1); };
document.getElementById("speedSel").onchange = e => state.speed = parseFloat(e.target.value);
document.getElementById("scrubber").oninput = e => { state.frame = parseFloat(e.target.value); };
document.getElementById("search").oninput = e => { state.search = e.target.value; applyFilter(); };
document.getElementById("sortSel").onchange = e => { state.sort = e.target.value; applyFilter(); };

function jumpClip(delta) {
  if (!state.filtered.length) return;
  const idx = state.clip ? state.filtered.findIndex(c => c.clip_id === state.clip.clip_id) : -1;
  const ni = (idx + delta + state.filtered.length) % state.filtered.length;
  selectClipById(state.filtered[ni].clip_id);
}
document.getElementById("prevClip").onclick = () => jumpClip(-1);
document.getElementById("nextClip").onclick = () => jumpClip(1);
window.onkeydown = e => {
  if (document.activeElement.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); playBtn.click(); }
  if (e.code === "ArrowLeft") stepBack.click();
  if (e.code === "ArrowRight") stepFwd.click();
  if (e.key === "[") jumpClip(-1);
  if (e.key === "]") jumpClip(1);
  if (e.key === "o" || e.key === "O") (state.overlay ? modeSbs : modeOvl).click();
  if (e.key === "1") setCamPreset("34");
  if (e.key === "2") setCamPreset("front");
  if (e.key === "3") setCamPreset("side");
  if (e.key === "4") setCamPreset("back");
  if (e.key === "5") setCamPreset("top");
};

// --- Bootstrap ---
(async () => {
  const [mRes, rRes] = await Promise.all([fetch("/api/manifest"), fetch("/api/rig")]);
  const m = await mRes.json();
  const r = await rRes.json();
  state.rig = r;
  // Build SOMA skinned mesh VAO
  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, b64ToFloat32(r.rest_vertices), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, b64ToFloat32(r.rest_normals), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  const jb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, jb); gl.bufferData(gl.ARRAY_BUFFER, b64ToFloat32(r.skin_joints), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
  const wb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, wb); gl.bufferData(gl.ARRAY_BUFFER, b64ToFloat32(r.skin_weights), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 0, 0);
  const faces = b64ToUint16(r.faces);
  const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  state.somaVAO = vao; state.somaIdxCount = faces.length;

  state.allClips = m.clips;
  document.getElementById("sbSub").textContent = `${m.summary.total_converted} clips · ${m.summary.total_hours ?? "?"}h @ 60 fps`;
  const srcs = [];
  if (m.has_raw_asf) srcs.push(`ASF:${m.raw_asf_count}`);
  if (m.has_raw_c3d) srcs.push(`C3D:${m.raw_c3d_count}`);
  document.getElementById("srcInfo").textContent = srcs.join(" ");
  applyFilter();
  if (state.filtered.length) {
    const first = state.filtered.find(c => c.clip_id === "02_01") || state.filtered[0];
    selectClipById(first.clip_id);
  }
  requestAnimationFrame(tick);
})().catch(e => { document.getElementById("sbSub").textContent = "Error: " + e.message; });
</script>
</body>
</html>
"""


def make_handler(backend: ViewerBackend):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if content_type.startswith("application/json") else "public, max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/" or path == "/index.html":
                self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/manifest":
                self._send_bytes(backend.get_manifest_bytes(), "application/json")
                return
            if path == "/api/rig":
                self._send_bytes(backend.rig_json_bytes, "application/json")
                return
            if path.startswith("/api/clip/"):
                cid = unquote(path[len("/api/clip/") :]).strip()
                raw = backend.get_clip_payload(cid)
                if raw is None:
                    self._send_bytes(b'{"error":"clip not found"}', "application/json", status=HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(raw, "application/json")
                return
            self._send_bytes(b'{"error":"not found"}', "application/json", status=HTTPStatus.NOT_FOUND)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive WebGL 2 3D Comparison Viewer for CMU-Mocap-SOMA")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--cmu-asf-dir", default="")
    ap.add_argument("--cmu-c3d-dir", default="")
    ap.add_argument("--rig", default="", help="Path to viewer rig .npz (default: soma_mid_rig.npz, fallback soma_low_rig.npz)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="Open browser automatically")
    args = ap.parse_args()

    backend = ViewerBackend(Path(args.root), cmu_asf_dir=args.cmu_asf_dir, cmu_c3d_dir=args.cmu_c3d_dir, rig_path=args.rig)
    print(
        f"CMU-Mocap-SOMA Viewer ready: {len(backend.clip_map)} clips | "
        f"rig={backend.rig_path.name} ({backend.rest_verts.shape[0]}v/{backend.faces.shape[0]}f) | "
        f"raw ASF/AMC={len(backend.amc_map)} | raw C3D={len(backend.c3d_map)}"
    )
    url = f"http://{args.host}:{args.port}/"
    print(f"Open in browser: {url}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    if args.open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down viewer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
