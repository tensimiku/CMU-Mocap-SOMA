#!/usr/bin/env python3
"""GPU health probing and PCIe bus-drop fallback utilities.

Handles both Linux GPU-0 bus-drop failure modes:
  A) `nvidia-smi` lists multiple GPUs, but GPU 0 fails or hangs on CUDA calls while GPU 1 works.
  B) GPU 0 disappears from PCIe entirely, so physical GPU 1 becomes logical index 0.

Every candidate index is tested inside an isolated subprocess with `CUDA_VISIBLE_DEVICES=<idx>`
so a faulted GPU can never poison the parent process's CUDA context.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any


_PROBE_CODE = (
    "import sys, torch\n"
    "if not torch.cuda.is_available():\n"
    "    sys.exit('cuda_unavailable')\n"
    "x = torch.ones((256, 256), device='cuda:0', dtype=torch.float32)\n"
    "y = x @ x\n"
    "torch.cuda.synchronize()\n"
    "if not torch.isfinite(y).all():\n"
    "    sys.exit('non_finite_result')\n"
    "print('OK')\n"
)


def query_nvidia_smi(timeout_sec: float = 8.0) -> list[dict[str, Any]]:
    """Query `nvidia-smi` and return per-GPU info rows with `smi_ok` flag."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,pci.bus_id,name,memory.total,memory.free,temperature.gpu",
        "--format=csv,noheader",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []

    rows: list[dict[str, Any]] = []
    bad_tokens = (
        "err",
        "unknown",
        "n/a",
        "unable",
        "requires reset",
        "gpu is lost",
        "fallen off",
    )
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        low = line.lower()
        is_bad = any(tok in low for tok in bad_tokens)
        rows.append({
            "index": idx,
            "pci_bus_id": parts[1],
            "name": parts[2],
            "memory_total": parts[3],
            "memory_free": parts[4],
            "temperature_gpu": parts[5],
            "smi_ok": not is_bad,
        })
    return rows


def is_gpu_smi_healthy(gpu_id: int, timeout_sec: float = 8.0) -> tuple[bool, str]:
    """Quick live `nvidia-smi` health check (catches `[GPU requires reset]`, lost GPUs, etc.)."""
    rows = query_nvidia_smi(timeout_sec=timeout_sec)
    if not rows:
        return True, "smi_unavailable"
    for r in rows:
        if int(r["index"]) == int(gpu_id):
            if not r["smi_ok"]:
                return False, f"smi_fault:{r.get('temperature_gpu', '')}"
            return True, "OK"
    return False, "gpu_missing_from_smi"


def probe_gpu_subprocess(gpu_id: int, timeout_sec: float = 12.0) -> tuple[bool, str]:
    """Run an isolated CUDA matmul smoke test against logical index `gpu_id`."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_CODE],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout_{timeout_sec}s"
    except OSError as exc:
        return False, f"os_error:{exc}"

    out = (proc.stdout or "").strip()
    if proc.returncode == 0 and out.endswith("OK"):
        return True, "OK"
    err = (proc.stderr or out or f"rc_{proc.returncode}").strip()
    return False, err.splitlines()[-1][:200] if err else f"rc_{proc.returncode}"


def probe_healthy_gpus(
    requested: list[int] | None = None,
    exclude: set[int] | None = None,
    timeout_sec: float = 12.0,
) -> list[int]:
    """Return sorted list of healthy logical GPU indices."""
    excl = set(exclude) if exclude else set()
    if requested is not None:
        candidates = sorted(set(int(g) for g in requested) - excl)
    else:
        smi_rows = query_nvidia_smi()
        smi_indices = [r["index"] for r in smi_rows]
        if not smi_indices:
            cand_set = {0, 1}
        else:
            max_idx = max(smi_indices)
            cand_set = set(smi_indices) | {0, 1} if max_idx <= 1 else set(range(max_idx + 1))
        # Skip indices that nvidia-smi explicitly reported as faulted only after checking
        # Wait: still probe smi_ok indices and let subprocess verify any ambiguous ones.
        smi_bad = {r["index"] for r in smi_rows if not r["smi_ok"]}
        candidates = sorted((cand_set - excl) - smi_bad)

    healthy: list[int] = []
    for gid in candidates:
        ok, reason = probe_gpu_subprocess(gid, timeout_sec=timeout_sec)
        if ok:
            healthy.append(gid)
        else:
            print(f"[gpu_health] GPU {gid} unhealthy: {reason}", file=sys.stderr, flush=True)
    return sorted(healthy)


def pick_best_gpu(requested: str = "auto", exclude: set[int] | None = None) -> int | None:
    """Select a single healthy GPU index, preferring GPU 1 over GPU 0 when both are healthy."""
    excl = set(exclude) if exclude else set()
    req = str(requested).strip().lower()
    if req == "auto":
        healthy = probe_healthy_gpus(exclude=excl)
        return healthy[-1] if healthy else None

    if req.startswith("cuda:"):
        req_num_str = req.split(":", 1)[1]
    else:
        req_num_str = req
    try:
        req_idx = int(req_num_str)
    except ValueError:
        healthy = probe_healthy_gpus(exclude=excl)
        return healthy[-1] if healthy else None

    if req_idx not in excl:
        ok, reason = probe_gpu_subprocess(req_idx)
        if ok:
            return req_idx
        print(
            f"[gpu_health] Requested GPU {req_idx} unhealthy ({reason}); probing fallback GPUs...",
            file=sys.stderr,
            flush=True,
        )
    fallback = probe_healthy_gpus(exclude=excl | {req_idx})
    if fallback:
        chosen = fallback[-1]
        print(f"[gpu_health] Falling back to healthy GPU {chosen}", file=sys.stderr, flush=True)
        return chosen
    return None


def pick_best_device(requested: str = "auto") -> str:
    """Return `'cpu'` or `'cuda:<idx>'` based on isolated GPU health probes."""
    if str(requested).strip().lower() == "cpu":
        return "cpu"
    idx = pick_best_gpu(requested)
    return f"cuda:{idx}" if idx is not None else "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe healthy CUDA GPUs safely via subprocess isolation")
    ap.add_argument("--probe-json", action="store_true", help="Print JSON summary of GPU health")
    ap.add_argument("--pick-single", action="store_true", help="Print preferred single GPU index (or empty)")
    ap.add_argument("--requested", default="auto", help="Comma-separated indices or 'auto'")
    ap.add_argument("--exclude", default="", help="Comma-separated GPU indices to exclude")
    ap.add_argument("--timeout-sec", type=float, default=12.0)
    args = ap.parse_args()

    excl = {int(x.strip()) for x in args.exclude.split(",") if x.strip()}
    req_list: list[int] | None = None
    if args.requested.strip().lower() != "auto":
        req_list = [int(x.strip().replace("cuda:", "")) for x in args.requested.split(",") if x.strip()]

    smi_rows = query_nvidia_smi()
    healthy = probe_healthy_gpus(requested=req_list, exclude=excl, timeout_sec=args.timeout_sec)
    preferred = healthy[-1] if healthy else None

    if args.pick_single:
        print("" if preferred is None else str(preferred))
        return 0 if preferred is not None else 1

    payload = {
        "healthy_gpus": healthy,
        "preferred_single_gpu": preferred,
        "nvidia_smi": smi_rows,
    }
    print(json.dumps(payload, indent=2))
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
