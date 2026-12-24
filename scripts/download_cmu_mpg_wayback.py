#!/usr/bin/env python3
"""Polite, resumable Wayback Machine downloader for CMU MoCap `allmpg/*.zip` archives.

Intended for downloading archived CMU reference videos sequentially (one file at a time,
rate-limited, with exponential backoff and ZIP integrity validation) for optional secondary
verification against NVlabs/GEM-X.

Source snapshot:
  https://web.archive.org/web/20261024162415/http://mocap.cs.cmu.edu/allmpg/
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

WAYBACK_BASE = "https://web.archive.org/web/20261024162415id_/http://mocap.cs.cmu.edu/allmpg"
USER_AGENT = "CMU-Mocap-SOMA-Research-Archiver/1.0"

ALLMPG_ARCHIVES: list[str] = [
    "allmpg_0.zip",
    "allmpg_13.zip",
    "allmpg_14.zip",
    "allmpg_15to19.zip",
    "allmpg_20.zip",
    "allmpg_30-1.zip",
    "allmpg_30-2.zip",
    "allmpg_30-3.zip",
    "allmpg_40to50-1.zip",
    "allmpg_40to50-2.zip",
    "allmpg_40to50-3.zip",
    "allmpg_60to90.zip",
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def check_zip_valid(path: Path) -> tuple[bool, int]:
    """Fast ZIP central-directory check; returns `(is_valid, entry_count)`."""
    if not path.is_file() or path.stat().st_size < 1024:
        return False, 0
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if not infos:
                return False, 0
            return True, len(infos)
    except (zipfile.BadZipFile, OSError, ValueError):
        return False, 0


def save_status(status_path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = status_path.with_name(status_path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, status_path)


def parse_remote(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"--sync-remote must be host:path, got: {spec!r}")
    host, rdir = spec.split(":", 1)
    if not host or not rdir:
        raise ValueError(f"--sync-remote must be host:path, got: {spec!r}")
    return host, rdir.rstrip("/")


def remote_ensure_dir(host: str, rdir: str) -> bool:
    cmd = ["ssh", host, f"mkdir -p {rdir}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log(f"  [sync] WARN mkdir failed on {host}:{rdir}: {r.stderr.strip()}")
        return False
    return True


def remote_file_size(host: str, rpath: str) -> int | None:
    cmd = ["ssh", host, f"if [ -f {rpath} ]; then stat -c%s {rpath}; else echo -1; fi"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        sz = int(r.stdout.strip().splitlines()[-1])
        return sz if sz >= 0 else None
    except ValueError:
        return None


def sync_file_to_remote(local_path: Path, host: str, rdir: str) -> bool:
    if not remote_ensure_dir(host, rdir):
        return False
    rpath = f"{rdir}/{local_path.name}"
    local_sz = local_path.stat().st_size
    rem_sz = remote_file_size(host, rpath)
    if rem_sz == local_sz:
        log(f"  [sync] Already on {host}:{rpath} ({local_sz / 1e6:.1f} MB) — skip")
        return True
    log(f"  [sync] Uploading {local_path.name} ({local_sz / 1e6:.1f} MB) -> {host}:{rpath} ...")
    t0 = time.time()
    r = subprocess.run(["scp", "-q", str(local_path), f"{host}:{rpath}"], capture_output=True, text=True)
    if r.returncode != 0:
        log(f"  [sync] WARN scp failed for {local_path.name}: {r.stderr.strip()}")
        return False
    rem_sz_after = remote_file_size(host, rpath)
    if rem_sz_after != local_sz:
        log(f"  [sync] WARN size mismatch after scp: local={local_sz}, remote={rem_sz_after}")
        return False
    log(f"  [sync] Verified on remote in {time.time() - t0:.1f}s")
    return True


def download_one(
    filename: str,
    out_dir: Path,
    *,
    limit_rate: str,
    max_retries: int,
    status_path: Path,
    state: dict[str, Any],
) -> tuple[str, Path | None]:
    final_path = out_dir / filename
    part_path = out_dir / (filename + ".part")
    url = f"{WAYBACK_BASE}/{filename}"
    entry = state["files"][filename]

    ok, n_files = check_zip_valid(final_path)
    if ok:
        sz = final_path.stat().st_size
        log(f"[skip] {filename} already valid ({sz / 1e6:.1f} MB, {n_files} entries)")
        entry.update({"status": "skipped_existing", "bytes": sz, "zip_entries": n_files})
        save_status(status_path, state)
        return "skipped_existing", final_path

    # If final_path exists but is corrupt, move aside so we re-download cleanly
    if final_path.exists():
        log(f"[warn] Existing {filename} failed ZIP check; removing corrupt file")
        final_path.unlink(missing_ok=True)

    # Backoff schedule capped at 300 s
    for attempt in range(1, max_retries + 1):
        entry.update({"status": "downloading", "attempt": attempt, "url": url})
        save_status(status_path, state)
        resumed = part_path.stat().st_size if part_path.exists() else 0
        log(f"[download] {filename} (attempt {attempt}/{max_retries}, resumed={resumed / 1e6:.1f} MB, limit={limit_rate})")

        # If a full .part file is already present and valid, finalize immediately
        if part_path.exists():
            ok_p, n_p = check_zip_valid(part_path)
            if ok_p:
                os.replace(part_path, final_path)
                sz = final_path.stat().st_size
                log(f"[done] {filename} validated from existing .part ({sz / 1e6:.1f} MB, {n_p} entries)")
                entry.update({"status": "done", "bytes": sz, "zip_entries": n_p})
                save_status(status_path, state)
                return "done", final_path

        cmd = [
            "curl",
            "-fSL",
            "-C", "-",
            "--limit-rate", limit_rate,
            "--connect-timeout", "30",
            "--speed-limit", "5120",
            "--speed-time", "90",
            "-A", USER_AGENT,
            "-o", str(part_path),
            url,
        ]
        t0 = time.time()
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        elapsed = time.time() - t0

        if proc.returncode == 0:
            ok_p, n_p = check_zip_valid(part_path)
            if ok_p:
                os.replace(part_path, final_path)
                sz = final_path.stat().st_size
                log(f"[done] {filename} ({sz / 1e6:.1f} MB, {n_p} entries) in {elapsed / 60.0:.2f}m")
                entry.update({"status": "done", "bytes": sz, "zip_entries": n_p, "elapsed_sec": round(elapsed, 1)})
                save_status(status_path, state)
                return "done", final_path
            # Likely received an HTML error page with HTTP 200
            head = b""
            try:
                head = part_path.read_bytes()[:200]
            except OSError:
                pass
            log(f"[warn] {filename} failed ZIP validation after HTTP 200 (head={head[:80]!r}); deleting .part")
            part_path.unlink(missing_ok=True)
            err_msg = "invalid_zip_after_http_200"
        else:
            err_msg = (proc.stderr or "").strip().splitlines()[-1] if proc.stderr else f"curl_exit_{proc.returncode}"
            # HTTP 416 may indicate the .part file already finished; otherwise check if .part is HTML
            if "416" in err_msg and part_path.exists():
                ok_p, n_p = check_zip_valid(part_path)
                if ok_p:
                    os.replace(part_path, final_path)
                    sz = final_path.stat().st_size
                    log(f"[done] {filename} recovered after HTTP 416 ({sz / 1e6:.1f} MB, {n_p} entries)")
                    entry.update({"status": "done", "bytes": sz, "zip_entries": n_p})
                    save_status(status_path, state)
                    return "done", final_path
                part_path.unlink(missing_ok=True)
            elif part_path.exists() and part_path.stat().st_size < 32768:
                try:
                    prefix = part_path.read_bytes()[:64].lstrip().lower()
                    if prefix.startswith(b"<") or prefix.startswith(b"<!doctype"):
                        part_path.unlink(missing_ok=True)
                except OSError:
                    pass
            log(f"[warn] {filename} attempt {attempt} failed ({elapsed:.1f}s): {err_msg}")

        entry["last_error"] = err_msg
        if attempt < max_retries:
            wait = min(300, 30 * (2 ** (attempt - 1)))
            log(f"  sleeping {wait}s before retry...")
            save_status(status_path, state)
            time.sleep(wait)

    entry["status"] = "failed"
    save_status(status_path, state)
    log(f"[FAILED] {filename} exhausted {max_retries} retries")
    return "failed", None


def main() -> int:
    ap = argparse.ArgumentParser(description="Polite resumable Wayback downloader for CMU allmpg/*.zip")
    ap.add_argument("--out-dir", default="data/cmu_mpg_zips")
    ap.add_argument("--delay-sec", type=int, default=15, help="Pause in seconds between archive files")
    ap.add_argument("--limit-rate", default="2M", help="curl --limit-rate cap (e.g. 1M, 2M, 4M)")
    ap.add_argument("--max-retries", type=int, default=15)
    ap.add_argument("--sync-remote", default="", help="Optional host:dir to scp each verified zip to")
    ap.add_argument("--only", nargs="*", default=[], help="Optional subset of archive filenames")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "cmu_mpg_download_status.json"

    targets = [a for a in ALLMPG_ARCHIVES if (not args.only or a in args.only)]
    remote_pair: tuple[str, str] | None = parse_remote(args.sync_remote) if args.sync_remote else None

    state: dict[str, Any] = {
        "source": WAYBACK_BASE,
        "out_dir": str(out_dir),
        "sync_remote": args.sync_remote or None,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": {name: {"status": "pending", "synced": False} for name in ALLMPG_ARCHIVES},
    }
    save_status(status_path, state)
    log(f"Starting polite Wayback download: {len(targets)} archive(s) -> {out_dir} (limit={args.limit_rate}, delay={args.delay_sec}s)")
    if remote_pair:
        log(f"Remote sync enabled -> {remote_pair[0]}:{remote_pair[1]}")

    n_ok = 0
    n_fail = 0
    for i, name in enumerate(targets):
        st, local_path = download_one(
            name,
            out_dir,
            limit_rate=args.limit_rate,
            max_retries=args.max_retries,
            status_path=status_path,
            state=state,
        )
        if st in ("done", "skipped_existing") and local_path is not None:
            n_ok += 1
            if remote_pair is not None:
                synced = sync_file_to_remote(local_path, remote_pair[0], remote_pair[1])
                state["files"][name]["synced"] = synced
                save_status(status_path, state)
        else:
            n_fail += 1

        # Polite pause between files (only after actual download attempt or before next uncached file)
        if i + 1 < len(targets) and st != "skipped_existing":
            log(f"  polite pause {args.delay_sec}s before next archive...")
            time.sleep(args.delay_sec)

    log(f"ALL DONE: ok={n_ok}/{len(targets)}, failed={n_fail}/{len(targets)} | status={status_path}")
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
