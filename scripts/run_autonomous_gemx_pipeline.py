#!/usr/bin/env python3
"""Zero-prompt autonomous GEM-X verification, calibration, guarded reconversion, and sync orchestrator.

Runs locally on the workstation and drives `arch-cglab` over SSH with:
  - Automatic waiting/retry when `arch-cglab` is temporarily offline or rebooting.
  - Automatic GPU-0 PCIe bus-drop fallback (delegated to `gpu_health.py` + `CUDA_VISIBLE_DEVICES`).
  - Phase 0: sync updated pipeline scripts & `configs/subject_hips_tilt_deg.json`.
  - Phase 1: immediate Subject `05` guarded reconversion, manifest rebuild, SHA-256 local sync,
             and `allmpg_0` Hips-tilt backfill.
  - Phase 2: streaming GEM-X audit of all 12 `allmpg_*.zip` archives as `download_cmu_mpg_wayback.py`
             finishes them (skipping `allmpg_0.zip` which already completed in `outputs/gemx_allmpg0`).
  - Phase 3: corpus-wide aggregation & statistical Hips-tilt calibration, guarded reconversion of
             newly calibrated subjects, manifest rebuild, QA sheet rendering, SHA-256 local sync,
             and final summary JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from download_cmu_mpg_wayback import ALLMPG_ARCHIVES, check_zip_valid

REPO_ROOT = SCRIPT_DIR.parent
SYNC_SCRIPTS = [
    "scripts/gpu_health.py",
    "scripts/soma_hybrid_solver.py",
    "scripts/convert_all_cmu_soma.py",
    "scripts/build_release_manifest.py",
    "scripts/gemx_cmu_prototype.py",
    "scripts/render_gemx_proto_qa.py",
    "scripts/gemx_aggregate_and_calibrate.py",
]
SSH_OPTS = [
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-o", "BatchMode=yes",
]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_local(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class Orchestrator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.host = args.remote_host
        self.remote_root = args.remote_root.rstrip("/")
        self.remote_gemx_py = args.remote_gemx_python
        self.remote_soma_py = args.remote_soma_python
        self.videos_dir = Path(args.videos_dir).expanduser()
        self.download_status = self.videos_dir / "cmu_mpg_download_status.json"
        self.out_dir = REPO_ROOT / "outputs" / "gemx_allmpg"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "autonomous_pipeline.log"
        self.status_path = self.out_dir / "autonomous_status.json"
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.status_path.exists():
            try:
                return json.loads(self.status_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "phase": "init",
            "scripts_synced": False,
            "subject05_done": False,
            "audited_archives": {"allmpg_0.zip": {"status": "preexisting", "remote_dir": "outputs/gemx_allmpg0"}},
            "archive_attempts": {},
            "phase3_done": False,
            "pending_reconvert_subjects": [],
            "last_remote_seen": None,
            "last_error": None,
        }

    def save_state(self) -> None:
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _atomic_write_json(self.status_path, self.state)

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def ssh_run(self, remote_cmd: str, *, check: bool = False, timeout: int | None = None) -> subprocess.CompletedProcess:
        cmd = ["ssh", *SSH_OPTS, self.host, remote_cmd]
        return subprocess.run(cmd, capture_output=True, text=True, check=check, timeout=timeout)

    def ssh_stream(self, remote_cmd: str) -> int:
        cmd = ["ssh", *SSH_OPTS, self.host, remote_cmd]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            s = line.rstrip("\n")
            if s:
                self.log(f"  [remote] {s}")
        return proc.wait()

    def remote_reachable(self) -> bool:
        try:
            r = self.ssh_run("echo OK", timeout=15)
            ok = r.returncode == 0 and "OK" in r.stdout
            if ok:
                self.state["last_remote_seen"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            return ok
        except subprocess.TimeoutExpired:
            return False

    def wait_for_remote(self, context: str) -> None:
        waited = 0
        while not self.remote_reachable():
            self.state["phase"] = f"waiting_remote:{context}"
            self.save_state()
            self.log(f"[wait] {self.host} unreachable during {context} (waited {waited}s); retrying in {self.args.poll_sec}s...")
            time.sleep(self.args.poll_sec)
            waited += self.args.poll_sec

    def scp_up(self, local_path: Path, remote_rel: str) -> bool:
        rpath = f"{self.remote_root}/{remote_rel}"
        rtmp = f"{rpath}.upload_tmp"
        rdir = str(Path(rpath).parent)
        mk = self.ssh_run(f"mkdir -p {shlex.quote(rdir)}", timeout=30)
        if mk.returncode != 0:
            self.log(f"[warn] remote mkdir failed for {rdir}: {mk.stderr.strip()}")
            return False
        cmd = ["scp", *SSH_OPTS, "-q", str(local_path), f"{self.host}:{rtmp}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            self.log(f"[warn] scp up failed {local_path.name} -> {rtmp}: {r.stderr.strip()}")
            return False
        mv = self.ssh_run(f"mv -f {shlex.quote(rtmp)} {shlex.quote(rpath)}", timeout=30)
        if mv.returncode != 0:
            self.log(f"[warn] remote mv failed {rtmp} -> {rpath}: {mv.stderr.strip()}")
            return False
        return True

    def scp_down(self, remote_rel: str, local_path: Path) -> bool:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(local_path.name + ".tmp")
        rpath = f"{self.remote_root}/{remote_rel}"
        cmd = ["scp", *SSH_OPTS, "-q", f"{self.host}:{rpath}", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            self.log(f"[warn] scp down failed {rpath} -> {local_path}: {r.stderr.strip()}")
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, local_path)
        return True

    def remote_file_size(self, remote_rel: str) -> int | None:
        rpath = f"{self.remote_root}/{remote_rel}"
        r = self.ssh_run(f"if [ -f {shlex.quote(rpath)} ]; then stat -c%s {shlex.quote(rpath)}; else echo -1; fi", timeout=20)
        if r.returncode != 0:
            return None
        try:
            sz = int(r.stdout.strip().splitlines()[-1])
            return sz if sz >= 0 else None
        except ValueError:
            return None

    def remote_sha256_map(self, remote_rels: list[str]) -> dict[str, str]:
        if not remote_rels:
            return {}
        quoted = " ".join(shlex.quote(f"{self.remote_root}/{rel}") for rel in remote_rels)
        r = self.ssh_run(f"sha256sum {quoted}", timeout=120)
        if r.returncode != 0:
            return {}
        out: dict[str, str] = {}
        prefix = self.remote_root + "/"
        for line in r.stdout.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                digest, fpath = parts
                rel = fpath[len(prefix):] if fpath.startswith(prefix) else fpath
                out[rel] = digest
        return out

    def sync_and_verify_release_files(self, npz_rels: list[str]) -> tuple[bool, int]:
        """Pull updated `.npz` files plus manifest/summary from remote `release/` and verify SHA-256."""
        rels = sorted(set(npz_rels))
        manifest_rels = ["manifest.json", "manifest.csv", "dataset_summary.json"]
        all_remote_rels = [f"release/{rel}" for rel in rels] + [f"release/{m}" for m in manifest_rels]
        rem_hashes = self.remote_sha256_map(all_remote_rels)
        if len(rem_hashes) != len(all_remote_rels):
            self.log(f"[warn] remote sha256 count mismatch: got {len(rem_hashes)} / {len(all_remote_rels)}")

        ok_all = True
        synced_count = 0
        for rel in rels + manifest_rels:
            rrel = f"release/{rel}"
            lpath = REPO_ROOT / rel
            if not self.scp_down(rrel, lpath):
                ok_all = False
                continue
            expected = rem_hashes.get(rrel)
            actual = _sha256_local(lpath)
            if expected and actual != expected:
                self.log(f"[ERROR] SHA-256 mismatch for {rel}: local={actual[:12]} remote={expected[:12]}")
                ok_all = False
            else:
                synced_count += 1
        self.log(f"[sync] Synced & SHA-256 verified {synced_count}/{len(rels) + len(manifest_rels)} release files (ok={ok_all})")
        return ok_all, synced_count

    def ensure_phase0_synced(self) -> None:
        self.wait_for_remote("phase0_sync")
        self.state["phase"] = "phase0_sync"
        self.save_state()
        self.log("=== PHASE 0: Syncing pipeline scripts & hips_tilt config to remote ===")
        for rel in SYNC_SCRIPTS:
            if not self.scp_up(REPO_ROOT / rel, rel):
                raise RuntimeError(f"Failed syncing {rel} to {self.host}")
        cfg_rel = "configs/subject_hips_tilt_deg.json"
        if not self.state.get("scripts_synced"):
            if not self.scp_up(REPO_ROOT / cfg_rel, cfg_rel):
                raise RuntimeError(f"Failed syncing {cfg_rel} to {self.host}")
        elif self.remote_file_size(cfg_rel) is None:
            if not self.scp_up(REPO_ROOT / cfg_rel, cfg_rel):
                raise RuntimeError(f"Failed syncing missing {cfg_rel} to {self.host}")

        # Log remote GPU health snapshot
        hr = self.ssh_run(f"cd {shlex.quote(self.remote_root)} && {shlex.quote(self.remote_soma_py)} scripts/gpu_health.py --probe-json", timeout=60)
        self.log(f"[gpu_health] rc={hr.returncode}\n{hr.stdout.strip()}")
        self.state["scripts_synced"] = True
        self.save_state()

    def rebuild_and_verify_manifest(self) -> bool:
        self.log("Rebuilding release manifest on remote (with --device auto GPU fallback)...")
        cmd = (
            f"cd {shlex.quote(self.remote_root)} && "
            f"{shlex.quote(self.remote_soma_py)} scripts/build_release_manifest.py "
            f"--device auto --release-root release --log-dir outputs/batch_logs_v5"
        )
        rc = self.ssh_stream(cmd)
        if rc != 0:
            self.log(f"[ERROR] build_release_manifest.py failed rc={rc}")
            return False
        chk = self.ssh_run(
            f"cd {shlex.quote(self.remote_root)} && {shlex.quote(self.remote_soma_py)} -c "
            f"'import json; s=json.load(open(\"release/dataset_summary.json\")); v=s[\"verification\"]; "
            f"print(len(v[\"missing_files\"]), len(v[\"corrupt_files\"]), len(v[\"soma_layer_replay_failures\"]), v[\"soma_layer_replay_checked\"])'",
            timeout=30,
        )
        if chk.returncode != 0:
            self.log(f"[ERROR] failed reading dataset_summary.json verification block: {chk.stderr.strip()}")
            return False
        parts = chk.stdout.strip().split()
        miss, corr, rfail, rchk = [int(x) for x in parts[:4]]
        self.log(f"[manifest] missing={miss} corrupt={corr} replay_fail={rfail}/{rchk}")
        return miss == 0 and corr == 0 and rfail == 0

    def run_phase1_subject05(self) -> None:
        if self.state.get("subject05_done"):
            self.log("=== PHASE 1: Subject 05 already completed — skipping ===")
            return
        self.wait_for_remote("phase1_subject05")
        self.state["phase"] = "phase1_subject05"
        self.save_state()
        self.log("=== PHASE 1: Guarded reconversion of Subject 05 ===")
        rep_rel = "outputs/gemx_allmpg/subject05_reconvert_report.json"
        cmd = (
            f"cd {shlex.quote(self.remote_root)} && "
            f"{shlex.quote(self.remote_soma_py)} scripts/gemx_aggregate_and_calibrate.py guarded-reconvert "
            f"--subjects 05 --release-root release --log-dir outputs/batch_logs_v5 "
            f"--hips-tilt-json configs/subject_hips_tilt_deg.json "
            f"--index-json outputs/dataset_index.json --boot-audit outputs/bootstrap_audit.json "
            f"--ckpt outputs/checkpoints/soma_damo_v5_best.pt --report-json {rep_rel}"
        )
        rc = self.ssh_stream(cmd)
        if rc != 0:
            raise RuntimeError(f"Subject 05 guarded-reconvert exited rc={rc}")

        local_rep = self.out_dir / "subject05_reconvert_report.json"
        if not self.scp_down(rep_rel, local_rep):
            raise RuntimeError("Failed copying subject05_reconvert_report.json locally")
        rep = json.loads(local_rep.read_text(encoding="utf-8"))
        n_acc = int(rep.get("n_accepted", 0))
        self.log(f"[phase1] Subject 05: accepted={n_acc}/{rep.get('n_candidates', 0)}, restored={rep.get('n_restored', 0)}")

        if n_acc > 0:
            if not self.rebuild_and_verify_manifest():
                raise RuntimeError("Manifest verification failed after Subject 05 reconversion")
            acc_rels = [c["npz_rel_path"] for c in rep.get("clips", []) if c.get("decision") == "accepted"]
            ok_sync, _ = self.sync_and_verify_release_files(acc_rels)
            if not ok_sync:
                raise RuntimeError("SHA-256 sync failed after Subject 05 reconversion")

        # Backfill hips_tilt_deg on outputs/gemx_allmpg0 against the updated release
        self.log("[phase1] Backfilling hips_tilt_deg on outputs/gemx_allmpg0 ...")
        bf_cmd = (
            f"cd {shlex.quote(self.remote_root)} && "
            f"{shlex.quote(self.remote_soma_py)} scripts/gemx_aggregate_and_calibrate.py backfill-hips-tilt "
            f"--gemx-dir outputs/gemx_allmpg0 --soma-root release --audit-name allmpg_0_audit.json --force"
        )
        bf_rc = self.ssh_stream(bf_cmd)
        if bf_rc != 0:
            self.log(f"[warn] allmpg_0 backfill exited rc={bf_rc} (continuing)")
        else:
            self.scp_down("outputs/gemx_allmpg0/allmpg_0_audit.json", self.out_dir / "allmpg_0_audit.json")

        self.state["subject05_done"] = True
        self.state["subject05_accepted"] = n_acc
        self.state["subject05_restored"] = int(rep.get("n_restored", 0))
        self.save_state()

    def ensure_zip_synced(self, name: str) -> bool:
        lpath = self.videos_dir / name
        if not lpath.is_file():
            return False
        ok_z, _ = check_zip_valid(lpath)
        if not ok_z:
            return False
        local_sz = lpath.stat().st_size
        rrel = f"data/cmu_mpg_zips/{name}"
        rem_sz = self.remote_file_size(rrel)
        if rem_sz == local_sz:
            return True
        self.log(f"[sync] Uploading {name} ({local_sz / 1e6:.1f} MB) -> {self.host}:{self.remote_root}/{rrel}")
        if not self.scp_up(lpath, rrel):
            return False
        rem_after = self.remote_file_size(rrel)
        if rem_after != local_sz:
            self.log(f"[warn] size mismatch after scp for {name}: local={local_sz} remote={rem_after}")
            return False
        return True

    def run_gemx_for_archive(self, name: str) -> bool:
        stem = Path(name).stem
        rem_dir = f"outputs/gemx_allmpg/{stem}"
        audit_rel = f"{rem_dir}/{stem}_audit.json"
        if self.remote_file_size(audit_rel) is not None:
            self.log(f"[phase2] {name} already audited on remote ({audit_rel}) — marking done")
            self.state["audited_archives"][name] = {"status": "done", "remote_dir": rem_dir}
            self.save_state()
            return True

        attempts = int(self.state["archive_attempts"].get(name, 0))
        if attempts >= 3:
            self.log(f"[phase2] {name} hit retry cap (3) — skipping further retries")
            self.state["audited_archives"][name] = {"status": "failed_retry_cap", "remote_dir": rem_dir}
            self.save_state()
            return False

        self.state["archive_attempts"][name] = attempts + 1
        self.state["phase"] = f"phase2_gemx:{name}"
        self.save_state()
        self.log(f"=== PHASE 2: Running GEM-X on {name} (attempt {attempts + 1}/3, --gpus auto) ===")
        cmd = (
            f"cd {shlex.quote(self.remote_root)} && "
            f"{shlex.quote(self.remote_gemx_py)} scripts/gemx_cmu_prototype.py "
            f"--zip-path data/cmu_mpg_zips/{shlex.quote(name)} "
            f"--all-in-zip --out-dir {shlex.quote(rem_dir)} "
            f"--launch-multi-gpu --gpus auto"
        )
        rc = self.ssh_stream(cmd)
        if rc == 0 and self.remote_file_size(audit_rel) is not None:
            self.scp_down(audit_rel, self.out_dir / f"{stem}_audit.json")
            self.state["audited_archives"][name] = {"status": "done", "remote_dir": rem_dir}
            self.save_state()
            self.log(f"[phase2] {name} COMPLETE -> {audit_rel}")
            return True

        self.log(f"[warn] GEM-X on {name} exited rc={rc} (audit_present={self.remote_file_size(audit_rel) is not None})")
        return False

    def run_phase2_stream(self) -> None:
        self.log("=== PHASE 2: Streaming GEM-X audit across all 12 allmpg_*.zip archives ===")
        while True:
            dl_files: dict[str, Any] = {}
            if self.download_status.exists():
                try:
                    dl_files = json.loads(self.download_status.read_text(encoding="utf-8")).get("files", {})
                except Exception as exc:
                    self.log(f"[warn] failed reading {self.download_status}: {exc}")

            did_work = False
            pending_dl = 0
            pending_audit = 0

            for name in ALLMPG_ARCHIVES:
                if name in self.state["audited_archives"]:
                    continue
                ent = dl_files.get(name, {})
                dl_st = ent.get("status", "pending")
                if dl_st in ("done", "skipped_existing"):
                    pending_audit += 1
                    self.wait_for_remote(f"phase2_sync:{name}")
                    if self.ensure_zip_synced(name):
                        self.run_gemx_for_archive(name)
                        did_work = True
                elif dl_st == "failed":
                    self.log(f"[phase2] {name} download status is 'failed' — recording skipped_download_failed")
                    self.state["audited_archives"][name] = {"status": "skipped_download_failed"}
                    self.save_state()
                else:
                    pending_dl += 1

            # Check if every archive has resolved in audited_archives
            unresolved = [n for n in ALLMPG_ARCHIVES if n not in self.state["audited_archives"]]
            if not unresolved:
                self.log("[phase2] All 12 archives resolved!")
                break
            if not did_work:
                self.state["phase"] = f"phase2_waiting_downloads(dl={pending_dl},audit={pending_audit})"
                self.save_state()
                self.log(f"[phase2] Waiting for downloads/retries (pending_dl={pending_dl}, pending_audit={pending_audit}) ...")
                time.sleep(self.args.poll_sec)

    def run_phase3_calibrate_and_sync(self) -> None:
        if self.state.get("phase3_done"):
            self.log("=== PHASE 3: Already completed — skipping ===")
            return
        self.wait_for_remote("phase3_aggregate")
        self.state["phase"] = "phase3_aggregate"
        self.save_state()
        self.log("=== PHASE 3: Corpus-wide GEM-X aggregation, calibration & guarded reconversion ===")

        gemx_dirs = ["outputs/gemx_allmpg0"]
        for name, info in sorted(self.state["audited_archives"].items()):
            rdir = info.get("remote_dir")
            if rdir and rdir not in gemx_dirs and info.get("status") in ("done", "preexisting"):
                gemx_dirs.append(rdir)

        dirs_arg = " ".join(shlex.quote(d) for d in gemx_dirs)
        full_audit_rel = "outputs/gemx_allmpg/full_gemx_audit.json"
        agg_cmd = (
            f"cd {shlex.quote(self.remote_root)} && "
            f"{shlex.quote(self.remote_soma_py)} scripts/gemx_aggregate_and_calibrate.py aggregate-all "
            f"--gemx-dirs {dirs_arg} --manifest release/manifest.json "
            f"--hips-tilt-json configs/subject_hips_tilt_deg.json --out-json {full_audit_rel}"
        )
        rc = self.ssh_stream(agg_cmd)
        if rc != 0:
            raise RuntimeError(f"aggregate-all failed rc={rc}")

        self.scp_down(full_audit_rel, self.out_dir / "full_gemx_audit.json")
        self.scp_down("configs/subject_hips_tilt_deg.json", REPO_ROOT / "configs" / "subject_hips_tilt_deg.json")
        audit = json.loads((self.out_dir / "full_gemx_audit.json").read_text(encoding="utf-8"))

        new_subs = sorted(set(self.state.get("pending_reconvert_subjects", [])) | set(audit.get("newly_calibrated_subjects", [])))
        self.state["pending_reconvert_subjects"] = new_subs
        self.save_state()

        corpus_rep: dict[str, Any] = {"n_candidates": 0, "n_accepted": 0, "n_restored": 0, "subjects": new_subs}
        if new_subs:
            self.state["phase"] = "phase3_reconvert"
            self.save_state()
            subs_arg = " ".join(shlex.quote(s) for s in new_subs)
            rep_rel = "outputs/gemx_allmpg/corpus_reconvert_report.json"
            self.log(f"[phase3] Guarded reconversion for newly calibrated subjects: {new_subs}")
            rc_cmd = (
                f"cd {shlex.quote(self.remote_root)} && "
                f"{shlex.quote(self.remote_soma_py)} scripts/gemx_aggregate_and_calibrate.py guarded-reconvert "
                f"--subjects {subs_arg} --release-root release --log-dir outputs/batch_logs_v5 "
                f"--hips-tilt-json configs/subject_hips_tilt_deg.json "
                f"--index-json outputs/dataset_index.json --boot-audit outputs/bootstrap_audit.json "
                f"--ckpt outputs/checkpoints/soma_damo_v5_best.pt --report-json {rep_rel}"
            )
            rc_r = self.ssh_stream(rc_cmd)
            if rc_r != 0:
                raise RuntimeError(f"corpus guarded-reconvert failed rc={rc_r}")
            local_crep = self.out_dir / "corpus_reconvert_report.json"
            if not self.scp_down(rep_rel, local_crep):
                raise RuntimeError("Failed copying corpus_reconvert_report.json locally")
            corpus_rep = json.loads(local_crep.read_text(encoding="utf-8"))
            if int(corpus_rep.get("n_accepted", 0)) > 0:
                if not self.rebuild_and_verify_manifest():
                    raise RuntimeError("Manifest verification failed after corpus reconversion")
                acc_rels = [c["npz_rel_path"] for c in corpus_rep.get("clips", []) if c.get("decision") == "accepted"]
                ok_sync, _ = self.sync_and_verify_release_files(acc_rels)
                if not ok_sync:
                    raise RuntimeError("SHA-256 sync failed after corpus reconversion")
            self.state["pending_reconvert_subjects"] = []
            self.save_state()

        # Render QA sheet for top 8 flagged high-conf clips across all audited archives
        flagged = audit.get("flagged_high_conf", [])[:8]
        qa_png_rel = "outputs/gemx_allmpg/full_flagged_qa_sheet.png"
        if flagged:
            self.state["phase"] = "phase3_qa_sheet"
            self.save_state()
            top_cids = " ".join(shlex.quote(x["clip_id"]) for x in flagged)
            qa_cmd = (
                f"cd {shlex.quote(self.remote_root)} && "
                f"{shlex.quote(self.remote_soma_py)} scripts/render_gemx_proto_qa.py "
                f"--device auto --proto-dirs {dirs_arg} --soma-root release "
                f"--clips {top_cids} --out-png {qa_png_rel}"
            )
            qa_rc = self.ssh_stream(qa_cmd)
            if qa_rc == 0:
                self.scp_down(qa_png_rel, self.out_dir / "full_flagged_qa_sheet.png")
            else:
                self.log(f"[warn] render_gemx_proto_qa.py exited rc={qa_rc}")

        summary = {
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "audited_archives": self.state["audited_archives"],
            "n_completed_clips": audit.get("n_completed", 0),
            "n_error_clips": audit.get("n_errors", 0),
            "confidence_tiers": audit.get("confidence_tiers", {}),
            "n_flagged_high_conf": len(audit.get("flagged_high_conf", [])),
            "active_hips_tilt_subjects": audit.get("active_hips_tilt_subjects", []),
            "newly_calibrated_subjects": audit.get("newly_calibrated_subjects", []),
            "duplicate_propagated_subjects": audit.get("duplicate_propagated_subjects", []),
            "subject05_accepted": self.state.get("subject05_accepted", 0),
            "subject05_restored": self.state.get("subject05_restored", 0),
            "corpus_reconvert_accepted": int(corpus_rep.get("n_accepted", 0)),
            "corpus_reconvert_restored": int(corpus_rep.get("n_restored", 0)),
        }
        _atomic_write_json(self.out_dir / "autonomous_run_summary.json", summary)
        self.state["phase3_done"] = True
        self.state["phase"] = "complete"
        self.save_state()
        self.log(f"=== AUTONOMOUS PIPELINE COMPLETE ===\n{json.dumps(summary, indent=2)}")

    def run(self) -> int:
        self.log("Starting run_autonomous_gemx_pipeline.py")
        self.ensure_phase0_synced()
        self.run_phase1_subject05()
        if self.args.stop_after_phase1:
            self.log("--stop-after-phase1 set; exiting cleanly after Phase 1.")
            return 0
        self.run_phase2_stream()
        self.run_phase3_calibrate_and_sync()
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Autonomous zero-prompt GEM-X verification & calibration orchestrator")
    ap.add_argument("--remote-host", default="arch-cglab")
    ap.add_argument("--remote-root", default="/home/kakakim/Documents/2026/cmu_soma")
    ap.add_argument("--remote-soma-python", default="/home/kakakim/Documents/2026/cmu_soma/.venv/bin/python")
    ap.add_argument("--remote-gemx-python", default="/home/kakakim/Documents/2026/gem_x/.venv/bin/python")
    ap.add_argument("--videos-dir", default="/home/kakakim/Videos")
    ap.add_argument("--poll-sec", type=int, default=60)
    ap.add_argument("--stop-after-phase1", action="store_true")
    args = ap.parse_args()
    orch = Orchestrator(args)
    try:
        return orch.run()
    except Exception as exc:
        orch.state["last_error"] = f"{type(exc).__name__}: {exc}"
        orch.save_state()
        orch.log(f"[FATAL] {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
