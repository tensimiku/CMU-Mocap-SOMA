---
license: other
license_name: mit-code-and-cmu-mocap-data
license_link: https://huggingface.co/datasets/kakakim/CMU-Mocap-SOMA/blob/main/DATA_LICENSE.md
pretty_name: CMU-Mocap-SOMA
task_categories:
  - robotics
  - image-to-3d
  - other
tags:
  - mocap
  - cmu-mocap
  - soma
  - soma-x
  - 3d-human-motion
  - character-animation
  - retargeting
size_categories:
  - 1K<n<10K
---

# CMU-Mocap-SOMA

A standalone, license-clean conversion of the **entire CMU Motion Capture Database** (`2,546 / 2,548` clips, `113` subjects, **`2,386,157` frames / `11.047` hours** at **60 fps**, **`94.0%` C3D optical coverage**) into official **NVlabs/SOMA-X** `.npz` format (`keep_root=False`, `identity_coeffs=0`, per-subject ASF-fitted `scale_params`, including C3D-only Subject `144`).

- **GitHub (Code, Docs & Offline 3D Viewer)**: https://github.com/tensimiku/CMU-Mocap-SOMA
- **Hugging Face Hub (Refined Dataset & Sample Videos)**: https://huggingface.co/datasets/kakakim/CMU-Mocap-SOMA

## Key Highlights

- **Zero AMASS / SMPL-X dependencies** — built solely from open CMU ASF/AMC + optical C3D data and Apache-2.0 **NVlabs/SOMA-X**, with CC BY 4.0 **Kimodo-SOMA** statistics used for neural training & shoulder rhythm only (zero redistributed SprongMotion clips).
- **Marker-grounded neural recovery (`SOMA-DAMO v5`)** — combines surgical ASF/AMC cleaning with a custom SOMA-native **DAMO** transformer (`lod="low"` barycentric Area + Vicon-41 marker sampling), lowering corpus C3D RMSE to **`10.55 mm` median / `22.08 mm` p95 / `43.72 mm` max**.
- **98.2% Gold quality, zero unique Bronze** — **`2,501 / 2,546` Gold** clips (`2,149` unique Gold), `42` Silver, and `3` Bronze (all duplicates of Gold Subject `90` twins); **`0 / 2,546`** corrupt or missing files.
- **Biomechanical & anomaly hygiene** — universal H2 foot alignment, exact 1-DOF `ToeBase` hinge (`max 5.00°`, `0 > 5.5°`), lossless `ForeArm → Hand` twist transfer (`0 > 1°`), flipped-wrist/head/pelvis/knee-branch/leg-spin repairs (`0 / 111` pure-C3D straight-leg Y-spins, `0` `knee_step > 25°`, `0` `spine_yaw > 90°`), and matched-FPS multi-actor C3D disambiguation (`110 / 110`).
- **Lightly-trimmed pure-C3D rescue** — `56` divergent or counter-twisted clips promoted cleanly to `c3d_neural_pure`, plus volume-exit tail trimming (`138_31`: `8.49 mm`, `104_26`: `14.52 mm`, `89_03`: `22.30 mm`, `01_14`: `28.86 mm`).

---

## Corpus Summary

| Metric | Value |
| :--- | ---: |
| Converted / indexed clips | **`2,546 / 2,548`** (`2` degenerate 2-frame clips excluded: `90_10`, `121_10`) |
| Subjects (incl. C3D-only Subject `144`) | `113` |
| C3D optical coverage | **`2,395 / 2,548` (`94.0%`)** |
| Target frame rate | `60.0 fps` (`266` source rates corrected from C3D headers) |
| Total duration / frames | **`11.047` hours** (`2,386,157` frames) |
| Unique non-duplicate clips | `2,179` clips / `10.118` hours (`367` duplicate clips tagged) |
| Dataset size (`motions/`) | `659.46 MB` (compressed `.npz`) |
| C3D inlier RMSE (median / p95 / max) | **`10.55` / `22.08` / `43.72 mm`** (`mean 11.76 mm`) |
| EE angular velocity max (raw → final p50) | `1,629.6 → 243.6 °/s` (`p95 515.4 °/s`) |
| EE position jerk max (raw → final p50) | `40,932 → 941 m/s³` (`p95 2,755 m/s³`) |
| Subject `144` C3D-only (`n=34`) | **`34 / 34` Gold** (`10.55 mm` median, `21.69 mm` max) |

### Solver Modes

| Mode | Clips | Summary |
| :--- | ---: | :--- |
| `c3d_neural_hybrid` | `2,239` | Cleaned ASF/AMC warm start refined with `SOMA-DAMO v5` + differentiable FK + IRLS |
| `asf_amc_temporal` | `189` | Stage-1 H2-aligned ASF/AMC refined with temporal jerk & biomechanical barriers |
| `c3d_neural_pure` | `111` | `34` Subject `144` + `21` unmatched C3D + `56` promoted divergent/counter-twist clips |
| `c3d_neural_override` | `7` | Head-inverted clips overriding `Neck1/Neck2/Head` from `SOMA-DAMO` |

### Quality Tiers

| Tier | Clips | Share | Criteria |
| :--- | ---: | ---: | :--- |
| **`gold`** | **`2,501`** | **`98.2%`** | C3D `rmse ≤ 30 mm` (or AMC `limb_err ≤ 5°`), `ee_av ≤ 950 °/s`, `jerk ≤ 3,500 m/s³`, `head·up ≥ 0` |
| **`silver`** | `42` | `1.6%` | C3D `rmse ≤ 60 mm` (or AMC `limb_err ≤ 12°`), `jerk ≤ 6,000 m/s³` |
| **`bronze`** | `3` | `0.1%` | Only AMC-only Subject `121` duplicates (`121_19/21/31`; Gold Subject `90` twins) |

---

## Visual Showcase

Top row: aligned **raw CMU ASF/AMC skeleton** (`cyan`=Left, `coral`=Right, `gold`=Spine/Head) + green C3D optical markers. Bottom row: solved **NVlabs/SOMA-X 55-bone `lod="mid"` mesh** on the exact same camera and markers.

![Raw CMU ASF/AMC vs. CMU-Mocap-SOMA](docs/images/example_amc_vs_c3d_neural.png)

### Raw ASF/AMC-Fail → CMU-Mocap-SOMA Sample Videos

30 fps H.264 side-by-side renders (`CMU Original | C3D Markers | SOMA-X 55-bone`) hosted in [`qa_videos/amc_fail_samples/`](https://huggingface.co/datasets/kakakim/CMU-Mocap-SOMA/tree/main/qa_videos/amc_fail_samples) — combined reel: **`amc_fail_vs_soma_reel.mp4`** (`57.30 s`, `1280×540`, `5.4 MB`):

| Sample | Motion | Raw ASF/AMC Failure | CMU-Mocap-SOMA |
| :--- | :--- | :--- | :--- |
| `03_02.mp4` | Walk on uneven terrain | `142.19 mm` C3D divergence | `c3d_neural_pure` · **`6.84 mm` Gold** |
| `05_16.mp4` | Ballet (`coupe dessous, jete`) | Pelvis 180° flip | `c3d_neural_hybrid` · **`27.65 mm` Gold** |
| `89_03.mp4` | Flip & one-hand stand | Broken AMC + static pelvis swap | `c3d_neural_pure` · **`22.30 mm` Gold** |
| `90_19.mp4` | Monkey backflip | `131.56 mm` C3D divergence | `c3d_neural_pure` · **`27.35 mm` Gold** |
| `104_26.mp4` | Crouch | Legs off `537–611 mm` | `c3d_neural_pure` · **`14.52 mm` Gold** |
| `138_31.mp4` | Story | Upside-down head (`-0.423`) + tail | `c3d_neural_pure` · **`8.49 mm` Gold** |
| `126_02.mp4` | Back Stroke | `179°` arm-hand counter-twist | `c3d_neural_pure` · **`21.26 mm` Gold** |
| `01_14.mp4` | Playground monkey bars | Counter-twist & overhead elbow bend | `c3d_neural_pure` · **`28.86 mm` Gold** |

---

## Format & Quickstart

Each `motions/<subject>/<clip>.npz` follows official **NVlabs/SOMA-X** format (`keep_root=False`, Y-up meters, `+Z` initial facing):

| Key | Shape / Dtype | Description |
| :--- | :--- | :--- |
| `poses` | `(T, 77, 3)` `float32` | T-pose-relative local axis-angle rotations (Root stripped) |
| `transl` | `(T, 3)` `float32` | Root (`Hips`) world translation in meters |
| `identity_coeffs` | `(1, 128)` `float32` | Neutral SOMA identity (`0`) |
| `scale_params` | `(1, 60)` `float32` | Per-subject ASF-fitted bone length ratios |
| `joint_orient` / `joint_names` | `(77, 3, 3)` / `(77,)` | Canonical T-pose orientations and public joint names |
| `fps`, `source_fps`, `clip_id`, `solver_mode`, `is_duplicate` | scalars | Provenance, source rate (`60`/`120`), and duplicate-cluster metadata |

```python
import csv, torch
from soma import SOMALayer
from soma.io import load_soma_npz

with open("manifest.csv", newline="", encoding="utf-8") as f:
    clips = [r for r in csv.DictReader(f) if r["status"] == "ok" and r["quality_tier"] == "gold" and r["is_duplicate"] == "False"]

motion = load_soma_npz(clips[0]["npz_path"])
layer = SOMALayer(identity_model_type="soma", device="cuda", lod="mid")
with torch.no_grad():
    layer.prepare_identity(torch.from_numpy(motion.identity_coeffs).cuda(), torch.from_numpy(motion.scale_params).cuda())
    verts = layer.pose(poses=torch.from_numpy(motion.poses).cuda(), transl=torch.from_numpy(motion.transl).cuda())["vertices"]
```

---

## Documentation

- **[`docs/PIPELINE.md`](docs/PIPELINE.md)** — Architecture diagram, full quantile & hygiene metrics, SOMA identity/bone-length audit, Stage-1 repairs, repository layout, and reproduction commands.
- **[`docs/ARTIFACT_FIXES.md`](docs/ARTIFACT_FIXES.md)** — Complete Phase 4–8 Before ↔ After root-cause analyses and `SOMALayer` comparison sheets.
- **[`docs/VISUAL_QA.md`](docs/VISUAL_QA.md)** — Sample videos, interactive zero-CDN WebGL 2 3D viewer, and all `14` refreshed static QA contact sheets.

---

## License & Citations

- **Pipeline code (`scripts/`)**: **MIT License** — see [`LICENSE`](LICENSE).
- **Dataset (`motions/`, manifests, summary)**: Derived from the [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/) (commercial & non-commercial use allowed with attribution; no raw database resale) — see [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Body model & prior**: [NVlabs/SOMA-X](https://github.com/NVlabs/SOMA-X) (Apache-2.0). Scapulohumeral stats & synthetic training markers used a subset of [`SegerEnd/SprongMotion-100K`](https://huggingface.co/datasets/SegerEnd/SprongMotion-100K) by **Seger Endendijk (`segerend.nl`)** (CC BY 4.0, generated with `nvidia/Kimodo-SOMA-RP-v1.1`); **zero SprongMotion clips are redistributed**. Neural solver inspired by **DAMO** (SIGGRAPH 2025, `CritBear/damo`).

```bibtex
@misc{cmu_mocap,
  author       = {{Carnegie Mellon University Graphics Lab}},
  title        = {CMU Graphics Lab Motion Capture Database},
  howpublished = {\url{http://mocap.cs.cmu.edu/}},
}
```
