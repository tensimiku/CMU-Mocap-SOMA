# CMU-Mocap-SOMA Visual QA, Comparison Videos & Offline 3D Viewer

[← Back to README](../README.md) · [Pipeline & Metrics](PIPELINE.md) · [Artifact Fixes](ARTIFACT_FIXES.md)

All rendered comparison videos, refreshed static QA sheets, and the interactive offline viewer use the bundled **55-bone `lod="mid"` procedural twist rig** (`viewer_assets/soma_mid_rig.npz`, `18,056` verts / `36,108` faces, `0.000–0.001 mm` p95 vs. live `SOMALayer(lod='mid')`; `soma_low_rig.npz` fallback) with **zero CUDA / `py-soma-x` dependencies**.

---

## 1. Side-by-Side Comparison Videos (`qa_videos/`)

### Raw ASF/AMC-Fail vs. CMU-Mocap-SOMA Samples (`qa_videos/amc_fail_samples/`)

Hosted on [Hugging Face Hub (`kakakim/CMU-Mocap-SOMA`)](https://huggingface.co/datasets/kakakim/CMU-Mocap-SOMA/tree/main/qa_videos/amc_fail_samples) (30 fps H.264, `CMU Original Skeleton | C3D Real Optical Markers | SOMA-X 55-bone Mesh`):

- **Combined highlight reel (`57.30 s`, `1280×540`, `5.4 MB`)**: `qa_videos/amc_fail_samples/amc_fail_vs_soma_reel.mp4`

| Clip Video | Motion | Raw ASF/AMC Failure | CMU-Mocap-SOMA Result |
| :--- | :--- | :--- | :--- |
| `03_02.mp4` (`3.07 s`) | Walk on uneven terrain | `142.19 mm` divergence from C3D | `c3d_neural_pure` · **`6.84 mm` Gold** |
| `05_16.mp4` (`4.40 s`) | Ballet (`coupe dessous, jete`) | Pelvis 180° flip | `c3d_neural_hybrid` · **`27.65 mm` Gold** |
| `89_03.mp4` (`6.57 s`) | Flip & one-hand stand | Broken AMC + static pelvis L↔R swap | `c3d_neural_pure` · **`22.30 mm` Gold** |
| `90_19.mp4` (`8.67 s`) | Monkey backflip | `131.56 mm` divergence from C3D | `c3d_neural_pure` · **`27.35 mm` Gold** |
| `104_26.mp4` (`9.17 s`) | Crouch | Legs off `537–611 mm` | `c3d_neural_pure` · **`14.52 mm` Gold** |
| `138_31.mp4` (`5.43 s`) | Story | Upside-down head (`-0.423`) + exit tail | `c3d_neural_pure` · **`8.49 mm` Gold** |
| `126_02.mp4` (`14.67 s`) | Back Stroke | `179°` arm-hand counter-twist | `c3d_neural_pure` · **`21.26 mm` Gold** |
| `01_14.mp4` (`19.50 s`) | Playground monkey bars | Counter-twist & overhead elbow bend | `c3d_neural_pure` · **`28.86 mm` Gold** |

### Rendering Custom Videos (`scripts/render_compare_video.py`)

CPU-parallel renderer supporting any clip, tier, subject, or the full dataset:

```bash
# Curated 12-clip showcase + highlight reel + 4x3 mosaic
python scripts/render_compare_video.py --root . --showcase --workers 12 --fps 30

# Specific clips at full 60 fps
python scripts/render_compare_video.py --root . --clips 02_01 24_01 144_01 --fps 60

# Inspect a specific tier or all 2,546 clips
python scripts/render_compare_video.py --root . --tier silver --workers 8
python scripts/render_compare_video.py --root . --all --workers 16 --fps 30
```

---

## 2. Interactive Offline WebGL 2 3D Comparison Viewer

Inspect **all `2,546` converted motions** interactively in your browser with **zero CDN / zero CUDA / zero `py-soma-x` dependencies**:

```bash
python scripts/compare_viewer.py --root . --port 8765 --open
# Optional: point directly to raw CMU ASF/AMC and C3D folders
python scripts/compare_viewer.py --root . \
  --cmu-asf-dir /path/to/cmu/subjects \
  --cmu-c3d-dir /path/to/cmu/c3d \
  --port 8765 --open
```

- **Display modes**: Side-by-Side and semi-transparent **Overlay (`O`)**, live CMU original skeleton (`cyan`=Left, `coral`=Right, `green`=`+Y` head up, `yellow`=`+Z` head forward), optional C3D markers, SOMA-X bones & trail.
- **Navigation & filtering**: Search + filter chips (`Gold`/`Silver`/`Bronze`, `C3D Hybrid`, `Head Fix`, `C3D Pure/144`, `AMC-Only`, `Duplicates`), sort by RMSE / limb error / jerk / angular velocity / duration, camera presets (`1`–`5`), playback speed (`0.25x`–`2x`), frame step (`←`/`→`), and clip switching (`[`/`]`).

---

## 3. Refreshed Static QA Sheets (`qa_sheets/`)

All 14 sheets below were freshly rendered from the final `CMU-Mocap-SOMA` `.npz` outputs using `scripts/render_qa_sheets.py` (`5` evenly spaced frames × `3` synchronized panels: `CMU Original | C3D Real Optical Markers | CMU-Mocap-SOMA 55-bone mid`) with current `manifest.json` metrics:

```bash
python scripts/render_qa_sheets.py --root . --cmu-asf-dir /path/to/cmu/subjects
```

| Normal Walk (`02_01`) | Handstand/Cartwheel (`117_05`) | Prone/Back Swimming (`126_01`) |
| :---: | :---: | :---: |
| ![02_01](../qa_sheets/qa_02_01.png) | ![117_05](../qa_sheets/qa_117_05.png) | ![126_01](../qa_sheets/qa_126_01.png) |

| Swimming (`126_07`) | Head-Flip Recovery (`127_32`) | Complex Action (`138_42`) |
| :---: | :---: | :---: |
| ![126_07](../qa_sheets/qa_126_07.png) | ![127_32](../qa_sheets/qa_127_32.png) | ![138_42](../qa_sheets/qa_138_42.png) |

| Blank-Trimmed Pure C3D (`138_54`) | Head-Flip 60 Hz (`143_21`) | C3D-Only Handstand (`144_01`) |
| :---: | :---: | :---: |
| ![138_54](../qa_sheets/qa_138_54.png) | ![143_21](../qa_sheets/qa_143_21.png) | ![144_01](../qa_sheets/qa_144_01.png) |

| C3D-Only Kick (`144_05`) | C3D-Only Action (`144_32`) | Multi-Actor Interaction (`23_17`) |
| :---: | :---: | :---: |
| ![144_05](../qa_sheets/qa_144_05.png) | ![144_32](../qa_sheets/qa_144_32.png) | ![23_17](../qa_sheets/qa_23_17.png) |

| Head-Flip Recovery (`24_01`) | Ankle 180° & 1-DOF Toe (`69_35`) |
| :---: | :---: |
| ![24_01](../qa_sheets/qa_24_01.png) | ![69_35](../qa_sheets/qa_69_35.png) |
