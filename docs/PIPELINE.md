# CMU-Mocap-SOMA Conversion Pipeline & Technical Reference

[← Back to README](../README.md) · [Artifact Fixes](ARTIFACT_FIXES.md) · [Visual QA & Viewer](VISUAL_QA.md)

This document details the full conversion architecture, corpus-level metrics, SOMA identity/skeleton-offset verification, Stage-1 surgical repairs, repository layout, and step-by-step reproduction instructions for **CMU-Mocap-SOMA**.

---

## 1. Pipeline Architecture

```text
Raw CMU (ASF/AMC + C3D, Kaggle kmader/cmu-mocap + allc3d_56789)
  ├─ 1. Audit & Index (scripts/cmu_io.py)
  │     • Lenient C3D parser (fixes Vicon analog_rate header assertion), Rx(-90°) -> Y-up meters
  │     • Real skin marker extraction & matched-FPS 2D Kabsch + velocity-corr multi-actor matching (110/110 exact GT)
  │     • C3D/physics/duplicate-verified 60 Hz / 120 Hz source rate table + SHA-1 duplicate cluster tagging
  ├─ 2. Stage-1 ASF/AMC Surgical Cleaner (scripts/asf_cleaner.py)
  │     • Leading/trailing zero-frame dropout trim & mid-clip teleport repair
  │     • Universal H2 foot/toe alignment (a_ltib/a_rtib applied to foot/toe frames across all 112 ASF skeletons)
  │     • Swing-twist 180° dual-branch unwrap (ankles, wrists, knee/elbow-gated proximal limbs) + burst SLERP + tanh clamps
  │     • Chord-guided Neck1/Neck2/Head + per-subject uniform 12-segment ASF -> SOMA scale_params fitting
  ├─ 3. SOMA-Native DAMO v5 Neural Marker Solver (scripts/soma_damo_model.py, train_soma_damo.py)
  │     • Center-Aligned Multi-Head Attention Transformer (8,125,647 params, seq_len=7, +1 outlier class)
  │     • lod="low" (4,505 verts / 9,006 tris) barycentric Area + Vicon-41 region-balanced synthetic sampling
  │     • 1,285 Gold H2-cleaned CMU C3D clips + 4,500 Kimodo-SOMA (1.62M frames) + bronze-aug
  └─ 4. GPU Differentiable SOMA-X Hybrid Optimizer & RTS Polish (scripts/soma_hybrid_solver.py)
        • 2-hop kinematic-neighbor LBS + geometry LBS fallback + camera-volume exit guard + C3D palm-inversion detector
        • Case-0 static & dynamic pelvis L↔R swap repair + knee-pole-vector IK + occluded knee/elbow fallback
        • Lateral-knee Y-spin guard (bend > 25° & dot(x_col, pelvis_x) > 0.35; 0/111 pure-C3D straight-leg Y-spins)
        • Lossless SOMA-native ForeArm->Hand twist transfer + Kimodo-SOMA clavicle prior + 1-DOF ToeBase hinge
        • Stateless proximal femur/humerus flip repair + physical (1.75 m) & paired-AMC (0.35 m) outlier gating + Huber/IRLS
        • Exact gimbal-free ASF joint-limit barriers + mild/full limb-aware RTS guard + leg-only stance lock
        • Lightly-trimmed pure-C3D rescue (65 promoted + pure-C3D tail trim + curated neutral wrist swing)
        • GEM-X video audit (935/936 clips): rigid Hips tilt calibration (Subjects 05/26/28/39) + 3-way PA-C3D rescue (7 clips)
        • 55-bone procedural twist offline viewer rig (scripts/soma_skin_rig.py, export_viewer_rig.py; 0.001 mm p95 vs SOMALayer)
        • Frame-balanced ZSTD Parquet export (scripts/export_hf_parquet.py -> 20 HF Dataset Viewer shards)
```

### Key Algorithmic Highlights

- **Marker-grounded neural recovery (`SOMA-DAMO v5`, `lod="low"` barycentric)**: Fine-tuned on **`1,285` Gold paired CMU C3D ↔ SOMA clips** (with universal H2 foot/toe alignment) mixed with **`4,500` Kimodo-SOMA (`1.62M` frames @ 60 fps) synthetic marker sequences** sampled continuously from **`SOMALayer(lod="low")` (`4,505` verts, `9,006` tris)** via **barycentric area + Vicon-41 region-balanced weighting** (`vicon_region_mix=0.70`), reducing foot/toe rotation errors (`LeftFoot 21.98° → 6.98°`, `RightFoot 21.17° → 6.71°`, `LeftHand 15.85° → 14.38°`, `RightHand 19.62° → 17.69°` on real `TR_SUB(40)` clips vs. `v4`) and lowering corpus C3D RMSE **`p95 25.20 → 21.89 mm`**, **`max 57.33 → 43.72 mm`**.
- **Universal H2 foot alignment, 1-DOF toe hinge & straight-leg Y-spin guard**: Verified across all `112 / 112` CMU ASF skeletons (`ltibia/rtibia` universally splayed `±20.0°`, while `lfoot/rfoot` pitch varies `-48.6° .. -3.4°` per subject): applies `a_ltib`/`a_rtib` directly to foot/toe frames, preserves child toes across 180° ankle unwraps, enforces an exact 1-DOF `ToeBase` X-pitch hinge (`max_toe_offaxis_deg = 5.00°`, **`0` clips `> 5.5°`** vs. `2,140` clips `> 10°` in `v4`), and guards `disambiguate_limbs_from_vicon()` against lateral `RKNE/LKNE` marker offsets (`bend > 25°` + `dot(x_col, pelvis_x) > 0.35`, **`0 / 120`** pure-C3D straight-leg Y-spins; `79_78`: `59.5° → 1.6°`).
- **Lightly-trimmed pure-C3D rescue (Phase 7 + Curated Pass + GEM-X Audit)**: Automatically trims low-visibility volume-exit tails in both paired-promotion (`138_33`, `138_44`) and pure-C3D paths (`138_31`: `57.60 → 8.49 mm`, `117` trailing frames trimmed), rescues clean Vicon-41 clips where raw ASF/AMC diverges from C3D (`104_26`: `14.52 mm`, `03_02`: `6.84 mm`, `89_03`: `65.00 → 22.30 mm`, `90_01`, `90_19`: `27.35 mm`, `28_18`: `30.00 mm`, `88_05`: `46.46 → 28.19 mm`, `13_34`: `30.29 → 25.76 mm`, `126_02`: `31.53 → 21.26 mm`, `01_14`: `28.86 mm`, `05_06`: `28.49 mm`, `28_05`: `11.67 mm`, `26_11`, `28_03`, `28_07`, `29_20`, `88_02`, `104_48`, `111_06`, etc.), and applies neutral wrist-swing regularization on curated clips (`80_30`, `91_50`, `105_50`, `104_48`, `hSw ≤ 0.09°`).
- **Full `NVlabs/GEM-X` video audit & 3-way PA-C3D referee verification (`935 / 936` clips)**: Audited all `12 / 12` CMU `allmpg_*.zip` archives (`high=776, medium=84, low=75`; `271` PiPs masked, `432` multi-person scenes; `scripts/gemx_cmu_prototype.py`, `scripts/gemx_aggregate_and_calibrate.py`). Statistically calibrated rigid `Hips` sagittal tilt (`configs/subject_hips_tilt_deg.json`, rule: `n ≥ 3`, `|Δ| ≥ 10°`, `IQR ≤ 12°`, `sign ≥ 80%`, opposite `|spine_pitch| ≥ 8°`) on Subjects `05 (-20.6°)`, `26 (-12.8°)`, `28 (-21.0°)`, and `39 (-18.6°)` (`51 / 54` accepted, `3` safely restored: `05_05`, `05_16`, `28_11`). A 3-way PA-C3D referee audit (`scripts/gemx_c3d_referee_audit.py`, `n=762` high-conf clips) confirmed `SOMA 16.82 mm > BOOT 19.36 mm ≫ GEM-X 39.12 mm` and uncovered `7` genuine hidden part-level defects (`54_11`, `54_16`, `79_28`, `79_84`, `80_19`, `80_57`, `80_66`), all rescued via `c3d_neural_pure` (`0` restored, all Gold).
- **Upper-body & proximal-limb hygiene**: Elbow/knee-gated stateless anatomical-neutral proximal femur/humerus flip repair, relaxed `±140°` upper-arm twist barrier for palms-up/overhead poses, C3D palm-inversion detection, **lossless SOMA-native `ForeArm → Hand` twist transfer** (`0 / 2,546` with `|ForeArm twist| > 1°`), Kimodo-SOMA **scapulohumeral clavicle rhythm** (`0 / 2,546` with `|Clavicle twist| > 36°`), and flipped-wrist removal (`0 / 2,546` with `|Hand twist| > 95.5°` or `swing > 75.5°`).
- **Pelvis, knee-branch & stance-contact fixes**: Stage-1 AMC pelvis-flip repair + pre-filter C3D `LFWT ↔ RFWT` swap un-swapping (`05_16`: `27.65 mm`; `0 / 2,546` with `spine_yaw > 90°`), exact dual-branch knee conjugation + paired-Vicon analytical knee-pole-vector IK repair (`55_24`, `111_03`, `111_12`; `0 / 2,546` with `knee_step > 25°`), and leg-only velocity-scaled stance foot-pinning (`14_02`: `24.20 mm`, p95 `0.1535 m/s`).
- **Biomechanical & multi-actor safeguards**: Exact gimbal-free ASF joint-limit barriers and post-RTS safety projection for knees & elbows (`0 / 2,546` severe violations), matched-FPS multi-actor C3D disambiguation (`110 / 110` valid multi-actor clips exact GT match), camera-volume exit occlusion guarding, physical `1.75 m` + paired-AMC `0.35 m` outlier gating, and C3D-header/physics-verified `60 Hz / 120 Hz` source-rate handling (incl. **`266`** rate corrections from `allc3d_56789`).

---

## 2. Full Before → After Corpus Metrics

Taken directly from [`../dataset_summary.json`](../dataset_summary.json) across all `2,546` converted clips (`missing=0`, `corrupt=0`, `SOMALayer` replay `0/100` failures, `fallback_to_amc=3` [`82_01`, `82_18`, `87_04`], `geom_lbs_fallback=558`, `rts_pass2_guard=111`, `promoted_to_pure_c3d=65`).

| Metric | p05 | p25 | p50 (Median) | p75 | p95 | p99 | Max | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **C3D marker RMSE, inlier (mm)** | `6.07` | `8.28` | **`10.55`** | `13.69` | **`21.89`** | **`30.09`** | **`43.72`** | **`11.74`** |
| **C3D marker p95 error, inlier (mm)** | `11.41` | `15.47` | `19.34` | `24.85` | `41.31` | `60.06` | `89.61` | `21.77` |
| **Limb direction error, all AMC-backed (°)** | `1.42` | `3.52` | **`4.08`** | `4.89` | `6.79` | `8.82` | `24.17` | `4.26` |
| **Limb direction error, AMC-only (°)** | `0.83` | `1.13` | **`1.27`** | `2.02` | `7.01` | `12.07` | `13.37` | `2.07` |
| **Raw max EE angular velocity (°/s)** | `362.4` | `807.7` | `1,629.6` | `3,666.9` | `21,447.1` | `21,596.3` | `21,600.0` | `4,217.3` |
| **Final max EE angular velocity (°/s)** | `108.8` | `168.9` | **`243.4`** | `331.1` | **`516.1`** | **`654.9`** | `941.8` | `265.6` |
| **Raw max EE position jerk (m/s³)** | `3,476` | `12,730` | `40,932` | `86,896` | `264,828` | `2,201,819` | `12,291,774` | `121,684` |
| **Final max EE position jerk (m/s³)** | `196` | `449` | **`939`** | `1,644` | **`2,740`** | **`3,379`** | **`4,306`** | **`1,137`** |
| **Final p99.5 EE position jerk (m/s³)** | `119` | `272` | `546` | `1,016` | `1,895` | `2,538` | **`3,701`** | `722` |
| **Subject 144 C3D-only RMSE (mm, n=34)** | `6.14` | `9.59` | **`10.55`** | `11.54` | **`21.44`** | `21.61` | **`21.69`** | **`11.39`** |

### Full-Corpus Hygiene Audit (`2,546` Clips)

- **Quality tiers**: **`gold: 2,502 (98.3%, 2,150 unique)`**, `silver: 41 (1.6%, 29 unique)`, `bronze: 3 (0.1%, 0 unique — AMC-only Subject 121 duplicates 121_19/21/31)`, `excluded: 2` (`90_10`, `121_10`).
- **C3D RMSE (`v4 → v5`)**: `p50 11.08 → 10.55 mm`, `p95 25.20 → 21.89 mm`, `p99 32.93 → 30.09 mm`, `max 57.33 → 43.72 mm`, `mean 12.71 → 11.74 mm`.
- **Subject `144` (`n=34`)**: `34 / 34` Gold, `max RMSE = 21.69 mm`, `max jerk = 1,726 m/s³`.
- **Biomechanical & joint checks**: `|ToeBase off-axis| > 5.5°`: **`0 / 2,546`** (`max = 5.00°`), `c3d_neural_pure` straight-leg Y-spins (`> 35°/25f`): **`0 / 120`**, `knee_step > 25°`: **`0 / 2,546`**, `spine_yaw > 90°`: **`0 / 2,546`**, `|ForeArm twist| > 1.0°`: **`0 / 2,546`**, `|Clavicle twist| > 36°`: **`0 / 2,546`**, `|Hand twist| > 95.5°` or `Hand swing > 75.5°`: **`0 / 2,546`**, `|Arm twist| > 105°`: **`45 / 2,546`** (after relaxing the upper-arm twist barrier `±95° → ±140°` and promoting curated counter-twist and GEM-X-rescued clips to `c3d_neural_pure`).
- **Contact & foot roll**: foot axial roll `p50 = 10.32° / p95 = 26.09°`, stance foot speed `p50 = 0.0240 / p95 = 0.0998 m/s` (`p95` across clips).

---

## 3. SOMA Identity & Skeleton Offset Verification (`113` Subjects / `2,546` Clips)

Audited across all `2,546` converted `.npz` files and `108` subjects with C3D optical markers:

- **Integrity**: `0` bad shapes, `0` non-zero `identity_coeffs`, `0` out-of-range `scale_params` outside `[0.70, 1.35]`.
- **SOMA vs. Real C3D Bone-Length Ratios** (`108` C3D subjects):
  - **Shin** (`Left/RightShin->Foot` vs. `LKNE-LANK`/`RKNE-RANK`): `p05 = 0.954`, **`median = 0.992`**, `p95 = 1.017`, range `[0.937, 1.051]`
  - **Forearm** (`Left/RightForeArm->Hand` vs. `LELB-wrist`/`RELB-wrist`): `p05 = 0.986`, **`median = 1.039`**, `p95 = 1.077`
  - **Upper arm** (`Left/RightArm->ForeArm` vs. `LSHO-LELB`/`RSHO-RELB`): `p05 = 0.776`, **`median = 0.833`**, `p95 = 0.889` *(reflects the acromion surface offset of `LSHO/RSHO` relative to the internal glenohumeral joint center)*
- **L/R Symmetry & Consistency**: Median L/R `scale_params` asymmetry is `1.3%–3.9%` per segment; `98 / 113` subjects share identical `scale_params` across all clips (the remaining `15` include pure-C3D scale-optimized rescues).

---

## 4. Stage-1 Surgical Repairs & Head-Inverted Clips

### Stage-1 Surgical Repairs Applied

- Pelvis/root flips repaired: **`372`**
- Proximal femur/humerus dual-branch flips repaired: **`4,229`** (straight-knee `|kfl| < 15°` and straight-elbow `|efl| < 15°` gates + exact Vicon knee conjugation; eliminated `8,464` false axial flips on bent limbs)
- Foot 180° dual-branch flips unwrapped: **`110,890`**
- Wrist/forearm 180° flips unwrapped: **`448,034`**
- Joint rotation spikes SLERP-repaired: **`33,314`**
- Head-flipped frames corrected: **`15,659`**

### Head-Inverted Clips Recovered (`9 / 9`)

| Clip ID | Solver Mode | Raw `head · up` | Final `head · up` |
| :--- | :--- | ---: | ---: |
| `24_01` | `c3d_neural_override` | `-0.153` | **`+0.963`** |
| `31_04` | `c3d_neural_override` | `-0.228` | **`+0.877`** |
| `60_06` | `c3d_neural_override` | `-0.815` | **`+0.924`** |
| `60_07` | `c3d_neural_override` | `+0.828` | **`+0.940`** |
| `85_15` | `c3d_neural_override` | `+0.858` | **`+0.931`** |
| `117_15` | `asf_amc_temporal` | `+0.858` | **`+0.909`** |
| `127_32` | `c3d_neural_override` | `-0.783` | **`+0.918`** |
| `138_31` | `c3d_neural_pure` | `-0.423` | **`+0.948`** |
| `143_21` | `c3d_neural_override` | `-0.469` | **`+0.977`** |

---

## 5. Repository Layout

```text
CMU-Mocap-SOMA/
├── README.md                     # Streamlined dataset card & quickstart
├── LICENSE                       # MIT License for pipeline scripts (`scripts/`)
├── DATA_LICENSE.md               # CMU MoCap dataset terms & third-party attributions (SOMA-X, CC BY 4.0)
├── docs/
│   ├── PIPELINE.md               # This document (architecture, metrics, repro, publishing)
│   ├── ARTIFACT_FIXES.md         # Full Before<->After artifact report & root-cause breakdown
│   ├── VISUAL_QA.md              # Comparison videos, WebGL 2 viewer & 14 static QA sheets
│   └── images/                   # Showcase & SOMALayer Before<->After PNGs
├── configs/
│   ├── kimodo_soma_prior.json    # Mirror-symmetric Kimodo-SOMA scapulohumeral rhythm & twist stats
│   └── subject_hips_tilt_deg.json # GEM-X-calibrated rigid Hips sagittal tilt (Subjects 05/26/28/39)
├── requirements.txt
├── .gitignore
├── manifest.json                 # Full 2,548-clip metadata, metrics, duplicates, quality tiers
├── manifest.csv                  # Tabular manifest for fast pandas/HF filtering
├── dataset_summary.json          # Verified corpus-level statistics & worst-20 tables
├── data/train-*-of-00020.parquet # 20 frame-balanced ZSTD motion Parquet shards (HF Hub Viewer)
├── motions/<subject>/<clip>.npz  # 2,546 official NVlabs/SOMA-X .npz files (659.48 MB, HF Hub)
├── viewer_assets/
│   ├── soma_mid_rig.npz          # 618.3 KB 55-bone LOD='mid' rig (18,056v / 36,108f, default)
│   └── soma_low_rig.npz          # 162.4 KB 55-bone LOD='low' rig (4,505v / 9,006f, fallback)
├── qa_sheets/                    # 14 refreshed static 5-frame x 3-panel PNG sheets
├── qa_videos/
│   └── amc_fail_samples/         # 8 AMC-fail vs. CMU-Mocap-SOMA MP4s + highlight reel (HF Hub)
└── scripts/                      # Full standalone conversion, training, QA & viewer pipeline
```

*(Hugging Face Hub dataset repo hosts the refined dataset `motions/**/*.npz`, `data/train-*-of-00020.parquet`, manifests, `configs/`, docs/licenses, `qa_sheets/*.png`, `docs/images/*.png`, and `qa_videos/amc_fail_samples/*.mp4`. Source code, checkpoints, and offline viewer rigs live in the GitHub repo.)*

---

## 6. Reproducing the Full Pipeline

```bash
pip install -r requirements.txt

# 1. Index raw CMU archive (extract Kaggle kmader/cmu-mocap + allc3d_56789 under data/cmu_raw/extracted)
#    Probes C3D headers automatically if outputs/c3d_amc_audit.json is absent.
python scripts/cmu_io.py

# 2. Stage-1 ASF/AMC cleaning + per-subject SOMA scale_params fitting
python scripts/asf_cleaner.py --workers 24

# 3. Download Kimodo-SOMA subset (CC BY 4.0) and fit scapulohumeral shoulder prior
python scripts/prepare_kimodo_soma_prior.py --max-clips 6000

# 4. Build label-agnostic real paired C3D <-> SOMA training store (1,434 clips incl. allc3d_56789, H2 foot aligned)
python scripts/prepare_soma_damo_data.py

# 5. Fine-tune SOMA-Native DAMO v5 (lod="low" barycentric Area+Vicon-41 mix, 1,285 Gold CMU + Kimodo-SOMA)
python scripts/train_soma_damo.py \
  --gold-manifest manifest.json \
  --init-ckpt checkpoints/soma_damo_v4_best.pt \
  --kimodo-cache data/kimodo_soma/kimodo_b23_60fps.npz \
  --kimodo-frac 0.75 --synth-lod low --vicon-region-mix 0.70 \
  --save-name soma_damo_v5_best.pt \
  --bronze-aug --epochs 15 --batch-size 256 --samples-per-epoch 160000 \
  --lr 3e-4 --synth-frac 0.35 --device cuda:0 --workers 6

# 6. Convert all 2,548 clips (multi-GPU on 2x RTX 4090 with OMP_NUM_THREADS=1)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/convert_all_cmu_soma.py \
  --launch-multi-gpu --gpus 0,1 --workers-per-gpu 3 \
  --out-root . --log-dir outputs/batch_logs_v5 \
  --ckpt checkpoints/soma_damo_v5_best.pt

# 7. Full verification, manifest, summary, viewer rig & HF motion Parquet export
OMP_NUM_THREADS=1 python scripts/build_release_manifest.py --release-root . --log-dir outputs/batch_logs_v5 --device cuda:0
OMP_NUM_THREADS=1 python scripts/export_viewer_rig.py --lod mid --out viewer_assets/soma_mid_rig.npz
python scripts/export_hf_parquet.py --release-root . --out-dir data --num-shards 20 --row-group-size 16 --compression-level 3
```

### Publishing to GitHub & Hugging Face Hub

- **GitHub** (code, docs, manifests, QA PNGs, offline viewer rigs): `https://github.com/tensimiku/CMU-Mocap-SOMA`.
- **Hugging Face Hub** (refined dataset, motion Parquet shards, manifests, configs, docs, QA PNGs, and `qa_videos/amc_fail_samples/*.mp4` only — no `scripts/`, `checkpoints/`, `viewer_assets/`, `outputs/`, raw `data/cmu_raw/`, or `*.zip`):

```python
from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(
    repo_id="kakakim/CMU-Mocap-SOMA",
    folder_path=".",
    repo_type="dataset",
    allow_patterns=[
        "README.md", "DATA_LICENSE.md", "LICENSE",
        "manifest.json", "manifest.csv", "dataset_summary.json",
        "configs/**",
        "motions/**/*.npz",
        "data/train-*.parquet",
        "docs/**",
        "qa_sheets/*.png",
        "qa_videos/amc_fail_samples/*.mp4",
    ],
)
```
