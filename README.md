---
license: other
license_name: mit-code-and-cmu-mocap-data
license_link: DATA_LICENSE.md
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

# CMU-Mocap-SOMA: Full CMU MoCap Database Converted to NVlabs/SOMA-X (60 fps)

A standalone, license-clean conversion of the **entire CMU Motion Capture Database** (`2,546 / 2,548` clips across `113` subjects, **`2,386,157` frames / `11.047` hours** at **60 fps**, **`2,395 / 2,548` (`94.0%`) C3D optical coverage**) into official **NVlabs/SOMA-X** `.npz` format (`keep_root=False`, `identity_coeffs=0`, per-subject uniform ASF-fitted bone `scale_params`, including unified L/R-symmetric Subject `144`).

- **GitHub (Code, Docs & Offline 3D Viewer)**: https://github.com/tensimiku/CMU-Mocap-SOMA
- **Hugging Face Hub (Refined Dataset & Sample Videos)**: https://huggingface.co/datasets/kakakim/CMU-Mocap-SOMA

- **Zero AMASS / SMPL-X dependencies** — built solely from open CMU ASF/AMC + optical C3D data and Apache-2.0 **NVlabs/SOMA-X** (with CC BY 4.0 **Kimodo-SOMA** pose prior statistics from `SegerEnd/SprongMotion-100K` for neural training & shoulder rhythm only; zero redistributed SprongMotion clips).
- **Marker-grounded neural recovery (`SOMA-DAMO v5`, `lod="low"` barycentric)** — combines surgical ASF/AMC cleaning with a custom SOMA-native **DAMO (SIGGRAPH 2025)** center-aligned attention transformer (`8.13M` params, `seq_len=7`) fine-tuned on **`1,285` Gold paired CMU C3D ↔ SOMA clips** (with universal H2 foot/toe alignment) **mixed with `4,500` Kimodo-SOMA (`1.62M` frames @ 60 fps) synthetic marker sequences** sampled continuously from **`SOMALayer(lod="low")` (`4,505` verts, `9,006` tris)** via **barycentric area + Vicon-41 region-balanced weighting** (`vicon_region_mix=0.70`), slashing foot/toe rotation errors (`LeftFoot 21.98° → 6.98°`, `RightFoot 21.17° → 6.71°`, `LeftHand 15.85° → 14.38°`, `RightHand 19.62° → 17.69°` on real `TR_SUB(40)` clips vs. `v4`) and cutting corpus C3D RMSE **`p95 25.20 → 22.08 mm`**, **`max 57.33 → 43.72 mm`**.
- **Universal H2 foot alignment, 1-DOF toe hinge & straight-leg Y-spin guard** — verified across all `112 / 112` CMU ASF skeletons (`ltibia/rtibia` universally splayed `±20.0°`, while `lfoot/rfoot` pitch varies `-48.6° .. -3.4°` per subject): applies `a_ltib`/`a_rtib` directly to foot/toe frames (removing the universal `±20°` supinated ankle roll), preserves child toes across 180° ankle unwraps, enforces an exact 1-DOF `ToeBase` X-pitch hinge (`max_toe_offaxis_deg = 5.00°`, **`0` clips `> 5.5°`** vs. `2,140` clips `> 10°` in `v4`), and guards `disambiguate_limbs_from_vicon()` against lateral `RKNE/LKNE` marker offsets (`bend > 25°` + `dot(x_col, pelvis_x) > 0.35`, dropping `c3d_neural_pure` straight-leg Y-spins to **`0`**; `79_78` `59.5° → 1.6°`).
- **Lightly-trimmed pure-C3D rescue (Phase 7 + Phase 7.1 + Curated Pass)** — automatically trims low-visibility volume-exit tails in both paired-promotion (`138_33`, `138_44`) and pure-C3D paths (`138_31`: `57.60 → 8.49 mm`, `117` trailing frames trimmed), and rescues clean Vicon-41 clips where raw ASF/AMC diverges from smooth C3D (`104_26`: `14.52 mm`, `03_02`, `104_23`, `14_10`, `19_04`, `111_02`, `138_01..10`, `90_01`, `90_19`, `28_18`: `30.00 mm` Gold, `88_05`: `46.46 → 28.19 mm` Gold, `13_34`: `30.29 → 25.76 mm` Gold, `126_02`: `31.53 → 21.26 mm` Gold, `26_11`, `28_03`, `28_07`, `29_20`, `88_02`, `104_48`, `111_06`, etc.) or exhibits severe arm-hand counter-twist (`01_14`: **`28.86 mm` Gold**, `RightArm` twist `177.1° → 115.7°`, elbow pole bias fixed via `LSHO/RSHO → Shoulder` & `ELB`-first init) plus curated neutral wrist-swing regularization (`80_30`, `91_50`, `105_50`, `104_48`, `hSw ≤ 0.09°`), with scale optimization and a `0.25 m/f` teleport gate; **`56`** clips promoted to pure C3D, plus static whole-clip pelvis L↔R inversion repair & occluded knee/elbow fallback (`89_03`: `65.00 → 22.30 mm`), cutting corpus max C3D RMSE from **`142.19 → 43.72 mm`** (**`0` unique Bronze clips remain**).
- **Upper-body & proximal-limb hygiene** — elbow/knee-gated stateless anatomical-neutral proximal femur/humerus flip repair (`01_14`, `05_05`, `60_08`, `88_02`, `111_39`), relaxed `±140°` upper-arm twist barrier for palms-up/overhead poses (`80_47`, `105_50`, `28_11`, `124_02`), C3D palm-inversion detection (`111_07`, `126_02`, `126_07`), **lossless SOMA-native `ForeArm → Hand` twist transfer** (`0 / 2,546` clips with `|ForeArm twist| > 1°`), Kimodo-SOMA **scapulohumeral clavicle rhythm** (`0 / 2,546` clips with `|Clavicle twist| > 36°`), and flipped-wrist removal (`0 / 2,546` clips with `|Hand twist| > 95.5°` or `swing > 75.5°`).
- **Pelvis, knee-branch & stance-contact fixes (Phase 6)** — Stage-1 AMC pelvis-flip repair + pre-filter C3D `LFWT ↔ RFWT` swap un-swapping (`05_16`: `27.65 mm`, `60_08`, `122_68`, `83_68`; `0 / 2,546` with `spine_yaw > 90°`), exact dual-branch knee conjugation + paired-Vicon analytical knee-pole-vector IK repair (`55_24`, `111_03`, `111_12`, `111_21`, `111_39`; `0 / 2,546` with `knee_step > 25°`), and leg-only velocity-scaled stance foot-pinning (`14_02`: **`24.20 mm`**, p95 **`0.1535 m/s`**).
- **Biomechanical & multi-actor safeguards** — exact gimbal-free ASF joint-limit barriers and post-RTS safety projection for knees & elbows (`0 / 2,546` severe violations), matched-FPS multi-actor C3D disambiguation (`110 / 110` valid multi-actor clips exact GT match), camera-volume exit occlusion guarding, physical `1.75 m` + paired-AMC `0.35 m` outlier gating, and C3D-header/physics-verified 60 Hz / 120 Hz source-rate handling (incl. **`266`** Subject `60, 61, 62, 74, 79, 80, 84, 87–89` rate corrections from `allc3d_56789`).
- **Built-in anomaly mitigation** — repairs 180° Vicon dual-branch ankle/wrist/proximal-limb flips, Euler wrist winding spins, inverted heads (`24_01`, `31_04`, `60_06`, `127_32`, `138_31`, `143_21`, etc.), leading/trailing dropouts, and high-frequency position jerk.
- **Exact 55-bone offline 3D comparison viewer & video QA** — zero-CDN WebGL 2 viewer for all `2,546` clips ([scripts/compare_viewer.py](scripts/compare_viewer.py)) and side-by-side H.264 MP4 renderer ([scripts/render_compare_video.py](scripts/render_compare_video.py)), upgraded to SOMA's **55-bone `lod="mid"` procedural twist rig** (`18,056` verts / `36,108` faces, 23 body + 32 procedural twist bones, **`618.3 KB`**, **`0.000–0.001 mm` p95** vs. live `SOMALayer(lod='mid')`; `162.4 KB` `soma_low_rig.npz` retained as lightweight fallback).

---

## Corpus Summary

All metrics below are taken directly from [`dataset_summary.json`](dataset_summary.json) after full Phase 7 corpus verification (`missing=0`, `corrupt=0`, `SOMALayer` replay `0/100` failures, `knee_step>25°: 0`, `spine_yaw>90°: 0`).

| Metric | Value |
| :--- | ---: |
| Indexed clips | `2,548` |
| Converted clips (`.npz`) | `2,546` |
| Excluded degenerate clips (`90_10`, `121_10` — 2 frames each) | `2` |
| Subjects (incl. C3D-only Subject `144`) | `113` |
| C3D optical coverage (incl. `allc3d_56789`) | **`2,395 / 2,548` (`94.0%`)** |
| Target frame rate | `60.0 fps` (`266` rates corrected from `allc3d_56789` C3D headers) |
| Total converted frames / duration | `2,386,157` frames / **`11.047` hours** |
| Unique non-duplicate clips / duration | `2,179` clips / **`10.118` hours** (`2,185,415` frames) |
| Tagged duplicate clips (retained, explicitly flagged) | `367` clips across `355` duplicate groups |
| Total compressed `.npz` size (`motions/`) | `659.46 MB` |
| Auto-promoted to lightly-trimmed pure C3D | **`56`** |
| Neural hybrid fallback to `asf_amc_temporal` | `3` (`82_01`, `82_18`, `87_04`) |
| Geometry LBS fallback (global or per-marker, 2-hop kinematic) | `567` |
| Adaptive limb-aware RTS spike guard triggered | `113` |
| `ToeBase` off-axis max / clips `> 5.5°` | **`5.00°`** / **`0 / 2,546`** |
| `c3d_neural_pure` straight-leg Y-spins (`> 35° / 25f`) | **`0 / 111`** |

### Solver Modes

| Solver Mode | Clips | Description |
| :--- | ---: | :--- |
| `c3d_neural_hybrid` | `2,239` | Cleaned ASF/AMC warm start refined with SOMA-DAMO v5 (`lod="low"` barycentric) marker correspondence + pre-filter pelvis swap & knee-pole IK repair + GPU differentiable FK + Huber/IRLS + Kimodo-SOMA clavicle rhythm + 1-DOF toe & biomechanical barriers + leg-only stance lock |
| `asf_amc_temporal` | `189` | Stage-1 H2-aligned, unwrapped/despiked ASF/AMC refined with GPU differentiable FK + limb direction + Kimodo-SOMA clavicle rhythm + temporal jerk & 1-DOF toe/biomechanical barriers |
| `c3d_neural_pure` | `111` | `34` Subject `144` clips + `21` other unmatched `c3d_pure` (`frame_match=False`) + **`56` auto/curated-promoted divergent/counter-twist AMC clips** (lightly trimmed where needed) solved directly from C3D markers with Vicon-41 prior & lateral-knee Y-spin guard |
| `c3d_neural_override` | `7` | Paired head-inverted clips (`24_01`, `31_04`, `60_06`, `60_07`, `85_15`, `127_32`, `143_21`) keeping Stage-1 body/limbs while overriding `Neck1/Neck2/Head` from SOMA-DAMO |
| `excluded` | `2` | `90_10` and `121_10` (`too_short: 2 frames`) |

### Quality Tiers

Every clip is retained and tagged in [`manifest.json`](manifest.json) / [`manifest.csv`](manifest.csv) so downstream training can filter strictly or consume the full archive:

| Tier | Clips | Share | Criteria |
| :--- | ---: | ---: | :--- |
| **`gold`** | **`2,501`** | **`98.2%`** | C3D: `rmse ≤ 30 mm`; AMC-only: `limb_err ≤ 5.0°`; all: `max_ee_av ≤ 950 °/s`, `max_ee_jerk ≤ 3,500 m/s³`, `head_dot_up ≥ 0.0` |
| **`silver`** | `42` | `1.6%` | C3D: `rmse ≤ 60 mm`; AMC-only: `limb_err ≤ 12.0°`; all: `max_ee_jerk ≤ 6,000 m/s³` |
| **`bronze`** | `3` | `0.1%` | Only AMC-only Subject `121` duplicates `121_19`, `121_21`, `121_31` (canonical Subject `90` twins `90_19: 27.35 mm`, `90_21: 25.99 mm`, `90_31: 20.89 mm` are **all Gold**; **`0` unique Bronze clips**) |
| `excluded` | `2` | — | Unconvertible 2-frame clips |

---

## Outlier, End-Effector Rotation, and Jerk Mitigation

### Before → After Corpus Metrics

| Metric | p05 | p25 | p50 (Median) | p75 | p95 | p99 | Max | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **C3D marker RMSE, inlier (mm)** | `6.07` | `8.28` | **`10.55`** | `13.71` | **`22.08`** | **`30.24`** | **`43.72`** | **`11.76`** |
| **C3D marker p95 error, inlier (mm)** | `11.41` | `15.47` | `19.34` | `24.85` | `41.79` | `60.09` | `89.61` | `21.79` |
| **Limb direction error, all AMC-backed (°)** | `1.43` | `3.52` | **`4.08`** | `4.90` | `6.79` | `8.82` | `24.17` | `4.26` |
| **Limb direction error, AMC-only (°)** | `0.83` | `1.13` | **`1.27`** | `2.02` | `7.01` | `12.07` | `13.37` | `2.07` |
| **Raw max EE angular velocity (°/s)** | `362.4` | `807.7` | `1,629.6` | `3,666.9` | `21,447.1` | `21,596.3` | `21,600.0` | `4,217.3` |
| **Final max EE angular velocity (°/s)** | `108.8` | `168.8` | **`243.6`** | `331.9` | **`515.4`** | **`656.2`** | `941.8` | `265.8` |
| **Raw max EE position jerk (m/s³)** | `3,476` | `12,730` | `40,932` | `86,896` | `264,828` | `2,201,819` | `12,291,774` | `121,684` |
| **Final max EE position jerk (m/s³)** | `197` | `449` | **`941`** | `1,647` | **`2,755`** | **`3,385`** | **`4,306`** | **`1,140`** |
| **Final p99.5 EE position jerk (m/s³)** | `120` | `273` | `546` | `1,017` | `1,897` | `2,538` | **`3,701`** | `722` |
| **Subject 144 C3D-only RMSE (mm, n=34)** | `6.14` | `9.59` | **`10.55`** | `11.54` | **`21.44`** | `21.61` | **`21.69`** | **`11.39`** |

Across all `2,546` converted clips (`v4 → v5`, incl. arm-flip, twist-barrier, counter-twist rescue, `LSHO/RSHO`/elbow-init & curated pure-C3D/neutral-wrist pass):
- **`2,501 / 2,546` (`98.2%`)** reach **Gold** tier (**`2,149` unique Gold**, `30` unique Silver, **`0` unique Bronze**); the only `3` Bronze clips are AMC-only Subject `121` duplicates (`121_19`, `121_21`, `121_31`) whose canonical Subject `90` twins are all **Gold**.
- **C3D marker RMSE dropped across every quantile** (`p50 11.08 → 10.55 mm`, `p95 25.20 → 22.08 mm`, `p99 32.93 → 30.24 mm`, `max 57.33 → 43.72 mm`, `mean 12.71 → 11.76 mm`).
- **All `34 / 34` Subject `144` clips** are Gold-tier (`max RMSE = 21.69 mm`, `max jerk = 1,726 m/s³`).
- **Full-corpus hygiene audit**: **`0 / 2,546`** with `|ToeBase off-axis| > 5.5°` (`max = 5.00°`), **`0 / 111`** `c3d_neural_pure` straight-leg Y-spins (`> 35°/25f`), **`0 / 2,546`** with `knee_step > 25°`, **`0 / 2,546`** with `spine_yaw > 90°`, **`0 / 2,546`** with `|ForeArm twist| > 1.0°`, **`0 / 2,546`** with `|Clavicle twist| > 36°`, **`0 / 2,546`** with `|Hand twist| > 95.5°` or `Hand swing > 75.5°`, **`33 / 2,546`** clips with `|Arm twist| > 105°` (after relaxing the upper-arm twist barrier `±95° → ±140°` and promoting curated counter-twist clips `126_02`, `28_03`, `28_07`, `29_20`, `26_11`, `01_14` to `c3d_neural_pure`), foot axial roll `p50 = 10.32° / p95 = 26.09°`, stance foot speed `p50 = 0.0241 / p95 = 0.0999 m/s` (p95 across clips).

### SOMA Identity & Skeleton Offset Verification (`113` Subjects / `2,546` Clips)

Audited across all `2,546` converted `.npz` files and `108` subjects with C3D optical markers:
- **Integrity**: `0` bad shapes, `0` non-zero `identity_coeffs`, `0` out-of-range `scale_params` outside `[0.70, 1.35]`.
- **SOMA vs. Real C3D Bone-Length Ratios** (`108` C3D subjects):
  - **Shin** (`Left/RightShin->Foot` vs. `LKNE-LANK`/`RKNE-RANK`): `p05 = 0.954`, **`median = 0.992`**, `p95 = 1.017`, range `[0.937, 1.051]`
  - **Forearm** (`Left/RightForeArm->Hand` vs. `LELB-wrist`/`RELB-wrist`): `p05 = 0.986`, **`median = 1.039`**, `p95 = 1.077`
  - **Upper arm** (`Left/RightArm->ForeArm` vs. `LSHO-LELB`/`RSHO-RELB`): `p05 = 0.776`, **`median = 0.833`**, `p95 = 0.889` *(reflects the acromion surface offset of `LSHO/RSHO` relative to the internal glenohumeral joint center)*
- **L/R Symmetry & Consistency**: Median L/R `scale_params` asymmetry is `1.3%–3.9%` per segment; `98 / 113` subjects share identical `scale_params` across all clips (the remaining `15` include pure-C3D scale-optimized rescues).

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

### Raw CMU ASF/AMC vs. C3D Neural + Solving Examples

Top row shows the aligned **raw CMU ASF/AMC skeleton** (`cyan`=Left, `coral`=Right, `gold`=Spine/Head) against real **green C3D optical markers**; bottom row shows the solved **NVlabs/SOMA-X** mesh (`SOMALayer(lod='low', apply_correctives=True)`) on the exact same camera viewpoint and markers:

![Raw CMU ASF/AMC vs. C3D Neural + Solving Examples](docs/images/example_amc_vs_c3d_neural.png)

### Before ↔ After Artifact Fixes Documentation

See **[`docs/ARTIFACT_FIXES.md`](docs/ARTIFACT_FIXES.md)** for full root-cause analyses, SOMA 32-bone procedural twist findings, Kimodo-SOMA scapulohumeral prior tables, and all **`14`** rendered `SOMALayer(apply_correctives=True)` showcase & Before↔After sheets:

![v5 Fix: Universal H2 Foot Alignment, 1-DOF ToeBase Hinge & Straight-Leg Y-Spin Guard](docs/images/fix_foot_toe_legspin_v5.png)

![Phase 7: allc3d_56789 & Lightly-Trimmed Pure-C3D Rescue](docs/images/fix_104_26_138_33_pure_c3d.png)

![Acrobatic C3D Rescue: 89_03, 90_01 & 90_19](docs/images/fix_89_03_90_01_90_19_acrobatics.png)

![Pure-C3D Tail-Trim Rescue: 138_31](docs/images/fix_138_31_tail_trim.png)

| Pelvis Swap / Waist Twist (`05_16`) | Knee Dual-Branch & Pole-Vector (`55_24`, `111_03`, `111_12`) | Boxing Foot Sliding (`14_02`) |
| :---: | :---: | :---: |
| ![05_16 Before/After](docs/images/fix_05_16_pelvis_swap.png) | ![Knee Branch Before/After](docs/images/fix_55_24_111_03_111_12_knee_branch.png) | ![14_02 Foot Sliding Before/After](docs/images/fix_14_02_foot_sliding.png) |

| Ballet Leg-Pop (`05_05`) | Flipped Wrists (`61_08`, `80_55`) | Shoulder/Clavicle Rhythm (`144_32`, `144_01`) |
| :---: | :---: | :---: |
| ![05_05 Before/After](docs/images/fix_05_05_leg_pop.png) | ![Wrist Before/After](docs/images/fix_61_08_80_55_wrist_flip.png) | ![Shoulder Before/After](docs/images/fix_144_32_shoulder_clavicle.png) |

---

## Visual QA & Comparison Tools

### 1. Side-by-Side Comparison Videos (`qa_videos/`)

Generated with [`scripts/render_compare_video.py`](scripts/render_compare_video.py) (`CMU Original Skeleton | C3D Real Optical Markers | SOMA-X 3D Mesh`):
- **Raw ASF/AMC-Fail vs. CMU-Mocap-SOMA Rescue Samples (`qa_videos/amc_fail_samples/`, 55-bone `lod="mid"` rig, 30 fps H.264)**:
  - **Highlight reel (`57.30 s`, `1280×540`, `5.48 MB`)**: `qa_videos/amc_fail_samples/amc_fail_vs_soma_reel.mp4`
  - **8 individual clips**:

    | Clip | Motion | Raw ASF/AMC Failure | CMU-Mocap-SOMA Result |
    | :--- | :--- | :--- | :--- |
    | `03_02.mp4` | Walk on uneven terrain | `142.19 mm` divergence from C3D | `c3d_neural_pure` · **`6.84 mm` Gold** |
    | `05_16.mp4` | Ballet (`coupe dessous, jete`) | Pelvis 180° flip | `c3d_neural_hybrid` · **`27.65 mm` Gold** |
    | `89_03.mp4` | Flip & one-hand stand | Broken AMC + static pelvis L↔R swap | `c3d_neural_pure` · **`22.30 mm` Gold** |
    | `90_19.mp4` | Monkey backflip | `131.56 mm` divergence from C3D | `c3d_neural_pure` · **`27.35 mm` Gold** |
    | `104_26.mp4` | Crouch | Legs off `537–611 mm` | `c3d_neural_pure` · **`14.52 mm` Gold** |
    | `138_31.mp4` | Story | Upside-down head (`-0.423`) + exit tail | `c3d_neural_pure` · **`8.49 mm` Gold** |
    | `126_02.mp4` | Back Stroke | `179°` arm-hand counter-twist | `c3d_neural_pure` · **`21.26 mm` Gold** |
    | `01_14.mp4` | Playground monkey bars | Counter-twist & overhead elbow bend | `c3d_neural_pure` · **`28.86 mm` Gold** |

- **General showcase reel (`101.6 s`, `1280×500`, H.264 30 fps)**: `qa_videos/cmu_soma_showcase.mp4`
- **4×3 synchronized mosaic (`10.0 s`, `1280×720`, H.264 30 fps)**: `qa_videos/cmu_soma_grid.mp4`
- **12 individual showcase clips**: `02_01`, `18_08`, `126_01`, `24_01`, `127_32`, `143_21`, `144_01`, `144_05`, `138_54`, `117_05`, `69_35`, `60_06`.

Render videos for any clip, subset, or the full dataset (CPU-parallel, zero CUDA required):

```bash
# Curated 12-clip showcase + reel + 4x3 mosaic
python scripts/render_compare_video.py --root . --showcase --workers 12 --fps 30

# Specific clips at full 60 fps
python scripts/render_compare_video.py --root . --clips 02_01 24_01 144_01 --fps 60

# Inspect lowest-tier clips or all 2,546 clips
python scripts/render_compare_video.py --root . --tier bronze --workers 8
python scripts/render_compare_video.py --root . --all --workers 16 --fps 30
```

### 2. Interactive Offline WebGL 2 3D Comparison Viewer

Inspect **all `2,546` converted motions** interactively in your browser with **zero CDN / zero CUDA / zero `py-soma-x` dependencies** (uses the bundled `618.3 KB` `lod="mid"` [`viewer_assets/soma_mid_rig.npz`](viewer_assets/soma_mid_rig.npz), `18,056` verts / `36,108` faces — the highest LOD provided by `NVlabs/SOMA-X`; falls back to `162.4 KB` [`viewer_assets/soma_low_rig.npz`](viewer_assets/soma_low_rig.npz) if absent or selected via `--rig`):

```bash
python scripts/compare_viewer.py --root . --port 8765 --open
# Optional: point directly to raw CMU ASF/AMC and C3D folders
python scripts/compare_viewer.py --root . \
  --cmu-asf-dir /path/to/cmu/subjects \
  --cmu-c3d-dir /path/to/cmu/c3d \
  --port 8765 --open
```

Features: Side-by-Side and semi-transparent **Overlay (`O`)** modes, live CMU original skeleton (`cyan`=Left, `coral`=Right, `green`=`+Y` head up, `yellow`=`+Z` head forward), optional C3D markers, SOMA-X bones & trail, search + filter chips (`Gold`/`Silver`/`Bronze`, `C3D Hybrid`, `Head Fix`, `C3D Pure/144`, `AMC-Only`, `Duplicates`), sorting by RMSE/limb error/jerk/angular velocity/duration, orbit/pan/zoom camera presets (`1`–`5`), playback speed (`0.25x`–`2x`), frame step (`←`/`→`), and clip navigation (`[`/`]`).

### 3. Curated Static QA Sheets (`qa_sheets/`)

| Normal Walk (`02_01`) | Head-Flip Recovery (`24_01`) | Prone Swimming (`126_01`) |
| :---: | :---: | :---: |
| ![02_01](qa_sheets/qa_02_01.png) | ![24_01](qa_sheets/qa_24_01.png) | ![126_01](qa_sheets/qa_126_01.png) |

| Head-Flip Recovery 60 Hz (`143_21`) | C3D-Only Handstand (`144_01`) | C3D-Only Kick (`144_05`) |
| :---: | :---: | :---: |
| ![143_21](qa_sheets/qa_143_21.png) | ![144_01](qa_sheets/qa_144_01.png) | ![144_05](qa_sheets/qa_144_05.png) |

| Blank-Trimmed Pure C3D (`138_54`) | Handstand/Cartwheel (`117_05`) | Ankle 180° Unwrap (`69_35`) |
| :---: | :---: | :---: |
| ![138_54](qa_sheets/qa_138_54.png) | ![117_05](qa_sheets/qa_117_05.png) | ![69_35](qa_sheets/qa_69_35.png) |

---

## Pipeline Architecture

```
Raw CMU (ASF/AMC + C3D, Kaggle kmader/cmu-mocap)
  ├─ 1. Audit & Index (scripts/cmu_io.py)
  │     • Lenient C3D parser (fixes Vicon analog_rate header assertion), Rx(-90°) -> Y-up meters
  │     • Real skin marker extraction & matched-FPS 2D Kabsch + velocity-corr multi-actor matching (110/110 exact GT)
  │     • C3D/physics/duplicate-verified 60 Hz / 120 Hz source rate table + SHA-1 duplicate cluster tagging
  ├─ 2. Stage-1 ASF/AMC Surgical Cleaner (scripts/asf_cleaner.py)
  │     • Leading/trailing zero-frame dropout trim & mid-clip teleport repair
  │     • Swing-twist 180° dual-branch unwrap (ankles, wrists) + burst SLERP + tanh anatomical clamps
  │     • Chord-guided Neck1/Neck2/Head + per-subject uniform 12-segment ASF -> SOMA scale_params fitting
  ├─ 3. SOMA-Native DAMO v5 Neural Marker Solver (scripts/soma_damo_model.py, train_soma_damo.py)
  │     • Center-Aligned Multi-Head Attention Transformer (8,125,647 params, seq_len=7, +1 outlier class)
  │     • lod="low" (4,505 verts / 9,006 tris) barycentric Area + Vicon-41 region-balanced synthetic sampling
  │     • 1,285 Gold H2-cleaned CMU C3D clips + 4,500 Kimodo-SOMA (1.62M frames) + bronze-aug
  └─ 4. GPU Differentiable SOMA-X Hybrid Optimizer & RTS Polish (scripts/soma_hybrid_solver.py)
        • 2-hop kinematic-neighbor LBS + geometry LBS fallback + camera-volume exit guard + C3D palm-inversion detector
        • Case-0 static & dynamic pelvis L↔R swap repair + knee-pole-vector IK + occluded knee/elbow fallback
        • Lateral-knee Y-spin guard (bend > 25° & dot(x_col, pelvis_x) > 0.35; 0 pure-C3D straight-leg Y-spins)
        • Lossless SOMA-native ForeArm->Hand twist transfer + Kimodo-SOMA clavicle prior + 1-DOF ToeBase hinge
        • Stateless proximal femur/humerus flip repair + physical (1.75 m) & paired-AMC (0.35 m) outlier gating + Huber/IRLS
        • Exact gimbal-free ASF joint-limit barriers + mild/full limb-aware RTS guard + leg-only stance lock
        • Lightly-trimmed pure-C3D rescue (56 promoted + pure-C3D tail trim + curated neutral wrist swing)
        • 55-bone procedural twist offline viewer rig (scripts/soma_skin_rig.py, export_viewer_rig.py; 0.001 mm p95 vs SOMALayer)
```

---

## Repository Layout & `.npz` Format

```text
cmu_soma/
├── README.md
├── LICENSE                       # MIT License for pipeline scripts (`scripts/`)
├── DATA_LICENSE.md               # CMU MoCap dataset terms & third-party attributions (SOMA-X, CC BY 4.0)
├── docs/
│   ├── ARTIFACT_FIXES.md         # Full Before<->After artifact report & root-cause breakdown
│   └── images/                   # 14 rendered showcase & SOMALayer Before<->After PNGs
├── configs/
│   └── kimodo_soma_prior.json    # Mirror-symmetric Kimodo-SOMA scapulohumeral rhythm & twist stats
├── requirements.txt
├── .gitignore
├── manifest.json                 # Full 2,548-clip metadata, metrics, duplicates, quality tiers
├── manifest.csv                  # Tabular manifest for fast pandas/HF filtering
├── dataset_summary.json          # Verified corpus-level statistics & worst-20 tables
├── motions/<subject>/<clip>.npz  # 2,546 official NVlabs/SOMA-X .npz files (659.45 MB, HF Hub)
├── viewer_assets/
│   ├── soma_mid_rig.npz          # 618.3 KB 55-bone LOD='mid' rig (18,056v / 36,108f, default)
│   └── soma_low_rig.npz          # 162.4 KB 55-bone LOD='low' rig (4,505v / 9,006f, fallback)
├── checkpoints/
│   ├── soma_damo_best.pt         # Initial SOMA-Native DAMO v1 weights (32 MB, HF Hub)
│   ├── soma_damo_history.json
│   ├── soma_damo_v2_best.pt      # Gold+bronze-aug SOMA-Native DAMO v2 weights (32 MB, HF Hub)
│   ├── soma_damo_v3_best.pt      # Gold CMU + Kimodo-SOMA SOMA-Native DAMO v3 weights (32 MB, HF Hub)
│   ├── soma_damo_v3_best_history.json
│   ├── soma_damo_v4_best.pt      # allc3d_56789 Gold + Kimodo-SOMA DAMO v4 weights (32 MB, HF Hub)
│   ├── soma_damo_v4_best_history.json
│   ├── soma_damo_v5_best.pt      # Final lod="low" barycentric H2 + Kimodo-SOMA DAMO v5 weights (32 MB, HF Hub)
│   └── soma_damo_v5_best_history.json
├── qa_sheets/                    # 14 curated static comparison PNG sheets
├── qa_videos/                    # Showcase MP4s + highlight reel + 4x3 mosaic (55-bone rig, HF Hub)
└── scripts/                      # Full standalone conversion, training, QA & viewer pipeline
```

### `.npz` Keys (Official NVlabs/SOMA-X `keep_root=False`)

| Key | Shape / Dtype | Description |
| :--- | :--- | :--- |
| `poses` | `(T, 77, 3)` `float32` | T-pose-relative local axis-angle rotations (Root stripped) |
| `transl` | `(T, 3)` `float32` | Root (`Hips`) world translation in meters (Y-up, `+Z` initial facing) |
| `identity_coeffs` | `(1, 128)` `float32` | Neutral SOMA identity (`0`) |
| `scale_params` | `(1, 60)` `float32` | Per-subject ASF-fitted bone length ratios (jointly optimized for Subject `144`) |
| `joint_orient` | `(77, 3, 3)` `float32` | Canonical T-pose joint orientations |
| `joint_names` | `(77,)` `str` | Official SOMA public joint names (excluding `Root`) |
| `fps`, `source_fps` | scalar `float32` | `60.0` target FPS and original source rate (`60.0` or `120.0`) |
| `clip_id`, `subject_id`, `solver_mode` | scalar `str` | Provenance metadata |
| `is_duplicate`, `duplicate_group_id`, `canonical_clip_id` | scalar `bool`/`str` | Exact duplicate cluster tags |

*(Standard NVlabs/SOMA-X metadata keys `absolute_pose`, `identity_model_type`, `keep_root`, `rotation_repr`, and `unit` are also stored automatically by `save_soma_npz`.)*

---

## Quickstart: Loading & Filtering in Python

```python
import csv
import torch
from soma import SOMALayer
from soma.io import load_soma_npz

# 1. Filter manifest for unique gold-tier motions
with open("manifest.csv", newline="", encoding="utf-8") as f:
    clips = [
        r for r in csv.DictReader(f)
        if r["status"] == "ok"
        and r["quality_tier"] == "gold"
        and r["is_duplicate"] == "False"
    ]
print(f"Selected {len(clips)} unique gold-tier clips")

# 2. Load and replay with official NVlabs/SOMA-X SOMALayer
motion = load_soma_npz(clips[0]["npz_path"])
layer = SOMALayer(identity_model_type="soma", device="cuda", lod="xlo")
with torch.no_grad():
    layer.prepare_identity(
        torch.from_numpy(motion.identity_coeffs).cuda(),
        torch.from_numpy(motion.scale_params).cuda(),
    )
    out = layer.pose(
        poses=torch.from_numpy(motion.poses).cuda(),
        transl=torch.from_numpy(motion.transl).cuda(),
    )
verts = out["vertices"]  # (T, V, 3) meters, Y-up
```

---

## Reproducing the Full Pipeline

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

# 7. Full verification, manifest, summary & 55-bone procedural-twist viewer rig export
OMP_NUM_THREADS=1 python scripts/build_release_manifest.py --release-root . --log-dir outputs/batch_logs_v5 --device cuda:0
OMP_NUM_THREADS=1 python scripts/export_viewer_rig.py --lod mid --out viewer_assets/soma_mid_rig.npz
```

### Publishing to GitHub & Hugging Face Hub

- **GitHub** (tracked by `.gitignore`): `README.md`, `LICENSE`, `DATA_LICENSE.md`, `docs/`, `configs/kimodo_soma_prior.json`, `requirements.txt`, `.gitignore`, `scripts/`, `manifest.json`, `manifest.csv`, `dataset_summary.json`, `qa_sheets/`, `viewer_assets/` (`soma_mid_rig.npz`, `soma_low_rig.npz`), `checkpoints/*_history.json`.
- **Hugging Face Hub** (dataset repo hosting large binaries; note `huggingface-cli upload` ignores `.gitignore`, so always pass explicit `--exclude` flags!):

```bash
pip install huggingface-hub
huggingface-cli upload kakakim/CMU-Mocap-SOMA . . --repo-type dataset \
  --exclude "data/*" "*.zip" "outputs/*" "release/*" ".git/*" "**/__pycache__/*" \
            "*.tmp" "*.tmp.*" "checkpoints/soma_damo_best.pt" \
            "checkpoints/soma_damo_v2_best.pt" "checkpoints/soma_damo_v3_best.pt" \
            "checkpoints/soma_damo_v4_best.pt"
```

---

## License & Citations

- **Pipeline code (`scripts/`)**: **MIT License** — see [`LICENSE`](LICENSE).
- **Converted motion dataset (`motions/`, manifests, summary)**: Derived from the [CMU Graphics Lab Motion Capture Database](http://mocap.cs.cmu.edu/). Consistent with CMU MoCap terms, it may be used for **both commercial and non-commercial / research purposes** with attribution (do not resell the raw database itself) — see [`DATA_LICENSE.md`](DATA_LICENSE.md).
- **Target body model**: [NVlabs/SOMA-X](https://github.com/NVlabs/SOMA-X) (Apache-2.0).
- **Shoulder prior & neural training stream (CC BY 4.0)**: A subset (`4,500` clips) of [`SegerEnd/SprongMotion-100K`](https://huggingface.co/datasets/SegerEnd/SprongMotion-100K) by **Seger Endendijk (`segerend.nl`)** (generated with `nvidia/Kimodo-SOMA-RP-v1.1`, licensed under **CC BY 4.0**) was used **solely** to fit the mirror-symmetric scapulohumeral shoulder statistics in [`configs/kimodo_soma_prior.json`](configs/kimodo_soma_prior.json) and supply synthetic marker trajectories during `SomaDamo v3 / v4 / v5` training. **No SprongMotion clips are redistributed** inside `CMU-Mocap-SOMA` `motions/`.
- **Neural marker solver architecture**: Inspired by **DAMO** (SIGGRAPH 2025, `CritBear/damo`) — re-implemented natively for SOMA Body-23 with zero AMASS/SMPL-X assets.

```bibtex
@misc{cmu_mocap,
  author       = {{Carnegie Mellon University Graphics Lab}},
  title        = {CMU Graphics Lab Motion Capture Database},
  howpublished = {\url{http://mocap.cs.cmu.edu/}},
}
```
