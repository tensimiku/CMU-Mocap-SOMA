# CMU-Mocap-SOMA Artifact Fixes & Before/After Visual Verification

[← Back to README](../README.md) · [Pipeline & Metrics](PIPELINE.md) · [Visual QA & Viewer](VISUAL_QA.md)

This document records every major conversion artifact class identified and resolved across **Phase 4** (multi-actor C3D, 60/120 Hz physics FPS, biomechanical hinge barriers, Gold+Bronze-aug `SomaDamo v2`), **Phase 5** (proximal limb flips, SOMA-native procedural twist handling, palm inversions, Kimodo-SOMA scapulohumeral shoulder/clavicle rhythm, `SomaDamo v3`, and 55-bone offline viewer skinning), **Phase 6** (C3D pelvis marker L↔R swaps & AMC root flips, Vicon dual-branch knee conjugation & paired knee-pole-vector IK repair, and leg-only velocity-scaled stance foot-pinning), **Phase 7** (`allc3d_56789.zip` integration -> **`2,395 / 2,548 (94.0%)`** C3D coverage, `266` C3D-header FPS corrections, `SomaDamo v4`, and lightly-trimmed pure-C3D auto-promotion), and **v5 / Phase 8** (universal H2 foot/toe alignment verified across all 112 ASF skeletons, exact 1-DOF `ToeBase` hinge, lateral-knee straight-leg Y-spin guard, and `lod="low"` barycentric Area+Vicon-41 **`SomaDamo v5`**).

All Before/After motion sheets below were rendered using the real **NVlabs/SOMA-X `SOMALayer(lod='low', apply_correctives=True)`** on identical camera viewpoints, comparing genuinely archived prior-phase `.npz` outputs (`BEFORE`) against the updated `.npz` outputs (`AFTER`), with aligned real C3D optical markers overlaid in green.

---

## Corpus-Level Improvement Summary (Phase 4 -> Phase 5 -> Phase 6 -> Phase 7 -> **v5 Final**)

| Metric | Phase 4 | Phase 5 | Phase 6 | Phase 7 (`v4`) | **v5 (Final)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **C3D coverage** | `1,630` (`64.0%`) | `1,630` (`64.0%`) | `1,630` (`64.0%`) | `2,395` (`94.0%`) | **`2,395 / 2,548` (`94.0%`)** |
| **Neural checkpoint** | `v2` | `v3` | `v3` | `v4` (`xlo` uni) | **`v5`** (`low` barycentric) |
| **Gold quality tier** | `2,335` (`91.7%`) | `2,387` (`93.8%`) | `2,426` (`95.3%`) | `2,494` (`98.0%`) | **`2,502` (`98.3%`)** |
| **Silver quality tier** | `189` (`7.4%`) | `137` (`5.4%`) | `108` (`4.2%`) | `50` (`2.0%`) | **`41` (`1.6%`)** |
| **Bronze quality tier** | `22` (`0.9%`) | `22` (`0.9%`) | `12` (`0.5%`) | `2` (`0.1%`) | **`3` (`0.1%`, 0 unique)** |
| **Auto-promoted -> Pure C3D** | — | — | — | `40` | **`65`** |
| **Fallback to `asf_amc_temporal`** | — | `8` | `1` | `4` | **`3`** (`82_01/18, 87_04`) |
| **C3D marker RMSE, inlier p50 (mm)** | `15.88` | `11.34` | `11.24` | `11.08` | **`10.55`** |
| **C3D marker RMSE, inlier p95 (mm)** | `36.23` | `32.27` | `28.45` | `25.20` | **`21.89`** |
| **C3D marker RMSE, inlier p99 (mm)** | — | `56.34` | `49.43` | `32.93` | **`30.09`** |
| **C3D marker RMSE, inlier max (mm)** | — | `144.75` | `142.19` | `57.33` | **`43.72`** |
| **C3D marker RMSE, inlier mean (mm)** | `18.29` | `14.44` | `13.72` | `12.71` | **`11.74`** |
| **Max EE position jerk (m/s^3)** | — | `387,112` | `5,154` | `5,154` | **`4,306`** (`p99 3,379`) |
| **EE ang vel p95 / max (deg/s)** | — | `537.3 / 1,026.3` | `554.0 / 869.6` | `515.3 / 869.8` | **`516.1 / 941.8`** |
| **Clips with knee step `> 25 deg`** | — | `2` | `0 / 2,546` | `0 / 2,546` | **`0 / 2,546`** |
| **Clips with spine yaw `> 90 deg`** | — | `2` | `0 / 2,546` | `0 / 2,546` | **`0 / 2,546`** |
| **Subject `144` C3D-only max RMSE (mm, n=34)** | `29.91` | `22.85` | `22.85` | `22.85` | **`21.69`** (`34/34` Gold) |
| **Clips with `\|ToeBase off-axis\| > 5.5 deg`** | — | — | — | `2,140` (`>10 deg`) | **`0 / 2,546` (max `5.00 deg`)** |
| **Pure-C3D straight-leg Y-spins (`>35 deg/25f`)** | — | — | — | `3` | **`0 / 111`** |
| **Clips with `\|ForeArm twist\| > 1.0 deg`** | `398` (max `81.2 deg`) | `0 / 2,546` | `0 / 2,546` | `0 / 2,546` | **`0 / 2,546`** |
| **Clips with `\|Clavicle twist\| > 36 deg`** | `8` (max `90.7 deg`) | `0 / 2,546` | `0 / 2,546` | `0 / 2,546` | **`0 / 2,546`** |
| **Clips with `\|Arm twist\| > 105 deg`** | `206` (max `180.0 deg`) | `3 / 2,546` | `6 / 2,546` | `6 / 2,546` | **`33 / 2,546`*** |
| **Clips with `\|Hand twist\| > 95.5 deg`** | `268` (max `178.0 deg`) | `0 / 2,546` | `0 / 2,546` | `0 / 2,546` | **`0 / 2,546`** |
| **Clips with `Hand swing > 75.5 deg`** | `176` (max `141.6 deg`) | `0 / 2,546` | `0 / 2,546` | `0 / 2,546` | **`0 / 2,546`** |
| **Severe knee/elbow violations (`<-10 deg` / `>15 deg`)** | `0 / 2,546` | `0 / 2,546` | `0 / 2,546` | `0 / 2,546` | **`0 / 2,546`** |

*\*Upper-arm twist barrier relaxed `±95° -> ±140°` (weight `4.0 -> 1.5`) so legitimate overhead/behind-head/palms-up external rotation relative to SOMA's palms-down T-pose matches real C3D (`01_14`, `80_47`, `105_50`, `28_11`, `124_02`).*

### Raw CMU ASF/AMC vs. C3D + Neural Solving Showcase

![Raw CMU ASF/AMC vs. C3D Neural + Solving Examples](images/example_amc_vs_c3d_neural.png)

---

## 1. Leg-Popping from Raw AMC Dual-Branch Femur Flips (`05_05`)

- **Root Cause**: Raw CMU AMC contains `>120 deg` Vicon dual-branch flips on `lfemur`/`rfemur`/`lhumerus`/`rhumerus` across 80 clips (11 flips in `05_05` at `f60=160..190` while real C3D markers are completely smooth). Phase 4 only unwrapped ankles/wrists, so broken AMC `R_init` sat `0.54-0.78 m` from C3D, causing Phase 4's `amc_far (d_amc > 0.35 m)` gate to **delete the clean C3D right-leg markers** and anchor the leg to the broken spin.
- **Fix**:
  1. Stage-1 `repair_proximal_limb_flips()` (`scripts/asf_cleaner.py`) performs stateless anatomical-neutral `180 deg` axial unwrap (preventing cross-frame `+-180 deg` latching) and groups jump bursts up to `1.6 s` (`sep=0.25 s`) for geodesic SLERP while preserving child local rotations. Outputs `limb_glitch_mask (T, 4)`.
  2. `soma_hybrid_solver.py` keeps the SLERP-repaired `R_init`, drops `prior_w_tj` to `0.02` on `limb_glitch_mask`, gates `amc_far` with `SomaDamo v3` agreement on glitched frames, and boosts clean C3D markers near the repaired skeleton (`conf >= 0.85`).
- **Result (`05_05`)**: Kick-window `RANK` error **`483.8 -> 130.6 mm`**, overall RMSE **`63.4 -> 42.5 mm`**, peak jerk **`10,224 -> 1,275 m/s^3` (`8.0x` lower)**, tier `BRONZE -> SILVER`.

![CMU 05_05 Leg-Pop Fix](images/fix_05_05_leg_pop.png)

---

## 2. AMC-Only Proximal Limb-Flip & Jerk Spikes (`60_08`, `88_02`)

- **Root Cause**: Even without C3D markers, raw AMC dual-branch femur flips and rapid triple-burst discontinuities (`60_08`, `88_02`, `111_39`, etc.) injected extreme single-frame leg snaps and jerk spikes (`11,427` / `6,549 m/s^3`).
- **Fix**: Stateless axial unwrap + `sep=0.25 s` burst grouping inside `repair_proximal_limb_flips()` plus relaxed `rot_w=0.15` on `limb_glitch_mask` inside `solve_asf_amc_temporal()`.
- **Result**: `60_08` peak jerk **`11,427 -> 2,458 m/s^3` (`4.6x` lower)**, max `RightLeg` step **`39.5 -> 6.4 deg`**; `88_02` peak jerk **`6,549 -> 5,708 m/s^3`**, max `RightLeg` step **`7.9 deg`**.

![AMC-Only Limb-Flip Fixes: 60_08 & 88_02](images/fix_60_08_88_02_amc_pop.png)

---

## 3. Flipped / Hyper-Bent Wrists (`61_08`, `80_55`, `62_25`)

- **Root Cause**: Permanent `+-180 deg` branch inversions and unconstrained wrist swings left `268` clips with `|Hand twist| > 100 deg` (up to `178.0 deg`) and `176` clips with `Hand swing > 75 deg` (up to `141.6 deg`).
- **Fix**: Stage-1 whole-clip median `180 deg` unwrapping + individual frame unwrapping + `hand_glitch_mask` flagging; continuous temporal `np.unwrap` + median centering + anatomical barrier & post-RTS projection (`|tw| <= 95 deg`, `swing <= 75 deg`).
- **Result**: `0 / 2,546` clips exceed `|Hand twist| > 95.5 deg` or `Hand swing > 75.5 deg` (`61_08`: `176.9/131.8 -> 87.7/69.4 deg`; `80_55`: `170.8/138.8 -> 77.3/70.1 deg`).

![Flipped Wrist Fix: 61_08 & 80_55](images/fix_61_08_80_55_wrist_flip.png)

---

## 4. C3D Palm Inversions & SOMA-Native Lossless `ForeArm -> Hand` Twist Transfer (`111_07`, `126_07`)

- **Critical SOMA-X Procedural Rig Finding** (verified directly on `SOMALayer.procedural_transforms`):
  - `Left/RightForeArmTwist1..4` are driven **100% by `Left/RightHand` twist** (weights `+0.05, +0.333, +0.667, +0.950`).
  - `Left/RightForeArm` twist drives **`Left/RightArmTwist1..4`** (bicep/elbow crease). Placing `+90 deg` twist on `LeftForeArm` causes `2.96x` elbow mesh distortion under `SOMALayer(apply_correctives=True)`, whereas `+90 deg` on `LeftHand` with `0 deg` on `LeftForeArm` produces smooth `0.79-1.22x` edge ratios!
- **Fix**:
  1. **Lossless Algebraic Transfer (`redistribute_forearm_to_hand_twist_np`)** run **after** elbow hinge projection: `R_fa_new = R_fa @ R_a(-tw_fa)`, `R_hd_new = R_a(+tw_fa) @ R_hd` (`a = [+-1, 0, 0]`). Preserves elbow hinge and wrist 3D position to **`0.00015 mm`** (`0.14 deg` hand delta) while driving **`ForeArm` twist to `0.00 deg` across all 2,546 clips**.
  2. **C3D Palm Inversion Detector**: empirically validated on 22 clips (`02_01, 05_05, 126_01, 144_01 = 0%` false positives; `111_07 L = 80%`, `126_02 L = 61%`, `126_07 L = 67%`). Flags `(LWRA-LWRB).(+LeftHand_Y) < -0.25` and `(RWRA-RWRB).(-RightHand_Y) < -0.25` into `hand_glitch_mask` so `SomaDamo v3` + C3D wrist markers flip the palm right-side up.
- **Result**: `0 / 2,546` clips have `|ForeArm twist| > 1.0 deg` (`max = 0.01 deg`). On `126_07`, peak jerk dropped to `1,228 m/s^3` with clean C3D alignment.

![Palm Inversion & ForeArm->Hand Twist Transfer: 111_07 & 126_07](images/fix_111_07_126_07_palm_forearm.png)

---

## 5. Shoulder / Clavicle Rhythm via Kimodo-SOMA (`SprongMotion-100K`) & `SomaDamo v3`

- **Root Cause**:
  - CMU ASF barely animates `lclavicle`/`rclavicle`, freezing SOMA's `LeftShoulder`/`RightShoulder` (`median max_swing = 3.30 deg` across the Phase 4 corpus) while pushing `100%` of arm elevation and extreme twist onto `LeftArm`/`RightArm` (`206` clips `>105 deg`).
  - Conversely, pure-C3D Subject `144` had zero clavicle barrier, causing `LeftShoulder`/`RightShoulder` to spin up to **`+90.7 deg`** (`144_32`).
- **Fix (`configs/kimodo_soma_prior.json` + `SomaDamo v3`)**:
  - Sampled **`4,500` clips / `1,619,604` frames (60 fps SLERP-upsampled)** from **`SegerEnd/SprongMotion-100K`** (CC BY 4.0, generated by `nvidia/Kimodo-SOMA-RP-v1.1`).
  - Fitted an exact L/R mirror-symmetric **scapulohumeral rhythm** model (`rv_sh ~ [1, arm_dir_y, arm_dir_z, relu(arm_dir_y)]`), reducing `SOMALayer(apply_correctives=True)` overhead armpit edge crush **`2.05x`** (`min edge ratio 0.174 -> 0.356`). Added soft clavicle twist/swing barriers (`tw_rest = +-14.2 deg`, `+-20 deg`, `sw <= 38 deg`, post-RTS `[-10, +35] deg` / `sw <= 40 deg`).
  - Fine-tuned **`SomaDamo v3`** (`checkpoints/soma_damo_v3_best.pt`, Ep 20) mixing Gold CMU real paired clips (`65%`) with on-GPU synthetic SOMA surface markers from Kimodo-SOMA (`35%` stream, `80%` Kimodo / `20%` CMU) + bronze-failure augmentations. Strictly beat `v2` across **all 8 validation metrics**:
    - `clean`: `j_acc 79.34% -> 79.67%`, `out_f1 0.651 -> 0.686`, `pose 9.86 -> 9.68 deg`, `mpjpe 32.3 -> 31.43 mm`
    - `bronze`: `j_acc 79.19% -> 79.41%`, `out_f1 0.760 -> 0.773`, `pose 10.89 -> 10.59 deg`, `mpjpe 41.2 -> 38.5 mm`
- **Result**: `144_32` clavicle twist **`90.7 -> 15.94 deg`**, RMSE **`28.78 -> 21.88 mm`**, jerk **`2,412 -> 404 m/s^3`**. `144_01` RMSE **`28.52 -> 22.85 mm`**, jerk **`3,478 -> 1,039 m/s^3`**, `ForeArm` twist **`75.4 -> 0.00 deg`**. Corpus-wide Subject `144` max RMSE dropped **`29.91 -> 22.85 mm`** (`34/34 Gold`).

![Shoulder / Clavicle Kimodo-SOMA Fix: 144_32 & 144_01](images/fix_144_32_shoulder_clavicle.png)

---

## 6. Offline Viewer 55-Bone Procedural Twist Rig Upgrade

- **Root Cause**: The earlier 23-bone folded `viewer_assets/soma_low_rig.npz` dropped all 32 internal SOMA procedural twist joints (`16.14%` of all vertex skin weights!), creating severe **fake** wrist and shoulder candy-wrapper collapse (`min edge ratio 0.114-0.175`) in WebGL 2 and MP4 renders even when the `.npz` poses were anatomically clean.
- **Fix**: Implemented zero-CUDA pure-NumPy `scripts/soma_skin_rig.py` matching SOMA's `aligned_x_swing_twist` evaluation and upgraded `scripts/export_viewer_rig.py` using exact A-pose bind-space Delta folding (`110 -> 55` bones: 23 body + 32 procedural twist bones, **`162.4 KB`**).
- **Verified Accuracy vs. live `SOMALayer(apply_correctives=False)`**:
  - `random_unscaled / scaled`: **`mean = 0.007 mm`, `p95 = 0.001 mm`, `max = 1.927 mm`**
  - `wrist_90deg` / `arm_twist_150deg`: **`mean = 0.001 mm`, `p95 = 0.001 mm`, `max = 0.504 mm`**

![23-Bone vs. 55-Bone Procedural Twist Viewer Rig](images/fix_viewer_procedural_twists.png)

---

## 7. Pelvis L<->R Marker Swap & Waist Twist Flip (`05_16`, `60_08`, `122_68`, `83_68`)

- **Root Cause**: During ballet jump landing (`05_16`, `f60=233..262`), C3D front waist markers `LFWT <-> RFWT` swapped 180 deg while raw AMC `root` rotated ~125 deg backwards relative to `thorax`. Because `filter_c3d_outliers_kinematic()` ran first, the `0.255 m` `LFWT` jump was masked as a teleport, leaving the pelvis twisted `122.2 deg` backwards (making the landing foot look swapped). Similar AMC root flips or single-marker collisions affected `60_08`, `122_68` (`RBWT`), and `83_68` (`450` pelvis-flip frames across `23` clips).
- **Fix**:
  1. Stage-1 `repair_pelvis_flips()` (`scripts/asf_cleaner.py`) detects sudden `root` jumps while `thorax` stays stable, SLERPs mid-clip bursts or anchors boundaries to `thorax @ R_off`, redistributes `lowerback`/`upperback`, and flags `pelvis_glitch_mask`.
  2. `repair_c3d_pelvis_marker_swaps()` (`scripts/soma_hybrid_solver.py`) runs **before** the kinematic teleport gate, un-swapping symmetric `LFWT <-> RFWT` inversions and masking single-marker collisions (`122_68`).
- **Result**: `05_16` **`BRONZE -> GOLD`**, RMSE **`84.54 -> 28.76 mm`**, spine yaw **`122.2 -> 35.5 deg`**, jerk **`2,543 -> 2,375 m/s^3`**, `f=256` right-foot landing aligns directly onto C3D `RANK` (`R_y = 0.153 m`, `d_RANK = 0.153 m`). Also fixed `60_08` (jerk `2,458 -> 1,950`), `122_68` (`GOLD`, RMSE `6.88 mm`), `83_68` (`GOLD`, limb `1.08 deg`). Corpus-wide: **`0 / 2,546`** clips with `spine_yaw > 90 deg`.

![CMU 05_16 Pelvis Swap & Waist Twist Fix](images/fix_05_16_pelvis_swap.png)

---

## 8. Dual-Branch Knee & Pole-Vector Flips (`55_24`, `111_03`, `111_12`, `111_21`, `111_39`)

- **Root Cause**: Two distinct Vicon leg-branch artifacts hit deep flexion, M-sit, and lay-down clips:
  1. **180 deg dual-branch knee flip** (`55_24`, `111_03`, `111_12`, etc.): `kfl < -55 deg` snapped shins backward (`387,112` / `347,071 m/s^3` jerk) and triggered false axial flips on bent knees inside Stage-1 `repair_proximal_limb_flips()`.
  2. **180 deg knee-pole-vector flip** around the hip->ankle chord (`111_21`, `111_12`, `111_03`, `111_39`, plus `87` more paired clips caught in a full-corpus scan): raw AMC `cmu_LKNE` drifted `325-638 mm` from smooth C3D `LKNE` with `|hip_twist| > 75 deg`, even while knee flexion stayed positive.
- **Fix**:
  1. Exact `0.00 mm` Vicon dual-branch knee conjugation (`D_y = diag([-1, 1, -1])`) on `kfl < -55 deg` (guarded by `median(kfl) > -5 deg` to preserve natural hyperextension) and straight-knee gating (`|kfl| < 15 deg`) on Stage-1 axial unwrap.
  2. Paired-Vicon analytical 2-link IK knee-pole detector/re-initializer `repair_paired_vicon_knee_pole_flips()` run **before** `amc_far` with `±3`-frame dilation, leg marker boosting, `fb_conf_floor = 0.55` for paired Vicon fallback markers, and swing-gated hip twist barriers (`sw_gate = clamp((105-sw)/30, 0, 1)`).
  3. Knee `atan2` wrap-around fix (`flex < -pi/2 -> +2pi`) in both `anatomical_barrier_loss()` and `project_anatomical_hinges_np()`.
- **Result**:
  - `55_24` (M-sit): **`BRONZE -> GOLD`**, jerk **`387,112 -> 2,736 m/s^3` (`141x` lower)**, limb err **`1.23 deg`**, `lock=True`.
  - `111_03` (lay down): **`BRONZE -> GOLD`**, jerk **`347,071 -> 1,719 m/s^3` (`202x` lower)**, RMSE **`25.30 mm`**, `LANK max` **`896 -> 96.8 mm`**, `lock=True`.
  - `111_12` (lay down): **`BRONZE -> GOLD`**, jerk **`7,934 -> 1,036 m/s^3`**, RMSE **`27.36 mm`**, `LANK max` **`676 -> 122.6 mm`**.
  - `111_21`: **`SILVER`**, RMSE **`69.98 -> 36.93 mm`**, `LANK max` **`886 -> 143.4 mm`**.
  - `111_39`: **`GOLD`**, RMSE **`29.34 mm`**, `lock=True`.
  - Corpus-wide: **`0 / 2,546`** clips with `knee_step > 25 deg`, max EE jerk **`387,112 -> 5,154 m/s^3` (`75x` lower)**.

![Dual-Branch Knee & Pole-Vector Fixes: 55_24, 111_03 & 111_12](images/fix_55_24_111_03_111_12_knee_branch.png)

---

## 9. Boxing Stance Foot Sliding (`14_02`, `14_03`, and 105 Locked Clips)

- **Root Cause**: Two compounding issues caused foot sliding during boxing pivots and fast punches: (1) `_extract_stance_mask_c3d()` previously OR'd ankle & toe and OR'd paired markers (`LTOE | LMT5`), falsely pinning ankles during toe pivots and push-offs; (2) `polish_foot_contacts_post_rts()` squared per-frame displacement `(dx)^2 = (v/60)^2` instead of velocity `(dx * 60)^2`, leaving stance pinning `3,600x` too weak.
- **Fix**:
  1. Separate `(T-1, 2, 2)` `[frame, side, part(ankle/toe)]` stance masks requiring `&` across paired markers when both are visible (`LANK & LHEE`, `LTOE & LMT5`).
  2. Limb-aware `arm_only=True` multi-pass RTS spike guard (`[7..14]` only when feet are clean) + crisper Pass-1 RTS (`r_obs=0.005/q_vel=30`).
  3. Leg-only (`[15..22]`, upper body & root translation strictly frozen) velocity-scaled (`* 60.0`) cosine-tapered `polish_foot_contacts_post_rts()` followed by an ultra-crisp leg-only RTS pass (`r_obs in (0.0010, 0.0025), q_vel=40.0`) with strict RMSE/jerk/av acceptance guards (`105` clips upgraded).
- **Result**:
  - `14_02` (boxing): **`SILVER -> GOLD`**, RMSE **`31.55 -> 28.49 mm`**, stance foot speed **`0.175/0.602 -> 0.0414/0.1496 m/s`** (**`4.0x` lower p95**, matching raw C3D `0.057/0.117`), jerk **`3,347 m/s^3`**.
  - `14_03` (boxing): **`GOLD`**, RMSE **`22.67 mm`**, stance foot speed **`0.0400/0.1469 m/s`**, jerk **`3,097 m/s^3`**.

![CMU 14_02 Boxing Foot-Sliding Fix](images/fix_14_02_foot_sliding.png)

---

## 10. `allc3d_56789` Integration (94.0% C3D), `SomaDamo v4`, & Lightly-Trimmed Pure-C3D Rescue (`104_26`, `03_02`, `138_33`, `138_44`, `55_24`)

- **New C3D Coverage & Source-Rate Fixes**: Adding `allc3d_56789.zip` (`765` unique C3Ds across `29` subjects `54..94`, zero errors) raised C3D coverage from `1,630 -> 2,395 / 2,548 (94.0%)` and revealed **`266` mis-rated clips** (`262` clips in Subjects `60, 61, 62, 74, 79, 80, 84` corrected from `120 -> 60 Hz`; `4` clips in `87, 88, 89` corrected `60 -> 120 Hz`). Re-bootstrapped all 2,548 clips (`2,386,340` frames / `11.048 h`).
- **`SomaDamo v4` Zero-Leakage Fine-Tuning**: Rebuilt the real paired store (`1,002 -> 1,443` clips / `5.67 h`, `rej_err=0`) and trained `SomaDamo v4` (`1,292` Gold train clips: `950` existing + `342` new from `allc3d_56789`, `Kimodo-SOMA` mixed + bronze-aug). Evaluated on **5 strictly unseen `allc3d_56789` subjects (`55, 62, 75, 78, 90`, `2,647` windows)**, `v4` beat `v3` across **all 8 / 8 metrics**:
  - `clean`: `j_acc 78.05% -> 79.00%`, `out_f1 0.627 -> 0.642`, `pose 10.39 -> 10.21 deg`, `mpjpe 29.0 -> 27.8 mm`
  - `bronze`: `j_acc 75.68% -> 77.03%`, `out_f1 0.719 -> 0.735`, `pose 11.61 -> 11.39 deg`, `mpjpe 39.2 -> 37.5 mm`
- **Auto-Promotion to Lightly-Trimmed Pure C3D**: On paired Vicon-41 clips where `hybrid` ends above `32 mm` (because raw ASF/AMC diverges severely from smooth C3D, e.g., `104_26` legs off by `537-611 mm` in crouch `f=350..400`), `convert_all_cmu_soma.py` extracts the longest contiguous high-visibility run (`_trim_c3d_low_vis_ends`, bridging `<=3`-frame flickers), runs `c3d_neural_pure` with the subject's ASF `scale_params`, and accepts only under strict RMSE/jerk/av/head/hinge/knee-step/spine-yaw gates.
- **Results**: **`38 / 38` promoted clips achieved `GOLD`**, including `104_26` (`62.93 -> 16.31 mm`, `jk 2,861 -> 491`), `03_02` (`142.19 -> 6.79 mm`), `104_23` (`101.47 -> 7.58 mm`), `14_10` (`96.46 -> 13.40 mm`), `19_04` (`76.58 -> 8.14 mm`), `111_02` (`61.37 -> 15.18 mm`), `138_33` (`82.13 -> 8.33 mm`, `trim=(0,140)`), `138_44` (`63.77 -> 9.84 mm`, `trim=(0,156)`), and `138_01..10` (`9.65-10.60 mm`). Newly C3D-grounded `55_24` dropped to **`16.82 mm` Gold** (`jk=2,077`). Corpus-wide: **`2,490 / 2,546` Gold (`97.8%`)**, only **`6` Bronze**, **`max RMSE = 65.00 mm`**.

![Phase 7: allc3d_56789 & Lightly-Trimmed Pure-C3D Rescue](images/fix_104_26_138_33_pure_c3d.png)

---

## 11. Acrobatic C3D Rescue: Static Pelvis L↔R Swap & Pure-C3D Promotion (`89_03`, `90_01`, `90_19`)

- **Root Causes**:
  - **`89_03` (`flip and stand on one hand`, `65.00 mm` Bronze)**: Raw `89_03.c3d` has all 4 pelvis markers (`LFWT<->RFWT`, `LBWT<->RBWT`) statically swapped Left<->Right across all `395` frames (`cos = -0.989` vs. `cross(up, STRN-T10)`), bypassing front-vs-back swap detection and flipping `estimate_hips_from_vicon_pelvis()` 180 deg backwards everywhere. Additionally, during `f=163..182` (`LKNE/LSHN` occluded during the one-hand stand), `disambiguate_limbs_from_vicon()` skipped the frame instead of aiming straight toward `LANK/LHEE`, leaving `LeftLeg` at T-pose (`512 mm` spike).
  - **`90_01` (`bkwd summersult`, `63.48 mm` Bronze)**: Pristine C3D (`99.91%` visible, `0` jumps), but Phase 7 pure-C3D auto-promotion ran with `optimize_scales=False` (`28.47 mm`), narrowly missing the `<= 28.0 mm` gate.
  - **`90_19` (`monkey backflip`, `131.56 mm` paired / `12.69 deg` AMC fallback Bronze)**: `100.0%` visible C3D (`41/41`), rejected by auto-promotion because fast backflip wrist/foot velocities (`0.184-0.214 m/f`) exceeded the old `0.18 m/f` jump gate, and then over-smoothed by heavy `spike_guard` (`hand_jk 4,201 -> +9.15 mm` smear).
- **Fixes**:
  1. Added Case 0 torso-referenced static whole-clip pelvis L<->R inversion repair (swapping both `pts` and `mask`) in `repair_c3d_pelvis_marker_swaps()`, plus occluded knee/elbow straight-limb fallback toward visible ankle/wrist markers in `disambiguate_limbs_from_vicon()`.
  2. Added an intermediate `mild_spike_guard` (`r_obs=0.012 / ee 0.06`) in `apply_soma_rts_polish()` for moderate jerk (`3,500-6,500 m/s^3`, `av <= 950 deg/s`) before falling back to heavy `spike_guard`.
  3. Enabled `optimize_scales=True` for pure-C3D auto-promotion and non-`144` pure-C3D clips, and aligned the auto-promotion jump gate with the `0.25 m/f` kinematic teleport gate.
- **Results** (zero regression on `05_16`, `14_02`, `104_26`, `138_33`, `144_01` canaries):
  - **`89_03`**: **`BRONZE -> GOLD`**, RMSE **`65.00 -> 22.66 mm`**, p95 **`129.46 -> 49.60 mm`**, arm twist **`179.89 -> 64.23 deg`**, jerk **`2,346 -> 1,590 m/s^3`**.
  - **`90_01`**: **`BRONZE -> GOLD`** (`promoted_to_pure_c3d=True`), RMSE **`63.48 -> 26.32 mm`**, stance foot p95 **`0.936 -> 0.136 m/s`**, jerk **`1,745 m/s^3`**.
  - **`90_19`**: **`BRONZE -> GOLD`** (`promoted_to_pure_c3d=True`), **`AMC 12.69 deg -> C3D 26.75 mm`**, p95 **`55.65 mm`**, jerk **`3,224 m/s^3`**, av **`149.7 deg/s`**, stance foot p95 **`0.094 m/s`**.
  - Corpus-wide: **`2,493 / 2,546` Gold (`97.9%`)**, only **`3` Bronze (`0.1%`: `121_19`, `121_31`, `138_31`)**, **`max C3D RMSE = 57.60 mm`**, **`40 / 40` promoted Gold**.

![Acrobatic C3D Rescue: 89_03, 90_01 & 90_19](images/fix_89_03_90_01_90_19_acrobatics.png)

---

## 12. Pure-C3D Low-Visibility Tail Trimming (`138_31` — Zero Unique Bronze Clips)

- **Root Cause**: `138_31` (`Story`, `frame_match=False`, `442f` @ 60 Hz) routed directly to `use_c3d_pure`, which previously bypassed `_trim_c3d_low_vis_ends()` and retained `21` decaying volume-exit frames (`f=343..363`, visibility dropping `29 -> 17 -> 5 -> 10`), causing `57.60 mm` Bronze (`jerk=6,756 m/s^3`, `stance p95=0.981 m/s`). An initial default trim `(0, 343)` passed RMSE (`13.18 mm`), but visual QA caught a left-arm upward flip at `f=342` caused by hand/wrist dropouts starting at `f=325` (`missing LFRM/LWRA/LWRB/LFIN` & `RELB/RFRM/RWRA/RWRB/RFIN`, `nvis=36..31`).
- **Fix**: Added `_trim_c3d_low_vis_ends(..., min_vis_ratio=0.88, min_abs_vis=37)` (with `>=30f`, `mean vis >= 0.90`, `min_nvis >= 22` guards) to `use_c3d_pure` for non-`144` Vicon-41 clips in `scripts/convert_all_cmu_soma.py`, keeping `(0, 325) / 442` (`117` trailing frames trimmed, `min_nvis=39`, `41/41` visible through `f=324`).
- **Result**:
  - **`138_31`**: **`BRONZE -> GOLD`**, RMSE **`57.60 -> 8.25 mm`**, p95 **`60.15 -> 14.84 mm`**, jerk **`6,756 -> 569 m/s^3`**, av **`233.9 -> 89.7 deg/s`**, arm twist **`62.56 deg`**, stance foot p95 **`0.981 -> 0.137 m/s`**, `rts_pass2_guard=False`, `head_dot_up=0.963`. Visually verified clean across `f=180, 300, 324`.
  - Corpus-wide: **`2,494 / 2,546` Gold (`98.0%`)**, **`0` unique Bronze clips** (only AMC-only duplicates `121_19` and `121_31` remain Bronze), **`max C3D RMSE = 57.33 mm`**, **`max EE jerk = 5,154 m/s^3`** (`p99.5 max = 3,381 m/s^3`).

![Pure-C3D Tail-Trim Rescue: 138_31](images/fix_138_31_tail_trim.png)

---

## 13. Universal H2 Foot/Toe Alignment, 1-DOF ToeBase Hinge, Straight-Leg Y-Spin Guard & `SomaDamo v5` (`lod="low"`)

- **Root Causes**:
  1. **Universal CMU `±20°` A-pose ankle roll & per-subject ASF foot-pitch variance**: Auditing all `112 / 112` CMU ASF skeletons proved every subject shares an exact `ltibia +20.0°` / `rtibia -20.0°` A-pose splay (`axis_mat[:, 0]` aligns identically with `a_tib`, `0/112` mismatches), while `asf_dirs["lfoot"]` pitch varies wildly (`-48.6°` on Subject `24` to `-3.4°` on Subject `86`). Aligning `lfoot` directly to `spec.foot_dir_l` left `±19.5°` supinated ankle roll even on clean `02_01`, and `180°` ankle flip unwraps did not preserve child `ltoes`/`rtoes` local frames.
  2. **Isotropic `55°` `ToeBase` limit & `z_ref` bias**: `anatomical_barrier_loss()` allowed `±55°` sideways yaw/roll on `LeftToeBase`/`RightToeBase` (`2,140 / 2,546` clips exceeded `10°`, up to `61.7°`), and `z_ref` baked crooked initial toes into marker offsets.
  3. **Straight-leg Y-axis spin (`79_78 f=465..515`, `+59.5°`)**: Laterally mounted `RKNE`/`LKNE` markers created a false `~14.5°` bend on straight standing legs, triggering `bend > 14° -> x_col = cross(u_thigh, u_shin)` pointing forward (`+Z`) instead of left (`+X`) inside `disambiguate_limbs_from_vicon()`.
  4. **Synthetic `xlo` vertex-density skew in `SomaDamo v4`**: Uniform vertex sampling on `lod="xlo"` (`612` verts) over-sampled hands (`43.8%`) and under-sampled torso (`9.0%`) and feet (`5.2%`).
- **Fixes**:
  1. **Universal H2 (`scripts/asf_cleaner.py`)**: Apply each subject's `a_ltib`/`a_rtib` directly to `lfoot`/`ltoes`/`rfoot`/`rtoes` (keeping every subject's flat sole horizontal), save/restore child `ltoes`/`rtoes` across `180°` ankle flip repairs, and strip frozen static toe offsets onto a 1-DOF X-pitch hinge (`[-45°, +15°]`).
  2. **1-DOF `ToeBase` hinge & ankle tightening (`scripts/soma_hybrid_solver.py`)**: Tighten ankle roll to `±35°`, constrain `LeftToeBase`/`RightToeBase` to `pitch ∈ [-48°, +15°]` and `|yaw|, |roll| ≤ 4°` (hard post-RTS clamp `≤ 5°`), and clean `R_init[:, [18, 22]]` before fitting `z_ref`.
  3. **Straight-leg Y-spin guard**: Require `bend > 25°` and `dot(x_col, pelvis_x) > 0.35` before deriving thigh `+X` from `cross(u_thigh, u_shin)`.
  4. **`SomaDamo v5` (`scripts/train_soma_damo.py`)**: Continuous **barycentric sampling on `SOMALayer(lod="low")` (`4,505` verts, `9,006` tris; zero-pose LBS error `5.43e-07 m`)** mixing triangle-area-weighted (`30%`) + Vicon-41 region-balanced (`70%`) sampling (`Head+Neck 12%, Torso 20%, Arms 20%, Hands 15%, Legs 14%, Feet 11%, Toes 8%`), fine-tuned `15` epochs (`lr=3e-4`, `synth_frac=0.35`) on `1,285` Gold H2-aligned CMU clips + `4,500` Kimodo-SOMA sequences.
- **Results (`v4 -> v5`)**:
  - **`SomaDamo v5` vs `v4` (`TR_SUB(40)` real paired clips)**: `LeftFoot 21.98° -> 6.98°`, `RightFoot 21.17° -> 6.71°`, `LeftToeBase 12.79° -> 6.23°`, `RightToeBase 12.34° -> 7.67°`, `LeftHand 15.85° -> 14.38°`, `RightHand 19.62° -> 17.69°`, `LeftArm 7.05° -> 6.75°`, `RightArm 8.06° -> 7.39°`.
  - **Pilot standouts**: `79_78` (`f=465..515`) RightLeg Y-twist **`59.5° -> 1.6°`** (`RMSE 9.8 -> 9.2 mm`); `02_01` sole roll **`23.1° -> 6.1°`** (`froll 4.2°`); `69_35` toe off-axis **`59.7° -> 1.26°`**; `104_18` **`56.7° -> 0.77°`**; `14_02` RMSE **`28.5 -> 24.2 mm`**.
  - **Full `2,546`-clip corpus**: C3D RMSE **`p50 11.08 -> 10.55 mm`**, **`p95 25.20 -> 22.36 mm`**, **`p99 32.93 -> 31.30 mm`**, **`max 57.33 -> 51.21 mm`**, **`mean 12.71 -> 11.81 mm`**; `|ToeBase off-axis| > 5.5°`: **`0 / 2,546`** (`max 5.00°`); `c3d_neural_pure` straight-leg Y-spins: **`0 / 101`**; `Gold`: **`2,495 / 2,546` (`98.0%`)**, **`0` unique Bronze** (the 3 AMC-only Subject `121` duplicates `121_19/21/31` map to Gold Subject `90` twins; `121_21` jerk dropped **`3,482 -> 1,766 m/s^3`**).

![v5 Fix: Universal H2 Foot Alignment, 1-DOF ToeBase Hinge & Straight-Leg Y-Spin Guard](images/fix_foot_toe_legspin_v5.png)

---

## 14. Straight-Elbow Upper-Arm Flip Gate, Twist Barrier Relaxation & `28_18` Pure-C3D Rescue

- **Root Causes**:
  1. **`asf_cleaner.py` missing elbow-flexion gate (`01_14`, `88_02`, `126_01`, `87_03`, `87_04`)**: While femurs were gated to nearly-straight knees (`|kfl_deg| < 15°`), humeri still used `sw_deg < 100° & |phi_deg| > 130°` unconditionally, falsely flipping bent arms by `180°` (e.g., `01_14` `229` right-arm frames, driving forearm C3D error `8.8° -> 87.9°` and inflating `RWRA/RWRB` RMSE above `120 mm` so the solver downweighted them `0.1x`).
  2. **`soma_hybrid_solver.py` overly tight `±95°` upper-arm twist barrier (`80_47`, `105_50/91_50`, `28_11`, `124_02`)**: Relative to SOMA's palms-down T-pose, overhead and behind-head external rotation legitimately reaches `±125°..145°`; the `±95°` barrier (`w=4.0`) pulled arm twist down to `~70°`, drifting the forearm away from real C3D.
  3. **Divergent AMC right arm on `28_18`**: Raw AMC deviated up to `111.1°` from C3D (`51.2 mm` Silver), while clean pure-C3D sat at `30.45 mm` (`jerk = 565 m/s³`, narrowly missing the `<= 28.0 mm` gate).
- **Fixes**:
  1. **`scripts/asf_cleaner.py`**: Gated humerus stateless `180°` axial unwrap strictly to nearly-straight elbows (`sw_deg < 80°` & `|efl_deg| < 15°`, `phi_lim = 140°`), slashing `total_proximal_limb_flips_repaired` **`12,693 -> 4,229`**.
  2. **`scripts/soma_hybrid_solver.py`**: Relaxed upper-arm twist barrier to **`±140°`** (`sw_gate` from `130°`, weight `4.0 -> 1.5`).
  3. **`scripts/convert_all_cmu_soma.py`**: Extended clean pure-C3D auto-promotion to allow `p_rmse <= 32.0 mm` when paired RMSE improves by **`> 15.0 mm`**.
- **Results** (`48` affected clips reconverted, `0` errors):
  - **`01_14`**: **`SILVER -> GOLD`**, RMSE **`42.0 -> 26.1 mm`**, `lmRA 229 -> 0`, C3D forearm `>40°` **`216 -> 0`** (`p50=3.7°, max=24.8°`).
  - **`126_01`**: **`SILVER -> GOLD`**, RMSE **`30.8 -> 29.0 mm`**, `lmLA 156 -> 0`, `n>40: 16 -> 0`.
  - **`126_14`**: **`SILVER -> GOLD`**; **`126_07`**: RMSE **`28.5 -> 21.8 mm`**.
  - **`80_47`**: RMSE **`27.0 -> 19.6 mm`**, `n>40: 19 -> 0`; **`105_50/91_50`**: `n>40: 15 -> 0`; **`28_11`**: RMSE **`25.7 -> 18.3 mm`**, `n>40: 11 -> 2`; **`26_11`**: RMSE **`24.3 -> 15.1 mm`**.
  - **`28_18`**: promoted to `c3d_neural_pure`, RMSE **`51.2 -> 30.45 mm`**, `jerk = 565 m/s³`, `RWRA -> RightHand 329.9 -> 19.9 mm` (subsequently improved to **`30.00 mm` Gold**, `jerk = 737 m/s³`, `max_arm_twist = 107.74°` by the `LSHO/RSHO` & elbow-init patch below).
  - **`126_02`**: real C3D forearm accuracy improved (`p50 12.6° -> 7.0°, max 28.4° -> 21.4°`, `n>40 = 0`), while `marker_rmse_inlier_mm` shifted `29.51 -> 31.53 mm` (`gold -> silver`).
  - **Corpus-wide (after `LSHO/RSHO` & elbow-init patch below)**: **`Gold 2,495 -> 2,498 (98.1%)`**, **`Silver 48 -> 45 (1.8%)`**, **`Bronze 3 (0.1%, 0 unique)`**, **C3D RMSE `p95 22.36 -> 22.11 mm`, `p99 31.30 -> 31.02 mm`, `max 51.21 -> 46.46 mm`, `mean 11.81 -> 11.78 mm`**, **max EE jerk `5,143 -> 4,306 m/s³`**.
  - **Follow-up 1 (`01_14` arm-hand counter-twist pure-C3D rescue)**: Added `_count_arm_hand_counter_twist_77()` in `scripts/convert_all_cmu_soma.py` so paired clips with `>= 100` frames of severe opposite arm/hand twist (`|arm| > 115°`, `|hand| > 55°`, opposite sign) can auto-promote to `c3d_neural_pure` when counter-twist drops `>= 80%` (`p_rmse <= 35 mm`, full kinematic sanity gates). **`01_14`** promoted to **`c3d_neural_pure`** (`32.75 mm` Silver, `jerk = 2,701 m/s³`, `RightArm` twist `[-164.8..+177.1] -> [-25.1..+140.2]°`, `f=240..270` `RightHand` twist `-73..-84° -> -6.4..+2.1°`, `RIGHT` elbow pole error `57.1° -> 38.0°`, `FA_dir vs C3D n>40 = 0`, removing the `f=392` `RightArmTwist` snap).
  - **Follow-up 2 (`LSHO/RSHO` shoulder mapping & `disambiguate_limbs_from_vicon()` elbow-init patch)**: Fixed two pure-C3D initialization biases in `scripts/soma_hybrid_solver.py` that caused `01_14` `f=225..370` overhead right-elbow bend (`+120..137°` twist): (1) remapped acromion markers `LSHO/RSHO` in `VICON41_TO_B23_PRIMARY` from `LeftArm/RightArm` to `LeftShoulder/RightShoulder`; (2) in `disambiguate_limbs_from_vicon()`, used `elb_names[0]` (`LELB`/`RELB`) alone before falling back to `LFRM`/`RFRM` (removing `+30°` forearm-marker twist bias) and used `p_src = p_sho` on `ovr_mask` frames where spine rotations are identity. Reconverting `01_14` and `28_18` promoted both to **Gold**:
    - **`01_14`**: **`SILVER 32.75 -> GOLD 28.86 mm`**, `p95 66.16 -> 51.88 mm`, `jerk 2,701 -> 1,901 m/s³`, `max_arm_twist 140.18° -> 115.71°`, `max_hand_twist 67.22° -> 64.70°`, `min_elbow_flex 6.87° -> 10.69°`, `stance_foot_p95 0.1967 -> 0.1845 m/s`.
    - **`28_18`**: **`SILVER 30.45 -> GOLD 30.00 mm`**, `p95 52.18 mm`, `jerk 737 m/s³`, `max_arm_twist 107.74°`, `stance_foot_p95 0.0548 m/s`.
  - **Follow-up 3 (Curated pure-C3D promotion & neutral wrist-swing pass — `13` clips)**: Added `CURATED_PURE_C3D_CLIPS` (`13_34`, `26_11`, `28_03`, `28_07`, `29_20`, `80_30`, `88_02`, `88_05`, `104_48`, `111_06`, `126_02`) and optional `neutral_hand_swing` (`CURATED_NEUTRAL_HAND_CLIPS`: `80_30`, `91_50`, `105_50`, `104_48`, stripping initial wrist swing before `z_ref` fitting + `4.5 * sw^2` loss while preserving pronation/supination twist):
    - **`126_02`**: **`SILVER 31.53 -> GOLD 21.26 mm`**, `jerk 2,670 -> 729 m/s³`, `armTw 179.0° -> 80.1°`
    - **`88_05`**: **`SILVER 46.46 -> GOLD 28.19 mm`** (previous corpus max RMSE eliminated)
    - **`13_34`**: **`SILVER 30.29 -> GOLD 25.76 mm`**, `jerk 1,412 -> 469 m/s³` (ladder-descent `f=590..640` right-hand `d2` jitter `10.8 -> 0.1..0.4 mm` eliminated — raw AMC `BOOT_RH` lagged behind C3D `RWR` by `5-9 cm` while conflicting with clean optical markers)
    - **`26_11` (`16.59 mm`, `jk 921 -> 214`, `aTw 131.4° -> 54.6°`), `28_03` (`15.72 mm`, `aTw 135.0° -> 85.2°`), `28_07` (`14.43 mm`, `aTw 140.6° -> 88.0°`), `29_20` (`19.27 -> 15.87 mm`, `aTw 179.9° -> 71.7°`)**: all Gold, counter-twist cleared (`ct = 0`)
    - **`88_02` (`36.13 -> 33.63 mm`), `104_48` (`44.08 -> 33.73 mm`, `hSw 0.03°`), `111_06` (`43.72 mm`, `jk 2,130 -> 1,934`)**: clean pure-C3D
    - **`80_30` (`16.35 -> 15.64 mm`, `hSw 0.07°`), `91_50` / `105_50` (`18.00 mm`, `hSw 0.09°`)**: straight neutral wrists
    - **Corpus totals**: **`Gold 2,501 / 2,546 (98.2%, 2,149 unique)`**, **`Silver 42 (1.6%, 30 unique)`**, **`Bronze 3 (0.1%, 0 unique)`**, **`Promoted -> Pure C3D: 56`**, **`max C3D RMSE: 46.46 -> 43.72 mm`**, **`p99: 31.02 -> 30.24 mm`**, **`p95: 22.11 -> 22.08 mm`**, **`|Arm twist| > 105°: 38 -> 33`**.
  - **Follow-up 4 (GEM-X-verified Subject `05` rigid `Hips` sagittal pitch calibration — `16 / 18` paired clips accepted)**: Auditing `allmpg_0.zip` (`84` clips, `53` high-conf) with `NVlabs/GEM-X` revealed a systematic `+20.2°` forward `Hips` pelvic-tilt offset (`IQR 3.6°`, `100%` sign agreement, `soma_med +22.46°` vs. `gemx_med +2.31°`) compensated by `-23.63°` `Spine1/Spine2/Chest` counter-pitch across Subject `05`'s ASF-backed clips (`9 / 11` high-conf flags in `allmpg_0`). Added exact rigid child-counter-rotating compensation (`apply_hips_tilt_compensation_np(-20.6°)` in `scripts/soma_hybrid_solver.py`, applied **only** to non-pure-C3D clips via `configs/subject_hips_tilt_deg.json`) with strict per-clip backup-and-restore acceptance gates (`scripts/gemx_aggregate_and_calibrate.py`):
    - **Accepted `16 / 18`** paired Subject `05` clips; **safely restored `2 / 18`** (`05_05`: `rmse 28.60 -> 31.22 mm`, `05_16`: `27.65 -> 30.25 mm`, preserving Gold tier).
    - **`05_06`**: promoted to `c3d_neural_pure`, **`SILVER 40.72 -> GOLD 28.49 mm`**, `jerk 3,494 -> 2,545 m/s³`, `hip_tilt +26.0° -> +16.1°`, `sp_pitch -22.6° -> -13.6°`.
    - **`05_13`**: `hip_tilt +22.9° -> +3.1°`, `sp_pitch -29.2° -> -7.8°`, `rmse 27.27 -> 25.70 mm`, **`jerk 3,485 -> 736 m/s³` (`4.7×` lower)**.
    - **`allmpg_0` post-fix Subject `05` audit (`n=13` high-conf)**: `median_delta_deg` **`+20.2° -> +2.42°`** (`IQR 4.86°`, `soma_med +3.31°` vs. `gemx_med +1.68°`, `soma_spine_pitch_med -23.63° -> -7.06°`, `meets_calibration_criteria: True -> False`).
    - **Updated corpus totals**: **`Gold 2,502 / 2,546 (98.3%, 2,150 unique)`**, **`Silver 41 (1.6%, 29 unique)`**, **`Bronze 3 (0.1%, 0 unique)`**, **`Promoted -> Pure C3D: 57`**, `C3D RMSE p50=10.55 / p95=22.17 / p99=30.09 / max=43.72 mm`, `missing=0, corrupt=0, replay_fail=0/100`.
  - **Follow-up 5 (Full `12/12` `allmpg_*.zip` `NVlabs/GEM-X` video audit & Subjects `26, 28, 39` rigid `Hips` tilt calibration — `35 / 36` accepted)**: Audited all `936` archived CMU reference `.mpg` videos across `12 / 12` archives (`935 / 936` completed; `1` empty/untracked clip `56_01`; `high=776, medium=84, low=75`; `271` corner PiPs masked, `432` multi-person scenes disambiguated, `71` occluded tracks stitched; high-conf medians across `47` subjects: `knee_pole 7.25°/7.73°`, `chest_up 8.26°`, `head_up/fwd 12.57°/13.37°`, `limb 14.21°`, `foot_sole 14.62°/12.98°`, `foot_fwd 15.86°/14.11°`, `elbow_pole 19.14°/21.60°`, `palm_norm 21.33°/22.75°`). Three additional ASF skeletons passed the strict counter-pitch statistical gate (`n>=3`, `|delta|>=10°`, `IQR<=12°`, `sign>=80%`, opposite `spine_pitch>=8°`) and were calibrated via `configs/subject_hips_tilt_deg.json` with per-clip guarded reconversion:
    - **Subject `26` (`-12.8°`, `n=7`, `delta=+12.79°`, `IQR=0.85°`, `sp_soma=-11.88°`)**: **`8 / 8` accepted** (`26_02..26_08` `hip_tilt +10.9°..+12.5° -> -0.8°..+0.4°`, `sp_pitch -15.5°..-11.1° -> -2.6°..+1.5°`).
    - **Subject `28` (`-21.0°`, `n=13`, `delta=+20.98°`, `IQR=2.78°`, `sp_soma=-13.33°`)**: **`14 / 15` accepted**, **`1` safely restored** (`28_11`: `rmse 18.26 -> 23.96 mm`). Notable improvement: `28_05` (`rmse 19.44 -> 11.83 mm`, `hip +16.2° -> -3.8°`, `sp -28.9° -> -8.7°`), `28_08` (`16.64 -> 15.10 mm`, `jerk 2,067 -> 1,273 m/s³`).
    - **Subject `39` (`-18.6°`, `n=5`, `delta=+18.65°`, `IQR=0.92°`, `sp_soma=-21.74°`)**: **`14 / 14` accepted** (`hip_tilt +15.7°..+17.4° -> -1.5°..0.0°`, `sp_pitch -22.9°..-16.1° -> -4.1°..+2.4°`, `39_14: 8.11 -> 7.66 mm`).
    - **Final verified corpus (`05, 26, 28, 39` calibrated, `51 / 54` clips accepted, `3` safely restored)**: **`Gold 2,502 / 2,546 (98.3%, 2,150 unique)`**, **`Silver 41 (1.6%, 29 unique)`**, **`Bronze 3 (0.1%, 0 unique)`**, `659.48 MB`, `C3D RMSE p50=10.56 / p95=22.17 / p99=30.09 / max=43.72 mm`, `mean=11.76 mm`, `missing=0, corrupt=0, replay_fail=0/100` (`38 / 38` release files SHA-256 verified locally).
  - **Follow-up 6 (`28_05` curated pure-C3D left-hand pop fix)**: Added `28_05` to `CURATED_PURE_C3D_CLIPS` (`scripts/convert_all_cmu_soma.py`) to eliminate the `f≈1220..1273` left-hand/arm snap (`palm_inv_frames_detected=82` in paired hybrid). Pure-C3D (`T=1622`, `0` frames trimmed) kept **Gold** and improved every kinematic metric: `RMSE 11.83 -> 11.67 mm`, `p95 23.06 -> 22.95 mm`, `max_ee_ang_vel 523.1 -> 437.7 °/s`, `max_ee_pos_jerk 920.05 -> 410.94 m/s³`, `LH jerk[1150:1300] 613.3 -> 280.8 m/s³`, `LeftHand max_step 5.06° -> 2.91°/f`, `LeftArm max_step 10.67° -> 6.51°/f`, `max_arm_twist 120.07° -> 66.13°` (`c3d_neural_hybrid: 2,237`, `c3d_neural_pure: 113`, `Promoted -> Pure C3D: 58`, `missing=0, corrupt=0, replay_fail=0/100`).
  - **Follow-up 7 (3-way C3D Referee Audit — `BOOT` vs. `GEM-X` vs. `SOMA` across `762` high-conf clips & `7/7` hidden part-level defect rescues)**: Evaluated all `762` matched high-conf clips via symmetric per-frame SE(3) Kabsch + shared `z_m <= 0.25 m` (`scripts/gemx_c3d_referee_audit.py`): `SOMA 16.82 mm` (`m30 93.62%`) vs. `BOOT 19.36 mm` (`90.32%`) vs. `GEM-X 39.12 mm` (`62.11%`), `SOMA` beating `GEM-X` on **`761 / 762 (99.9%)`** (`p = 2.2e-126`). Deep-diving the `1` clip where `GEM-X` won overall (`79_84`) plus `6` genuine `>10 mm` part-level wins (`54_11`, `54_16`, `79_28`, `80_19`, `80_57`, `80_66`) revealed hidden Gold-tier `geomLBS`/bootstrap artifacts on static feet and reaching hands. Adding all `7` to `CURATED_PURE_C3D_CLIPS` passed every gate **`7 / 7` (`0` restored, `0/0` trimmed, all Gold)**:
    - **`54_11`**: `r_hand 55.61 -> 6.65 mm` (`p95 154.05 -> 12.12 mm`), `r_arm 32.57 -> 9.24 mm`, `solver RMSE 26.13 -> 9.08 mm`, `jerk 2,887 -> 476 m/s³`.
    - **`54_16`**: `l_foot 50.89 -> 9.66 mm`, `r_foot 46.95 -> 8.93 mm`, `PA-C3D overall 28.17 -> 14.58 mm` (`m30 81.70 -> 96.18%`).
    - **`80_19`**: `l_foot 49.33 -> 9.10 mm`, `PA-C3D overall 21.28 -> 12.05 mm` (`m30 92.42 -> 98.72%`).
    - **`80_66`**: `l_foot 46.50 -> 8.07 mm`, `solver RMSE 26.24 -> 15.11 mm`, `PA-C3D overall 28.11 -> 17.17 mm`, `jerk 911 -> 296 m/s³`.
    - **`80_57`**: `l_foot 47.63 -> 13.06 mm`, `solver RMSE 23.51 -> 12.26 mm`, `PA-C3D overall 24.58 -> 15.29 mm`.
    - **`79_84`**: `l_hand 54.48 -> 18.10 mm`, `l_arm 46.77 -> 32.79 mm`, `PA-C3D overall 30.74 -> 21.45 mm` (`m30 72.42 -> 91.08%`, beating `GEM-X 28.92 mm` by `7.47 mm`).
    - **`79_28`**: `l_arm 43.08 -> 26.78 mm`, `PA-C3D overall 23.71 -> 17.82 mm`, `jerk 411 -> 137 m/s³`.
    - **Updated corpus totals**: `c3d_neural_hybrid: 2,230`, `c3d_neural_pure: 120` (`Promoted -> Pure C3D: 65`), `Gold 2,502 (98.3%, 2,150 unique)`, `C3D RMSE p50=10.55 / p95=21.89 / p99=30.09 / max=43.72 mm`, `mean=11.74 mm`, `ee_av p50/p95=243.35 / 516.07 °/s`, `ee_jk p50/p95=938.64 / 2,739.96 m/s³`, `missing=0, corrupt=0, replay_fail=0/100`.

![Curated Pure-C3D Arm & Wrist Rescue](images/example_curated_arm_rescue_v5.png)

---

## Earlier Phase 4 Fixes (Retained)

- **Multi-Actor C3D Disambiguation (`scripts/cmu_io.py`)**: Matched-FPS (`trim_start, trim_end, stride`) 2D Kabsch + mean-centered Y + velocity-correlation actor matching (**`110 / 110`** valid multi-actor clips exact GT match; e.g., `23_17 -> Rory` `64.0 -> 14.49 mm`, `20_10 -> Justin1` `63.4 -> 16.90 mm`).
- **Physics-Verified 60/120 Hz Source FPS**: Free-fall gravity (`g = 9.81 m/s^2`), backflip airtime, and duplicate-group C3D rate propagation fixed 50 mis-rated clips (`Sub 75, 87, 88, 89`, `90_08/09/11`, `121_08/09/11` -> `60 Hz`; `77_21/28` -> `120 Hz`).
- **Exact Gimbal-Free Knee/Elbow Barriers & 2-Hop LBS**: Eliminated opposite-limb blending (`LeftToeBase + RightToeBase`) and backward knee/elbow bends (`0 / 2,546` severe violations across the entire corpus).

---

## Attribution

Shoulder/clavicle scapulohumeral prior statistics and the `SomaDamo v3 / v4 / v5` synthetic marker training stream used a subset of **`SegerEnd/SprongMotion-100K`** by **Seger Endendijk (`segerend.nl`)**, licensed under **CC BY 4.0** (generated with `nvidia/Kimodo-SOMA-RP-v1.1`). No SprongMotion clips are redistributed inside `CMU-Mocap-SOMA` `motions/`.
