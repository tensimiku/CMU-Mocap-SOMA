# CMU-Mocap-SOMA Dataset Terms & Third-Party Attribution Notice

## 1. Pipeline Code (`scripts/`)

Conversion scripts and pipeline code in `scripts/` are licensed separately under the **MIT License** — see [`LICENSE`](LICENSE).

## 2. Dataset Outputs (`motions/`, `manifest.json`, `manifest.csv`, `dataset_summary.json`)

**CMU-Mocap-SOMA** is derived from the Carnegie Mellon University (CMU) Graphics Lab Motion Capture Database and formatted for **NVlabs/SOMA-X**. Consistent with the CMU Graphics Lab MoCap Database terms, the converted motion dataset may be used for **both commercial and non-commercial / research purposes** with attribution (do not resell the raw database itself).

### Third-Party Attributions

- **CMU Graphics Lab Motion Capture Database**
  - Source: https://mocap.cs.cmu.edu/
  - Terms: *"The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217."*
  - CMU MoCap data is free to use for commercial and non-commercial / research applications with attribution (do not resell the raw database itself).

- **NVlabs/SOMA-X (`py-soma-x`)**
  - Source: https://github.com/NVlabs/SOMA-X
  - License: Apache License, Version 2.0.
  - Skeleton format, rest spec, procedural twist rig, and SO(3) RTS smoother conform to NVlabs/SOMA-X.

- **`SegerEnd/SprongMotion-100K` (Prior Statistics & Training Stream ONLY)**
  - Source: https://huggingface.co/datasets/SegerEnd/SprongMotion-100K
  - Author: **Seger Endendijk (`segerend.nl`)**
  - License: Creative Commons Attribution 4.0 International (**CC BY 4.0**)
  - Generated using `nvidia/Kimodo-SOMA-RP-v1.1`.
  - Used solely to fit shoulder/clavicle scapulohumeral rhythm statistics in `configs/kimodo_soma_prior.json` and supply synthetic marker trajectories during `SomaDamo v3 / v4 / v5` training. **Zero SprongMotion-100K motion clips are redistributed** inside `CMU-Mocap-SOMA` `motions/`.

## 3. Zero AMASS / SMPL / SMPL-X Dependencies

**CMU-Mocap-SOMA** contains no data, weights, meshes, or parameters derived from AMASS, SMPL, or SMPL-X.
