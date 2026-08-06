# WIN — standalone winning depression severity stack

Self-contained reproduction of the ATLAS complementary ensemble under `win/`.
Does **not** import from `experiments/`. Features and training artifacts are derived
from raw AVEC2014 only.

## Purpose

Predict session-level **BDI-II** (0–63) from Freeform + Northwind video.

The architecture is late fusion of two structurally different members:

1. **Static** — whole-face mean-pooled MobileNetV3 + eGeMAPS → small MLP
2. **Regional** — eyes/mouth/cheeks temporal attention + motion + audio → token Transformer
3. **Blend** — convex combination with weight chosen on Train+Dev OOF only

```text
ŷ = w · ŷ_regional + (1 − w) · ŷ_static
```

## Layout

```text
win/
  lib.py                    # AVEC data, extraction, models, CV, fusion
  hospital.py               # Hospital/HAMD index, extract + train loaders
  01_extract.ipynb          # AVEC2014 feature extraction
  01_extract_hospital.ipynb # Hospital/HAMD feature extraction
  02_train.ipynb            # AVEC train → features/ → artifacts/
  02_train_hospital.ipynb   # Hospital train → features_hospital/ → artifacts_hospital/
  requirements.txt
  README.md
  features/                 # AVEC caches (gitignored)
  features_hospital/        # Hospital caches (gitignored)
  artifacts/                # AVEC models (gitignored)
  artifacts_hospital/       # Hospital models (gitignored)
```

## Data contract

| Item      | Value                                                                   |
| --------- | ----------------------------------------------------------------------- |
| Dataset   | `E:/Depression/AVEC2014`                                                |
| Unit      | 1 session = Freeform + Northwind → 1 BDI-II                             |
| Train+Dev | 100 samples (official Train ∪ Dev)                                      |
| Test      | 50 samples                                                              |
| CV        | subject-wise 5-fold, seed **2014** (fold subjects embedded in `lib.py`) |
| Metrics   | MAE, RMSE, CCC, PCC                                                     |

## Architecture

```text
                    ┌─────────────────────────────┐
  Freeform/Northwind│  Static member              │
  ─────────────────►│  2 fps, 5-point align       │──► ŷ_static
                    │  MNV3 mean-pool + eGeMAPS   │
                    │  ConcatMLP 256→64           │
                    └─────────────────────────────┘
                              │
                              │   ŷ = w·regional + (1−w)·static
                              ▼
                    ┌─────────────────────────────┐
  Freeform/Northwind│  Regional member            │
  ─────────────────►│  eyes-only align            │──► ŷ_regional
                    │  64 frames × 4 regions      │
                    │  attention + motion + audio │
                    │  Transformer d=64, 1 layer  │
                    └─────────────────────────────┘
```

### Static member

| Piece        | Recipe                                                                  |
| ------------ | ----------------------------------------------------------------------- |
| Sampling     | 2 fps                                                                   |
| Face         | MTCNN, 5-point similarity → 224×224                                     |
| Backbone     | Frozen MobileNetV3-Small; `weights.transforms()` then `children()[:-1]` |
| Pool         | Mean over valid frames → 576-D / task                                   |
| Audio        | eGeMAPSv02 functionals → 88-D / task                                    |
| Fusion input | Task-major concat + availability mask → dim **1332**                    |
| Head         | Linear→GELU→Dropout→Linear→GELU→Dropout→Linear(1)                       |
| Hidden       | 256, 64; dropout 0.2                                                    |
| Optim        | AdamW, lr 1e-4, weight decay 1e-5, batch 32                             |
| Loss         | MAE                                                                     |
| Schedule     | max 200, patience 20, warmup 10, seed **2014**                          |

### Regional member

| Piece         | Recipe                                                                  |
| ------------- | ----------------------------------------------------------------------- | --- | ------------- |
| Alignment     | Eyes-only similarity (mouth/brow motion stays in pixels)                |
| Frames        | 32 segments × 2 frames (100 ms gap) = **64**                            |
| Regions used  | eyes, mouth, cheek_left, cheek_right (**no** full-face)                 |
| Backbone      | Frozen MobileNetV3-Small, 576-D / region / frame                        |
| PCA           | Fold-local, 48-D per region                                             |
| Pooling       | Learned attention over time + mean                                      | Δ   | motion tokens |
| Audio         | eGeMAPS projected into the token set                                    |
| Fusion        | Pre-norm Transformer: d_model 64, 4 heads, 1 layer, FFN 64, dropout 0.5 |
| Token dropout | 0.15                                                                    |
| Target        | Standardized within fold, then rescaled to BDI                          |
| Optim         | AdamW, lr 3e-4, weight decay 0.05, batch 16                             |
| Loss          | Huber (β=1); output clipped [0, 63]                                     |
| Schedule      | max 300, patience 40, warmup 30, seed **2014**                          |

### Late fusion

- Grid-search `w ∈ [0, 1]` on Train+Dev **OOF** predictions (MAE, then RMSE / CCC / PCC).
- Freeze `w`; apply once to member Test predictions.
- **0 learned parameters** in the blend.

## Parameter counts

| Module                   | Trainable   |
| ------------------------ | ----------- |
| Static ConcatMLP         | 357,761     |
| Regional AttentionFusion | 43,203      |
| **Complete system**      | **400,964** |
| Fusion weight `w`        | 0           |

Frozen MobileNetV3 backbones used only at extraction time are not counted in the trainable total.

## Measured scorecard (current `win/artifacts`)

OOF weight selected on Train+Dev: `w_regional = 0.687` (static weight `0.313`).

| Model     | Split    | MAE       | RMSE      | CCC       | PCC       |
| --------- | -------- | --------- | --------- | --------- | --------- |
| Static    | OOF      | 8.477     | 11.179    | 0.406     | 0.537     |
| Regional  | OOF      | 7.850     | 9.887     | 0.521     | 0.577     |
| **Blend** | **OOF**  | **7.647** | **9.696** | **0.515** | **0.612** |
| Static    | Test     | 8.314     | 10.934    | 0.373     | 0.457     |
| Regional  | Test     | 7.477     | 10.265    | 0.530     | 0.540     |
| **Blend** | **Test** | **7.109** | **9.809** | **0.519** | **0.558** |

Final-fit epochs (median inner): static **151**, regional **71**.

## Overfitting diagnostic

In-sample metrics are scored by the **final Train+Dev fit** on its own fitting set.
Honest generalization is OOF / Test.

| Model    | In-sample MAE | OOF MAE | Test MAE |
| -------- | ------------- | ------- | -------- |
| Static   | **0.51**      | 8.48    | 8.31     |
| Regional | **1.41**      | 7.85    | 7.48     |
| Blend    | **1.00**      | 7.65    | 7.11     |

**Verdict:** final fits memorize Train+Dev (in-sample ≪ OOF). OOF→Test is healthy
(blend Test even beats OOF MAE). The failure mode is capacity on 100 fitting samples,
not Test leakage.

## Gap vs ATLAS A06 (Test MAE 7.070)

|              | win blend | ATLAS A06 |
| ------------ | --------- | --------- |
| Test MAE     | 7.109     | **7.070** |
| Test RMSE    | 9.809     | **9.766** |
| `w_regional` | 0.687     | 0.699     |

- **Regional member** matches A05 EXP0045 (Test MAE 7.477 identical).
- **Static member** does **not** match A01 EXP0001:
    - win: visual + audio only, GELU MLP, input_dim **1332**, Test MAE ≈ 8.31
    - A01: visual + CLIP + audio + POS + CHROM, **ReLU** MLP, flat z-score, input_dim **2602**, Test MAE ≈ 7.90
- With win regional + original A01 at `w=0.699`, Test recovers **7.070** exactly.
  The ~0.04 MAE gap is entirely from the re-trained static member.

## Environment setup

Python **3.12** recommended. You need: a venv with the packages in [`requirements.txt`](requirements.txt), a CUDA-capable PyTorch build if you have a GPU, and **ffmpeg on your system PATH** (not installed by pip).

### 1. Create and activate a venv

```powershell
cd path\to\Depression-Detection   # this repo (win/ contents at root if you cloned the GitHub repo)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install PyTorch (GPU) then the rest

CUDA 12.4 wheels (what this project was developed with):

```powershell
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

CPU-only (slower extract/train):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Check GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 3. Install ffmpeg (required)

Used for:

- **AVEC + Hospital audio** — demux video audio to 16 kHz wav before openSMILE eGeMAPS
- **Hospital static extract** — `ffmpeg -vf fps=2` to sample long interviews

pip does **not** put a working `ffmpeg` CLI on PATH for this stack. Install a system build.

**Windows (pick one):**

```powershell
# Option A — winget
winget install --id Gyan.FFmpeg -e

# Option B — Chocolatey (admin shell)
choco install ffmpeg -y
```

Or install a static build from [https://www.gyan.dev/ffmpeg/builds/](https://www.gyan.dev/ffmpeg/builds/) (e.g. `ffmpeg-release-essentials.zip`), unzip somewhere stable (e.g. `C:\ffmpeg`), and add `C:\ffmpeg\bin` to **User → Environment variables → Path**.

Close and reopen the terminal after changing PATH.

**Verify** (must print a version, not “not recognized”):

```powershell
ffmpeg -version
where.exe ffmpeg
```

From Python (same check the extract code relies on):

```powershell
python -c "import shutil; print(shutil.which('ffmpeg'))"
```

If that prints `None`, notebooks will fail on audio (and Hospital static) even if pip packages are fine.

**Linux:** `sudo apt install ffmpeg` (or distro equivalent). **macOS:** `brew install ffmpeg`.

### 4. Jupyter kernel

```powershell
pip install ipykernel
python -m ipykernel install --user --name win-depression --display-name "Python (win)"
```

In VS Code / Jupyter, select that kernel before running the notebooks.

---

## How to run

### AVEC2014 (publication stack)

1. Finish [Environment setup](#environment-setup) (venv + torch + `requirements.txt` + ffmpeg).
2. Point `lib.DATASET_ROOT` at your AVEC2014 tree (default `…/AVEC2014` next to this package when nested under the research workspace).
3. Run [`01_extract.ipynb`](01_extract.ipynb) end-to-end. Existing NPZs are skipped (resume-safe).
4. Run [`02_train.ipynb`](02_train.ipynb): parameter count → static CV → regional CV → OOF blend → final fit → Test.

Regional extraction is the slow step. Do not clear `features/regions/` unless you intend a full re-extract.

## Hospital_Data / HAMD extract

Separate from the AVEC publication path. Use this when running on the supervisor hospital interviews.

### How to run

1. Finish [Environment setup](#environment-setup) (ffmpeg is mandatory for Hospital static + audio).
2. Open [`01_extract_hospital.ipynb`](01_extract_hospital.ipynb).
3. In the setup cell, set `H.HOSPITAL_ROOT` to the dataset root, e.g. Seagate `…/Hospital_Data` or `E:/Depression/Dataset`.
4. Expected layout under that root:

```text
HOSPITAL_ROOT/
  train/          # *.mp4  (partition = this folder)
  dev/
  test/
  label.csv       # master table: 序号,性别,年龄,HAMD
  @Dataset/       # optional smoke clips
  splits/         # ignored (bogus / unused)
  train_label.csv # ignored (duplicate of full table)
  dev_label.csv   # ignored
  test_label.csv  # ignored
```

5. Run extract cells top to bottom. Optional smoke cell checks wiring; then audio → static → regions. Existing NPZs under `features_hospital/` are skipped (resume-safe).
6. Run [`02_train_hospital.ipynb`](02_train_hospital.ipynb) (not `02_train.ipynb`) for HAMD CV / blend / Test. Artifacts go to `artifacts_hospital/`.

| Item | Value |
|---|---|
| Extract notebook | [`01_extract_hospital.ipynb`](01_extract_hospital.ipynb) |
| Train notebook | [`02_train_hospital.ipynb`](02_train_hospital.ipynb) |
| Features | `win/features_hospital/{static_visual,regions,audio}/` |
| Artifacts | `win/artifacts_hospital/` |
| Label | **HAMD** from `label.csv` (not BDI-II); clip `[0, 52]` |
| Unit | 1 interview MP4 → Freeform slot; Northwind marked absent |
| CV | subject-wise 5-fold on Train∪Dev (`hospital.make_folds`) |

**Which features does train use?**

| Notebook | Index | Feature root | Target |
|---|---|---|---|
| `02_train.ipynb` | AVEC Train∪Dev / Test | `features/` | BDI-II |
| `02_train_hospital.ipynb` | Hospital train∪dev / test folders | `features_hospital/` | HAMD |

Loaders for Hospital train live in [`hospital.py`](hospital.py): `load_traindev_index`, `load_test_index`, `load_static_bundle`, `load_regional_bundle`, `make_folds`.

### Where the data loader is

All Hospital path / index / long-video extract logic lives in `[hospital.py](hospital.py)`. Edit there if the tree, labels, or sampling change:

| Function | Role |
|---|---|
| `HOSPITAL_ROOT` | Default dataset root (override in notebook setup) |
| `FEATURES_HOSPITAL_ROOT` | Feature cache (`win/features_hospital/`) |
| `ARTIFACTS_HOSPITAL_ROOT` | Train outputs (`win/artifacts_hospital/`) |
| `load_hamd_table` | Reads master `label.csv` |
| `build_hospital_index` | Scans `train`/`dev`/`test`, joins HAMD; ignores bogus splits |
| `load_traindev_index` / `load_test_index` | Train indexes for `02_train_hospital.ipynb` |
| `load_static_bundle` / `load_regional_bundle` | Load NPZs from `features_hospital/` |
| `make_folds` | Subject-wise 5-fold on Hospital Train∪Dev |
| `extract_hospital_*_sample` | Audio / static / regional writers |
| `DETECT_SCALE` | Face-detect downscale (default `0.5`) |
| `sample_frames_2fps_seek` | Static frames via ffmpeg `fps=2` |
| `decode_planned_frames_seek` | Regional 64-frame seeks |

AVEC loaders stay in `[lib.py](lib.py)` (`load_traindev_index`, `extract_static_sample`, …) and are unchanged.

### Why Hospital extract is optimized differently

AVEC clips are short; Hospital interviews are ~12 min at 1080p. Same feature _recipe_, different _I/O_:

| Step            | AVEC (`01_extract.ipynb`)                           | Hospital (`01_extract_hospital.ipynb`)                                                                       |
| --------------- | --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Static frames   | Decode every frame in OpenCV; keep those near 2 fps | **ffmpeg** `-vf fps=2` dumps only 2 fps frames (OpenCV seeks on these MP4s are too slow)                     |
| Face detect     | Full-resolution MTCNN                               | **0.5× resize**, then scale landmarks back to full-res before align (~10× faster detect; geometry unchanged) |
| Regional frames | Sequential decode until the last planned index      | **Seek** to each of the 64 planned frame indices (no full 18k-frame pass)                                    |
| Audio           | ffmpeg → wav → eGeMAPS                              | Same (just longer files)                                                                                     |

So: we still mean-pool MobileNet at 2 fps and still take 64 regional crops — we just avoid decoding/detecting every 1080p frame of a 12‑minute video.
