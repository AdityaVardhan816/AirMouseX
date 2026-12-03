# AirMouse-X

Real-time accessibility-focused hand gesture air mouse using lightweight computer vision.

## Phase 1 (implemented)

- Threaded webcam capture (latest-frame, low-latency)
- FPS overlay
- YAML config loading

## Phase 2 (implemented, optional)

- Hand ROI extraction via MediaPipe Hands (optional dependency)
- ROI bounding box overlay on the main frame

## Run

```sh
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip install -e .
./.venv/bin/python -m airmouse_x.app
```

Config: `configs/default.yaml`

### Live demo (gesture model + dashboard)

1) Put a MediaPipe HandLandmarker model at `models/hand_landmarker.task` (or edit `configs/demo.yaml`).

2) Run the demo config:

```sh
./.venv/bin/python -m airmouse_x.app --config configs/demo.yaml
```

Optional: layer calibration output (from Phase 9):

```sh
./.venv/bin/python -m airmouse_x.app --config configs/demo.yaml --overlay configs/calibrated.yaml
```

Controls:

- Quit: `q` / `Esc`
- Pause: `p`
- Sensitivity: `[` / `]`
- Deadzone: `-` / `=`

### Enable hand detection (ROI)

MediaPipe is optional because it may not be available for every Python version.

1) Install:

```sh
./.venv/bin/python -m pip install mediapipe
```

1) Download a MediaPipe HandLandmarker model (`.task`) and set its path in `configs/default.yaml`.

1) Enable in `configs/default.yaml`:

```yaml
detection:
  enabled: true
  model_path: "path/to/hand_landmarker.task"
```

## Training (HaGRID gesture classifier)

This repo can train a basic image-based gesture classifier from HaGRID once you have the dataset locally.

### Download HaGRID (Kaggle)

If you’re downloading from Kaggle, you’ll need Kaggle API credentials (either `~/.kaggle/kaggle.json` or env vars).

```sh
bash scripts/download_hagrid_kaggle.sh
```

This downloads and unzips into `data/raw/hagrid/` by default.

Note: the Kaggle `kapitanov/hagrid` download contains HaGRID annotation JSONs (including hand landmarks). It does not include the full image corpus.

1) Install optional training deps:

```sh
./.venv/bin/python -m pip install -r requirements-train.txt
```

1) Prepare HaGRID into an ImageFolder layout.

If your HaGRID download is already organized as ImageFolder, this step is a passthrough. Otherwise, provide a COCO-style annotations JSON and an images directory to crop hands into per-class folders:

```sh
./.venv/bin/python scripts/prepare_hagrid.py \
  --hagrid-root data/raw/hagrid \
  --annotations /path/to/annotations.json \
  --images-root /path/to/images \
  --out data/hagrid_imagefolder \
  --split train
```

### Train from HaGRID landmarks (no images required)

If you only have the Kaggle annotations (e.g. `data/raw/hagrid/ann_train_val/*.json`), you can train a lightweight classifier directly from the provided hand landmarks:

```sh
./.venv/bin/python scripts/train_hagrid_landmark_classifier.py \
  --ann-dir data/raw/hagrid/ann_train_val \
  --out-path models/hagrid_landmark_softmax_trainval.npz \
  --epochs 12 \
  --max-samples-per-class 20000 \
  --feature rotated_plus_dists57_handedness_canonical_v2 \
  --mixed-batches
```

### Evaluate accuracy (HaGRID test split)

```sh
./.venv/bin/python scripts/eval_hagrid_landmark_classifier.py \
  --ann-dir data/raw/hagrid/ann_test \
  --model models/hagrid_landmark_softmax_trainval.npz
```

### Benchmark runtime speed (webcam)

```sh
./.venv/bin/python scripts/benchmark_runtime.py --config configs/demo.yaml --seconds 5
```

1) Train:

```sh
./.venv/bin/python scripts/train_gesture_classifier.py \
  --data-dir data/hagrid_imagefolder \
  --out-dir models/gesture_classifier \
  --model resnet18 \
  --epochs 5
```

Artifacts:

- `models/gesture_classifier/best.pt` (weights + class list)
- `models/gesture_classifier/classes.json`
- `models/gesture_classifier/train_config.json`
