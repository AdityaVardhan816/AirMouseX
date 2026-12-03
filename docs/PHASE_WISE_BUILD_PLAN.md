# PHASE_WISE_BUILD_PLAN.md

# AirMouse-X — End-to-End Engineering & Research Execution Roadmap

---

# 1. Roadmap Philosophy

AirMouse-X is not a single-step implementation.

It is a staged real-time systems engineering project involving:

* computer vision
* tracking systems
* gesture interaction
* accessibility UX
* benchmarking
* optimization
* deployment
* research experimentation

The roadmap is intentionally incremental.

Each phase:

* isolates complexity
* validates assumptions
* benchmarks performance
* minimizes debugging chaos

---

# 2. Master Roadmap Overview

```text
Phase 0 → Environment & Repo Setup
Phase 1 → Webcam + Frame Pipeline
Phase 2 → Hand Detection & ROI Extraction
Phase 3 → ORB / FAST Descriptor Engine
Phase 4 → Motion Tracking System
Phase 5 → Cursor Mapping Engine
Phase 6 → Gesture Recognition Engine
Phase 7 → Smoothing & Stability Optimization
Phase 8 → Training & Model Export
Phase 9 → Accessibility Calibration System
Phase 10 → UI/UX Dashboard
```

---

# 3. Phase 0 — Environment & Repository Setup

# Objective

Create a stable engineering foundation.

---

# Goals

* Initialize repository
* Define architecture
* Configure environment
* Set up linting/testing
* Establish benchmark tooling

---

# Deliverables

## Repository Structure

```text
src/
tests/
docs/
configs/
scripts/
```

---

## Dependency Management

Install:

* OpenCV
* MediaPipe
* NumPy
* PyAutoGUI
* pynput
* psutil
* pytest

---

## Config System

Implement:

```yaml
camera:
  resolution: 720p
  fps: 30

tracking:
  smoothing: true
```

---

# Validation Criteria

| Check          | Requirement  |
| -------------- | ------------ |
| Repo structure | Clean        |
| Dependencies   | Reproducible |
| Config loading | Functional   |
| CI pipeline    | Working      |

---

# Risks

| Risk                 | Mitigation           |
| -------------------- | -------------------- |
| Dependency conflicts | Virtual environments |
| OpenCV issues        | Version pinning      |

---

# Complexity

Low

---

# 4. Phase 1 — Webcam + Frame Pipeline

# Objective

Build a stable real-time frame acquisition system.

---

# Goals

* Webcam initialization
* Stable frame retrieval
* FPS tracking
* Threaded capture pipeline

---

# Features

## Webcam Capture

Support:

* USB webcams
* laptop webcams
* multiple resolutions

---

## Frame Buffering

Implement:

* capture thread
* frame queue
* non-blocking retrieval

---

## FPS Measurement

Real-time metrics overlay.

---

# Deliverables

| Deliverable          | Status   |
| -------------------- | -------- |
| Stable webcam stream | Required |
| FPS overlay          | Required |
| Capture thread       | Required |
| Frame queue system   | Required |

---

# Validation

| Metric           | Goal       |
| ---------------- | ---------- |
| Stable FPS       | 30+        |
| Frame drops      | Minimal    |
| Webcam reconnect | Functional |

---

# Risks

* camera disconnects
* frame buffering delays
* blocking IO

---

# Complexity

Low-Medium

---

# 5. Phase 2 — Hand Detection & ROI Extraction

# Objective

Detect hand region efficiently.

---

# Goals

* integrate MediaPipe Hands
* detect landmarks
* generate ROI crops
* stabilize detection

---

# Key Tasks

## Landmark Extraction

Track:

* fingertips
* palm center
* hand orientation

---

## ROI Generation

Crop only:

* hand region

to reduce compute.

---

## Detection Confidence

Track:

* hand visibility
* confidence score

---

# Deliverables

| Deliverable        | Required |
| ------------------ | -------- |
| Hand detector      | Yes      |
| ROI extraction     | Yes      |
| Landmark overlay   | Yes      |
| Confidence metrics | Yes      |

---

# Validation

| Metric              | Goal   |
| ------------------- | ------ |
| Detection accuracy  | >90%   |
| Reacquisition speed | Fast   |
| ROI stability       | Stable |

---

# Risks

| Risk               | Mitigation          |
| ------------------ | ------------------- |
| Low light          | CLAHE preprocessing |
| Background clutter | ROI isolation       |
| Occlusion          | Reacquisition logic |

---

# Complexity

Medium

---

# 6. Phase 3 — ORB / FAST Descriptor Engine

# Objective

Implement lightweight feature extraction.

This is the core research phase.

---

# Goals

* ORB keypoint extraction
* FAST corner detection
* descriptor generation
* descriptor visualization
* descriptor benchmarking

---

# Key Tasks

## ORB Pipeline

Implement:

* keypoint extraction
* BRIEF descriptors
* orientation estimation

---

## FAST Pipeline

Implement:

* corner detection
* non-max suppression

---

## Visualization

Overlay:

* tracked points
* descriptor density
* motion vectors

---

# Deliverables

| Deliverable        | Required |
| ------------------ | -------- |
| ORB extractor      | Yes      |
| FAST extractor     | Yes      |
| Descriptor overlay | Yes      |
| Benchmark metrics  | Yes      |

---

# Benchmark Metrics

| Metric               | Goal      |
| -------------------- | --------- |
| ORB FPS              | High      |
| FAST FPS             | Very high |
| Descriptor stability | Measured  |
| CPU usage            | Tracked   |

---

# Validation

Test under:

* rapid movement
* low light
* rotation
* blur

---

# Risks

| Risk                   | Mitigation         |
| ---------------------- | ------------------ |
| Descriptor instability | Temporal filtering |
| Excessive keypoints    | ROI restriction    |

---

# Complexity

High

---

# 7. Phase 4 — Motion Tracking System

# Objective

Track feature movement across frames.

---

# Goals

* descriptor matching
* motion vector estimation
* temporal consistency
* drift reduction

---

# Key Tasks

## BFMatcher Integration

Use:

* Hamming distance
* cross-check filtering

---

## Motion Estimation

Compute:

```text
dx, dy
```

from matched features.

---

## Optical Flow Support

Optional:

* Lucas-Kanade tracking

---

# Deliverables

| Deliverable        | Required |
| ------------------ | -------- |
| Motion vectors     | Yes      |
| Descriptor matcher | Yes      |
| Tracking overlay   | Yes      |
| Drift metrics      | Yes      |

---

# Validation

| Metric            | Goal      |
| ----------------- | --------- |
| Drift             | Minimal   |
| Motion continuity | Stable    |
| Tracking FPS      | Real-time |

---

# Risks

| Risk               | Mitigation          |
| ------------------ | ------------------- |
| Feature loss       | Reacquisition logic |
| Drift accumulation | Confidence resets   |

---

# Complexity

High

---

# 8. Phase 5 — Cursor Mapping Engine

# Objective

Convert motion into usable cursor movement.

---

# Goals

* coordinate normalization
* screen mapping
* cursor acceleration
* dead zones

---

# Key Tasks

## Coordinate Transformation

Map:

```text
Camera space → screen space
```

---

## Cursor Sensitivity

Configurable:

* speed
* acceleration
* damping

---

## Jitter Reduction

Initial smoothing.

---

# Deliverables

| Deliverable          | Required |
| -------------------- | -------- |
| Cursor movement      | Yes      |
| Screen scaling       | Yes      |
| Dead zones           | Yes      |
| Sensitivity controls | Yes      |

---

# Validation

| Metric            | Goal      |
| ----------------- | --------- |
| Cursor smoothness | High      |
| Responsiveness    | Real-time |
| Drift             | Low       |

---

# Risks

| Risk            | Mitigation      |
| --------------- | --------------- |
| Cursor jitter   | EMA filtering   |
| Oversensitivity | Dynamic scaling |

---

# Complexity

High

---

# 9. Phase 6 — Gesture Recognition Engine

# Objective

Implement interaction gestures.

---

# Goals

Support:

* click
* drag
* scroll
* pause
* activation

---

# Key Tasks

## Gesture State Machine

Implement:

```text
Idle
Tracking
Gesture Candidate
Confirmed
Cooldown
```

---

## Gesture Confidence

Multi-frame validation.

---

## Gesture Timing

Prevent accidental triggers.

---

# Deliverables

| Deliverable       | Required |
| ----------------- | -------- |
| Click gesture     | Yes      |
| Scroll gesture    | Yes      |
| Drag gesture      | Yes      |
| Gesture cooldowns | Yes      |

---

# Validation

| Metric           | Goal  |
| ---------------- | ----- |
| Gesture accuracy | >92%  |
| False positives  | Low   |
| Gesture latency  | <50ms |

---

# Risks

| Risk              | Mitigation               |
| ----------------- | ------------------------ |
| False triggers    | Multi-frame confirmation |
| Gesture confusion | Confidence thresholds    |

---

# Complexity

High

---

# 10. Phase 7 — Smoothing & Stability Optimization

# Objective

Create production-grade cursor feel.

---

# Goals

* remove jitter
* stabilize tracking
* improve fluidity
* reduce fatigue

---

# Key Tasks

## EMA Smoothing

Implement exponential averaging.

---

## Kalman Filtering

Advanced predictive smoothing.

---

## Confidence Weighting

Reduce unstable movement influence.

---

# Deliverables

| Deliverable          | Required |
| -------------------- | -------- |
| EMA smoothing        | Yes      |
| Kalman option        | Yes      |
| Confidence smoothing | Yes      |
| Jitter metrics       | Yes      |

---

# Validation

| Metric           | Goal        |
| ---------------- | ----------- |
| Jitter reduction | Significant |
| Cursor feel      | Smooth      |
| Stability        | High        |

---

# Risks

| Risk           | Mitigation          |
| -------------- | ------------------- |
| Over-smoothing | Adaptive damping    |
| Added latency  | Lightweight filters |

---

# Complexity

Very High

---

# 11. Phase 8 — Training & Model Export

# Objective

Train the required models from HaGRID and export them as runtime-ready artifacts.

This phase exists to ensure model training is not an afterthought: it must be reproducible, validated, and produce files that the application can load directly.

---

# Inputs

Primary dataset:

* HaGRID (Hand Gesture Recognition)

Supported local formats:

* Kaggle annotations-only download (`ann_train_val/*.json`, includes hand landmarks)
* Optional: full images + bounding boxes (if you acquire the image corpus separately)

---

# Goals

* train gesture classification models (at least one end-to-end path)
* validate training run quality (basic accuracy sanity checks)
* export artifacts into `models/` with metadata for reproducible inference

---

# Deliverables

## A) Landmark-based gesture classifier (immediate)

Train directly from HaGRID landmark annotations (no images required).

Artifacts (example names):

* `models/hagrid_landmark_softmax_trainval.npz`

Contents:

* weights/biases
* ordered class list
* feature definition (so inference matches training)

## B) Image-based gesture classifier (optional)

If the HaGRID image corpus is available locally:

* prepare an ImageFolder dataset (cropped hands per gesture)
* train a compact CNN classifier

Artifacts (example names):

* `models/gesture_classifier/best.pt`
* `models/gesture_classifier/classes.json`
* `models/gesture_classifier/train_config.json`

## C) Clear “model inventory” contract

Define exactly which file paths are expected at runtime and how to load them.

---

# Validation

Minimum checks:

* training script runs end-to-end on a small subset (e.g. `ann_subsample`)
* exported artifact loads successfully
* basic held-out accuracy is better than random chance

---

# Complexity

Medium

---

# 12. Phase 9 — Accessibility Calibration System

# Objective

Personalize interaction.

---

# Goals

* sensitivity calibration
* dominant hand selection
* movement range adaptation
* fatigue reduction

---

# Features

| Feature            | Purpose           |
| ------------------ | ----------------- |
| Sensitivity slider | Cursor speed      |
| Hold duration      | Click reliability |
| Dead zone control  | Stability         |
| Motion scaling     | Comfort           |

---

# Deliverables

| Deliverable           | Required |
| --------------------- | -------- |
| Calibration wizard    | Yes      |
| Saved profiles        | Yes      |
| Accessibility presets | Yes      |

---

# Validation

* user comfort
* ease of setup
* reduced fatigue

---

# Complexity

Medium

---

# 13. Phase 10 — UI/UX Dashboard

# Objective

Create usable accessibility UI.

---

# Goals

* real-time metrics
* calibration controls
* gesture indicators
* system controls

---

# UI Components

| Component            | Purpose           |
| -------------------- | ----------------- |
| FPS display          | Monitoring        |
| Gesture label        | Feedback          |
| Tracking confidence  | Stability insight |
| Calibration controls | Accessibility     |
| Pause button         | Safety            |

---

# Deliverables

| Deliverable            | Required |
| ---------------------- | -------- |
| Real-time dashboard    | Yes      |
| Config UI              | Yes      |
| Accessibility controls | Yes      |

---

## Built-in Benchmarking (within the Dashboard)

Benchmarking is implemented as part of the dashboard experience (not a separate phase):

* FPS
* CPU usage
* jitter/drift indicators
* gesture event rate / confidence (where applicable)

---

# Complexity

Medium

---

# 14. Suggested Timeline

| Phase      | Estimated Duration |
| ---------- | ------------------ |
| Phase 0–1 | 2–4 days          |
| Phase 2    | 4–7 days          |
| Phase 3    | 1–2 weeks         |
| Phase 4    | 1–2 weeks         |
| Phase 5    | 4–7 days          |
| Phase 6    | 1 week             |
| Phase 7    | 1–2 weeks         |
| Phase 8    | 3–7 days          |
| Phase 9    | 3–5 days          |
| Phase 10   | 3–7 days          |

---

# 15. Recommended Development Order

# Critical Rule

DO NOT:

* build gestures before tracking stability
* optimize UI before cursor feel
* add advanced ML before benchmarking baseline pipelines

---

# Correct Engineering Order

```text
Stable frames
    ↓
Reliable hand detection
    ↓
Descriptor extraction
    ↓
Tracking stability
    ↓
Smooth cursor movement
    ↓
Gesture interaction
    ↓
Accessibility refinement
    ↓
Dashboard + calibration
```

---

# 16. Final Build Philosophy

AirMouse-X should evolve like:

* a production system
* a research platform
* a real-time engine
* an accessibility product

Every phase should:

* benchmark performance
* reduce latency
* improve stability
* maintain modularity
* preserve accessibility focus

The project succeeds when it delivers:

* smooth interaction
* reliable gesture control
* low-latency tracking
* measura
