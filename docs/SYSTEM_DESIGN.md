# SYSTEM_DESIGN.md

# AirMouse-X — System Design Document

---

# 1. System Overview

AirMouse-X is a real-time accessibility-focused computer vision system that converts hand gestures and finger movement into operating system cursor interactions.

The architecture is optimized for:

* Low latency
* High FPS
* CPU efficiency
* Real-time stability
* Lightweight deployment
* Accessibility customization

The system primarily uses:

* ORB feature descriptors
* FAST keypoint detectors
* Motion vector estimation
* Gesture-state interpretation
* Temporal smoothing
* Real-time cursor mapping

---

# 2. Design Goals

## Primary Goals

### G1 — Real-Time Responsiveness

Target:

* 30–60 FPS
* <35ms interaction latency

---

### G2 — Low Compute Usage

The system must run efficiently on:

* Mid-range laptops
* CPUs without dedicated GPUs
* Integrated graphics systems

---

### G3 — Accessibility-First UX

The interaction model must support:

* Reduced hand strain
* Minimal calibration
* Stable cursor behavior
* Adjustable gesture sensitivity

---

### G4 — Modular Architecture

Each component must be independently replaceable.

Example:

* ORB → SIFT
* MediaPipe → YOLO
* PyAutoGUI → Native OS APIs

without affecting the overall pipeline.

---

# 3. High-Level Architecture

```text
┌────────────────────┐
│ Webcam Input Layer │
└─────────┬──────────┘
          ↓
┌────────────────────┐
│ Frame Preprocessor │
└─────────┬──────────┘
          ↓
┌────────────────────┐
│ Hand Detection     │
│ & ROI Extraction   │
└─────────┬──────────┘
          ↓
┌────────────────────┐
│ Feature Detection  │
│ (ORB / FAST)       │
└─────────┬──────────┘
          ↓
┌────────────────────┐
│ Feature Tracking   │
│ & Motion Analysis  │
└─────────┬──────────┘
          ↓
┌────────────────────┐
│ Gesture Engine     │
└─────────┬──────────┘
          ↓
┌────────────────────┐
│ Cursor Controller  │
└─────────┬──────────┘
          ↓
┌────────────────────┐
│ OS Interaction     │
└────────────────────┘
```

---

# 4. Core Pipeline Design

# 4.1 Webcam Input Layer

## Responsibilities

* Initialize camera stream
* Handle resolution selection
* Manage frame buffering
* Maintain stable frame capture

---

## Design Decisions

### Why OpenCV VideoCapture?

Advantages:

* Cross-platform support
* Hardware compatibility
* Lightweight API
* Direct frame access

---

## Recommended Settings

| Setting      | Value                 |
| ------------ | --------------------- |
| Resolution   | 640×480 or 1280×720 |
| FPS          | 30–60                |
| Color Format | BGR                   |
| Buffer Size  | Minimal               |

---

## Optimization Strategy

* Separate capture thread
* Non-blocking reads
* Frame dropping under overload

---

# 4.2 Frame Preprocessing Layer

## Responsibilities

Prepare frames for:

* Hand detection
* Feature extraction
* Stable tracking

---

## Processing Pipeline

```text
Raw Frame
   ↓
Resize
   ↓
Horizontal Flip
   ↓
Noise Reduction
   ↓
Color Space Conversion
   ↓
Contrast Normalization
```

---

## Operations

### Resize

Reduce computational cost.

---

### Gaussian Blur

Reduces sensor noise.

Kernel:

```python
(3,3)
```

---

### CLAHE Contrast Enhancement

Improves:

* Feature visibility
* Finger edge definition
* Low-light performance

---

### Horizontal Flip

Creates mirror interaction experience.

---

# 4.3 Hand Detection Layer

## Responsibilities

* Detect hand position
* Extract hand ROI
* Estimate landmarks
* Maintain stable tracking

---

# Detection Strategy

## Primary Detector

### MediaPipe Hands

Used because:

* Lightweight
* Real-time capable
* CPU efficient
* High landmark precision

---

## Secondary Fallback

### Skin Segmentation

Fallback under MediaPipe failure.

Methods:

* HSV thresholding
* Morphological filtering
* Contour extraction

---

## ROI Extraction

After hand detection:

```text
Detected Hand
      ↓
Bounding Box Expansion
      ↓
Margin Padding
      ↓
ROI Crop
```

---

## Design Rationale

Restricting ORB/FAST operations to the hand ROI:

* Reduces compute
* Improves FPS
* Eliminates background noise
* Stabilizes descriptors

---

# 4.4 Feature Detection Layer

This is the core novelty layer.

---

# ORB Pipeline

## Why ORB?

ORB provides:

* FAST keypoint detection
* BRIEF descriptors
* Rotation invariance
* Lightweight execution
* High-speed matching

---

## ORB Configuration

| Parameter     | Value |
| ------------- | ----- |
| nfeatures     | 500   |
| scaleFactor   | 1.2   |
| nlevels       | 8     |
| edgeThreshold | 31    |
| fastThreshold | 20    |

---

## Output

ORB generates:

```text
Keypoints
Descriptors
Orientation
Feature vectors
```

---

# FAST Pipeline

## Why FAST?

FAST offers:

* Extremely fast corner detection
* Minimal CPU usage
* Excellent responsiveness

Tradeoff:

* No descriptor generation
* Lower robustness

---

## FAST Configuration

| Parameter         | Value |
| ----------------- | ----- |
| threshold         | 25    |
| nonmaxSuppression | True  |

---

# Hybrid Descriptor Pipeline

Optional advanced pipeline:

```text
FAST → Candidate Keypoints
        ↓
ORB → Descriptor Extraction
```

Advantages:

* Faster than pure ORB
* More stable than pure FAST

This becomes a major research contribution area.

---

# 4.5 Feature Tracking Layer

## Responsibilities

* Track motion across frames
* Match descriptors temporally
* Estimate directional movement

---

# Tracking Methods

## Method 1 — Descriptor Matching

```text
Frame t
Descriptors
    ↓
BFMatcher
    ↓
Frame t+1
Descriptors
```

---

## Matcher

### Brute Force Hamming Matcher

Used because:

* ORB uses binary descriptors
* Efficient for binary vectors

---

## Match Filtering

Apply:

* Distance thresholding
* Cross-check validation
* Motion consistency filtering

---

# Motion Vector Estimation

Compute:

```text
dx = x2 - x1
dy = y2 - y1
```

Aggregate:

* Mean movement
* Weighted movement
* Confidence score

---

# Optical Flow Assistance

Optional enhancement:

### Lucas-Kanade Optical Flow

Used for:

* Temporal continuity
* Stable finger tracking
* Smoother motion prediction

---

# 4.6 Cursor Mapping Engine

## Responsibilities

* Convert movement vectors into cursor coordinates
* Apply smoothing
* Handle acceleration

---

# Coordinate Mapping

## Transformation

```text
Camera Space → Screen Space
```

---

## Scaling Formula

```text
screen_x = normalized_x * screen_width
screen_y = normalized_y * screen_height
```

---

# Smoothing Pipeline

## Problem

Raw finger motion causes:

* Cursor jitter
* Micro shaking
* Unstable interaction

---

## Solutions

### Exponential Moving Average

```text
smoothed = α(new) + (1-α)(old)
```

---

### Kalman Filter

Advanced smoothing option.

Benefits:

* Predictive motion estimation
* Jitter reduction
* Stable cursor paths

---

### Dead Zone Filtering

Ignore tiny movements below threshold.

---

# 4.7 Gesture Recognition Engine

## Responsibilities

Interpret gesture states.

---

# Gesture Pipeline

```text
Landmarks
    ↓
Finger State Estimation
    ↓
Temporal State Machine
    ↓
Gesture Classification
    ↓
Action Trigger
```

---

# Supported Gestures

| Gesture      | Action          |
| ------------ | --------------- |
| Pinch        | Left Click      |
| Double Pinch | Double Click    |
| Open Palm    | Enable Tracking |
| Closed Fist  | Pause Tracking  |
| Two Fingers  | Scroll Mode     |
| Pinch Hold   | Drag            |

---

# Gesture Stability Logic

Prevent accidental triggers using:

* Time thresholds
* Multi-frame confirmation
* Cooldown periods
* Confidence scoring

---

# Gesture State Machine

```text
Idle
 ↓
Tracking
 ↓
Gesture Candidate
 ↓
Confirmed Gesture
 ↓
Action Triggered
 ↓
Cooldown
```

---

# 4.8 OS Interaction Layer

## Responsibilities

* Move cursor
* Simulate clicks
* Scroll pages
* Drag interactions

---

# Libraries

## Option 1 — PyAutoGUI

Advantages:

* Cross-platform
* Simple API

Limitations:

* Slight latency

---

## Option 2 — pynput

Advantages:

* Lower-level access
* More precise control

---

## Future Option

Native OS APIs:

* Quartz (macOS)
* Win32 API (Windows)
* X11/Wayland (Linux)

---

# 5. Performance Monitoring System

## Metrics Tracked

| Metric             | Description               |
| ------------------ | ------------------------- |
| FPS                | Processing speed          |
| Frame Latency      | End-to-end delay          |
| CPU Usage          | System load               |
| Memory Usage       | RAM consumption           |
| Gesture Accuracy   | Correct gesture detection |
| Tracking Stability | Motion consistency        |

---

# FPS Calculation

```text
FPS = 1 / frame_processing_time
```

---

# Logging System

Store:

* Session logs
* Gesture counts
* Latency reports
* Benchmark results

Formats:

* JSON
* CSV
* SQLite

---

# 6. Threading Architecture

# Proposed Thread Model

```text
Thread 1 → Webcam Capture
Thread 2 → CV Processing
Thread 3 → Cursor Control
Thread 4 → UI & Metrics
```

---

# Why Multi-Threading?

Benefits:

* Stable FPS
* Reduced UI freezing
* Better responsiveness
* Parallel processing

---

# 7. Memory Optimization

## Strategies

### Frame Reuse

Avoid repeated allocations.

---

### ROI Processing Only

Process only hand region.

---

### Descriptor Caching

Cache previous descriptors.

---

### Lightweight Data Structures

Use:

* NumPy arrays
* Minimal copies
* In-place operations

---

# 8. Failure Recovery System

# Failure Cases

| Failure             | Recovery           |
| ------------------- | ------------------ |
| Hand lost           | Reacquire ROI      |
| Camera disconnect   | Auto reconnect     |
| FPS drop            | Reduce resolution  |
| Gesture instability | Increase smoothing |

---

# Recovery Strategy

```text
Tracking Failure
      ↓
Reset State
      ↓
Re-detect Hand
      ↓
Reinitialize Tracking
```

---

# 9. Security & Privacy

## Design Principles

* No cloud processing
* Fully local inference
* No webcam uploads
* Offline operation supported

---

# Privacy Guarantees

* Frames processed locally
* No biometric storage
* No external API dependency

---

# 10. Cross-Platform Strategy

| Platform | Status    |
| -------- | --------- |
| Windows  | Supported |
| macOS    | Supported |
| Linux    | Supported |

---

# 11. Deployment Architecture

# Local Desktop Application

```text
Executable
    ↓
Embedded CV Runtime
    ↓
System Permissions
    ↓
Real-Time Execution
```

---

# Packaging Tools

| Tool        | Purpose               |
| ----------- | --------------------- |
| PyInstaller | Standalone executable |
| Briefcase   | Native desktop apps   |
| Docker      | Benchmark environment |

---

# 12. Research Benchmark Architecture

# Benchmark Modes

| Mode                  | Purpose              |
| --------------------- | -------------------- |
| ORB-only              | Descriptor benchmark |
| FAST-only             | Speed benchmark      |
| Hybrid                | Stability benchmark  |
| Optical Flow Assisted | Smoothness benchmark |

---

# Benchmark Outputs

| Metric   | Description          |
| -------- | -------------------- |
| FPS      | Speed                |
| Accuracy | Gesture correctness  |
| Jitter   | Cursor stability     |
| Drift    | Tracking consistency |
| CPU Load | Efficiency           |

---

# 13. Future Extensible Architecture

The architecture supports:

* ML gesture models
* Reinforcement learning adaptation
* Multi-hand support
* 3D tracking
* Eye-tracking integration
* Browser control
* AR interaction

---

# 14. Final System Philosophy

AirMouse-X is intentionally designed around:

* Lightweight computer vision
* Efficient descriptor engineering
* Accessibility-first interaction
* Real-time responsiveness
* Modular research experimentation

Rather than depending entirely on large deep learning inference systems, the project explores how classical computer vision can st
