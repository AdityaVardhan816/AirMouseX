# AGENT_INSTRUCTIONS.md

# AirMouse-X — Autonomous Engineering Execution Guide

---

# 1. Mission

You are building:

> AirMouse-X — a real-time accessibility-focused hand gesture air mouse using lightweight computer vision techniques.

The primary engineering objective is:

* Ultra-low latency
* High FPS
* CPU-efficient tracking
* Stable cursor control
* Accessibility-first interaction
* Research-grade benchmarking

The system is NOT a toy demo.

It must behave like:

* Production software
* Research platform
* Accessibility technology
* Real-time CV engine

---

# 2. Engineering Philosophy

This repository follows:

## Core Principles

### P1 — Performance First

Every architectural decision must consider:

* FPS
* CPU usage
* Memory allocation
* Latency
* Frame stability

Avoid unnecessary abstraction layers.

---

### P2 — Real-Time Constraints Matter

This is NOT:

* A batch ML project
* Offline inference pipeline
* Notebook experiment

This IS:

* A continuously running low-latency system

All code must respect frame-time budgets.

---

### P3 — Modular Replaceability

Every subsystem must be independently replaceable.

Examples:

* ORB ↔ SIFT
* MediaPipe ↔ YOLO
* PyAutoGUI ↔ Native APIs

Avoid tightly coupled implementations.

---

### P4 — Accessibility Over Fancy Features

Prioritize:

* Stability
* Smoothness
* Reliability
* Predictability

NOT:

* Excessive animations
* Overcomplicated UX
* Heavy inference systems

---

### P5 — Benchmark Everything

Every major pipeline change should measure:

* FPS
* CPU usage
* Gesture latency
* Tracking drift
* Stability

If performance regresses:

* reject the implementation

---

# 3. Repository Structure

```text
airmouse-x/
│
├── README.md
├── requirements.txt
├── setup.py
├── pyproject.toml
├── .gitignore
├── LICENSE
│
├── configs/
│   ├── default.yaml
│   ├── gestures.yaml
│   └── calibration.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── benchmarks/
│   └── logs/
│
├── docs/
│   ├── PRD.md
│   ├── SYSTEM_DESIGN.md
│   ├── RESEARCH.md
│   └── BENCHMARKS.md
│
├── src/
│   ├── capture/
│   ├── preprocessing/
│   ├── detection/
│   ├── descriptors/
│   ├── tracking/
│   ├── gestures/
│   ├── smoothing/
│   ├── control/
│   ├── benchmarking/
│   ├── ui/
│   ├── logging/
│   └── utils/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── latency/
│   └── stress/
│
├── scripts/
│   ├── benchmark.py
│   ├── calibrate.py
│   ├── train_gesture_model.py
│   └── collect_metrics.py
│
└── notebooks/
    ├── orb_analysis.ipynb
    ├── descriptor_benchmark.ipynb
    └── gesture_experiments.ipynb
```

---

# 4. Mandatory Technical Constraints

# 4.1 Performance Constraints

| Metric        | Target        |
| ------------- | ------------- |
| FPS           | 45+ preferred |
| Latency       | <35ms         |
| CPU Usage     | <40%          |
| Frame Drops   | Minimal       |
| Gesture Delay | <50ms         |

---

# 4.2 Code Constraints

## Avoid

* Monolithic files
* Blocking operations
* Excessive copies
* Redundant conversions
* Nested callback chaos

---

## Prefer

* Functional isolation
* Lightweight objects
* NumPy vectorization
* Explicit pipelines
* Thread-safe queues

---

# 4.3 Real-Time Constraints

Never:

* Load models repeatedly
* Allocate massive arrays per frame
* Perform unnecessary deep copies
* Run expensive visualizations in main loop

---

# 5. Branching Strategy

# Main Branches

| Branch     | Purpose                 |
| ---------- | ----------------------- |
| main       | Stable production-ready |
| dev        | Active integration      |
| research   | Experimental CV ideas   |
| benchmarks | Performance experiments |

---

# Feature Branch Naming

```text
feature/orb-tracker
feature/gesture-engine
feature/kalman-smoothing
feature/native-macos-control
```

---

# Hotfix Naming

```text
hotfix/fps-drop
hotfix/cursor-jitter
hotfix/camera-leak
```

---

# 6. Commit Standards

# Commit Style

```text
feat: add ORB descriptor matcher
fix: resolve cursor jitter under low light
perf: reduce frame preprocessing latency
refactor: modularize gesture state machine
benchmark: add FAST vs ORB FPS comparison
```

---

# Commit Rules

Every commit must:

* compile
* run
* avoid breaking main loop
* pass relevant tests

Never commit:

* broken pipelines
* unused experiments
* temporary debug logic

---

# 7. Development Workflow

# Standard Engineering Flow

```text
Problem Definition
       ↓
Research
       ↓
Prototype
       ↓
Benchmark
       ↓
Integrate
       ↓
Stress Test
       ↓
Document
```

---

# Example Workflow

```text
Implement ORB tracking
      ↓
Measure FPS
      ↓
Measure drift
      ↓
Compare FAST
      ↓
Integrate best pipeline
```

---

# 8. Module Responsibilities

# 8.1 Capture Module

Path:

```text
src/capture/
```

Responsibilities:

* Webcam initialization
* Frame retrieval
* Buffer management
* FPS stabilization

Must NOT:

* contain gesture logic
* contain tracking logic

---

# 8.2 Preprocessing Module

Responsibilities:

* Resize
* Denoising
* CLAHE
* Frame normalization

Must remain:

* lightweight
* stateless

---

# 8.3 Detection Module

Responsibilities:

* Hand detection
* ROI extraction
* Landmark estimation

Must support:

* MediaPipe
* fallback detectors

---

# 8.4 Descriptor Module

Responsibilities:

* ORB extraction
* FAST extraction
* Descriptor generation
* Feature scoring

This is a critical research module.

Keep experiments isolated and benchmarked.

---

# 8.5 Tracking Module

Responsibilities:

* Feature matching
* Motion vectors
* Drift correction
* Temporal consistency

---

# 8.6 Gesture Module

Responsibilities:

* Gesture classification
* State machine management
* Multi-frame validation

Must avoid:

* accidental triggers
* noisy classification

---

# 8.7 Control Module

Responsibilities:

* Cursor movement
* Click actions
* Scroll injection

Must:

* isolate OS-specific logic
* support abstraction layer

---

# 8.8 Benchmark Module

Responsibilities:

* FPS measurement
* CPU metrics
* Latency reports
* Comparative analysis

Every benchmark should export:

* JSON
* CSV
* visual graphs

---

# 9. Benchmarking Rules

# Every Major PR Must Include

| Requirement             | Mandatory |
| ----------------------- | --------- |
| FPS metrics             | Yes       |
| CPU usage               | Yes       |
| Stability analysis      | Yes       |
| Drift comparison        | Yes       |
| Before/After comparison | Yes       |

---

# Benchmark Conditions

Benchmark under:

* Low light
* Background clutter
* Fast hand movement
* Occlusion
* Long sessions

---

# 10. Coding Standards

# Python Style

Use:

* PEP8
* Type hints
* Docstrings
* Small functions

---

# Function Example

```python
def compute_motion_vector(
    previous_points: np.ndarray,
    current_points: np.ndarray
) -> Tuple[float, float]:
    """Compute averaged motion vector between frames."""
```

---

# Naming Conventions

| Type      | Style      |
| --------- | ---------- |
| Classes   | PascalCase |
| Functions | snake_case |
| Constants | UPPER_CASE |
| Variables | snake_case |

---

# 11. Logging Rules

# Logging Levels

| Level    | Usage                |
| -------- | -------------------- |
| DEBUG    | Descriptor internals |
| INFO     | Pipeline status      |
| WARNING  | FPS degradation      |
| ERROR    | Tracking failures    |
| CRITICAL | Camera failure       |

---

# Logging Requirements

Every module must:

* produce meaningful logs
* avoid log spam
* support performance debugging

---

# 12. Testing Requirements

# Required Test Types

| Test                   | Mandatory |
| ---------------------- | --------- |
| Unit Tests             | Yes       |
| Integration Tests      | Yes       |
| Stress Tests           | Yes       |
| FPS Tests              | Yes       |
| Gesture Accuracy Tests | Yes       |

---

# Critical Test Cases

## Tracking

* Fast motion
* Motion blur
* Hand disappearance
* Partial occlusion

---

## Gesture

* False positives
* Rapid gesture switching
* Accidental pinch

---

## Performance

* Long-duration runtime
* CPU overload
* Memory leaks

---

# 13. UI/UX Rules

# UX Philosophy

Accessibility first.

The UI must:

* stay minimal
* remain readable
* expose calibration clearly
* avoid clutter

---

# Required UI Components

| Component          | Purpose                |
| ------------------ | ---------------------- |
| FPS Counter        | Performance visibility |
| Tracking Indicator | Confidence feedback    |
| Gesture Status     | Current action         |
| Calibration Panel  | Sensitivity tuning     |
| Pause Toggle       | Accessibility control  |

---

# 14. Research Expectations

# Research Contributions Expected

## R1

ORB vs FAST latency comparison.

---

## R2

Descriptor robustness under motion blur.

---

## R3

Hybrid descriptor pipeline evaluation.

---

## R4

Jitter reduction analysis.

---

# Research Deliverables

Produce:

* charts
* benchmark tables
* experimental logs
* methodology documentation

---

# 15. Performance Optimization Rules

# Priority Order

```text
Latency
   ↓
Stability
   ↓
FPS
   ↓
Visual polish
```

---

# Optimization Checklist

Before merging:

* profile execution
* inspect bottlenecks
* minimize copies
* benchmark descriptor extraction
* measure end-to-end latency

---

# 16. Anti-Patterns

# NEVER DO

## A1

Run heavy deep-learning inference every frame unnecessarily.

---

## A2

Block main processing loop.

---

## A3

Couple UI with tracking internals.

---

## A4

Hardcode gesture thresholds.

Use configuration files.

---

## A5

Ignore benchmark regressions.

---

# 17. Documentation Standards

# Every Major Module Must Include

* purpose
* architecture
* input/output format
* dependencies
* benchmarks
* known limitations

---

# README Requirements

README must include:

* installation
* architecture overview
* benchmarks
* demo GIFs
* usage guide
* calibration guide
* troubleshooting

---

# 18. Deployment Rules

# Supported Platforms

| Platform | Priority |
| -------- | -------- |
| Windows  | High     |
| macOS    | High     |
| Linux    | Medium   |

---

# Packaging Requirements

The application should:

* launch with one executable
* request camera permissions properly
* support offline execution
* minimize dependency conflicts

---

# 19. Success Criteria

# Technical Success

| Goal             | Target   |
| ---------------- | -------- |
| Stable Tracking  | Achieved |
| Smooth Cursor    | Achieved |
| Low Latency      | <35ms    |
| Gesture Accuracy | >92%     |
| CPU Efficiency   | High     |

---

# Research Success

| Goal                       | Expected  |
| -------------------------- | --------- |
| Novel Benchmarking         | Yes       |
| Descriptor Analysis        | Yes       |
| Accessibility Contribution | Yes       |
| Publishable Results        | Preferred |

---

# 20. Final Engineering Principle

AirMouse-X is fundamentally about proving that:

> Carefully engineered lightweight computer vision systems can still compete with heavy AI pipelines in real-time human-computer interaction.

Build for:

* responsiveness
* reliability
* accessibility
* scientific rigor
* maintainability
* measurable performance

Every subsystem should be:

* benchmarked
* modular
* replaceable
* optimized
* documented
