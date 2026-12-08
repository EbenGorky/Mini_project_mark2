# Helmet Vision Mark 2 — Development Plan

## Objective

Build a real-time construction site safety monitor for a helmet-mounted POV camera.
The system must:
1. Determine if the worker is on a construction site (visual scene classification)
2. Only run hazard detection when on site — no false alarms in safe zones
3. Detect life-threatening hazards and alert the worker instantly via audio + HUD
4. Run entirely on GPU (RTX 4060, 8GB VRAM) — no CPU-bound bottlenecks
5. Simulate the POV camera via a local MJPEG stream server for development/testing

---

## Architecture

```
POV Camera (ESP32-CAM / Simulator at localhost:4000/stream)
        │
        ▼  (GPU frame decode)
[Scene Classifier]  ──── SAFE ZONE ──► Silent Standby mode
        │
      ON SITE (confirmed after 10 consecutive positive reads)
        │
        ├── [Overhead Detector]   → Suspended objects above worker's head
        ├── [Edge Detector]       → Unguarded ledges, open floor holes
        ├── [Vehicle Detector]    → Approaching forklifts, trucks, machinery
        ├── [Fire/Smoke Detector] → Fire and smoke detection
        └── [Risk Engine]
                │
                ├── Priority ranking (HIGH > MEDIUM > LOW)
                ├── Hysteresis (slow to activate, slow to deactivate)
                ├── Cooldown timers (no alert fatigue)
                ├── Audio alert via laptop speaker
                ├── HUD overlay (OpenCV window)
                └── Incident log (CSV + annotated snapshots)
```

---

## Folder Structure

```
Mini_Project/
├── simulator/                  ← POV camera simulator (MJPEG stream server)
│   ├── server.py               ← HTTP MJPEG server at localhost:4000
│   ├── videos/                 ← Test video files (construction POV footage)
│   └── static/                 ← Web controls page
│
├── vision/                     ← Main core application
│   ├── app.py                  ← Entrypoint
│   ├── config.yaml             ← All tunable parameters
│   ├── requirements.txt
│   ├── core/
│   │   ├── __init__.py
│   │   ├── capture.py          ← GPU-friendly MJPEG stream reader (threaded)
│   │   ├── scene_classifier.py ← On-site / safe-zone visual gate
│   │   ├── detector.py         ← YOLO hazard detection (GPU)
│   │   ├── hazards/
│   │   │   ├── __init__.py
│   │   │   ├── overhead.py     ← Suspended object detection
│   │   │   ├── edges.py        ← Unguarded edge / ledge detection
│   │   │   ├── vehicles.py     ← Approaching vehicle detection
│   │   │   └── fire_smoke.py   ← Fire and smoke detection
│   │   ├── risk_engine.py      ← Priority ranking + alert logic
│   │   ├── alerts.py           ← Audio (laptop speaker) + CSV/snapshot logging
│   │   └── overlay.py          ← HUD rendering (OpenCV)
│   ├── models/                 ← Trained model weights (.pt files)
│   └── train/
│       ├── train_scene_classifier.py   ← Scene classifier training script
│       └── datasets/                   ← Downloaded training data
│
├── run_simulator.sh            ← Start the MJPEG stream simulator
├── run_vision.sh               ← Start the vision safety monitor
├── stop_all.sh                 ← Kill everything
├── README.md
└── PLAN.md                     ← This file
```

---

## Build Phases

### Phase 0 — Git & Project Setup ✅
- [x] Move Mark 1 code to `failed-mark1` branch
- [x] Clean `main` branch
- [x] Write README.md and PLAN.md

---

### Phase 1 — Scene Classifier (The Gate)

**Goal:** Visually determine if the worker is on a construction site or in a safe zone.

**Approach:**
- Download construction site image datasets (Roboflow / Kaggle)
- Fine-tune MobileNetV3-Large on RTX 4060
- Binary classification: `ON_SITE` / `SAFE_ZONE`
- Hysteresis: 10 consecutive confident reads (>85%) to switch mode
- Runs every 30 frames (~1 second at 30fps) — minimal GPU cost

**Training Data Sources:**
- Construction site scene images (Roboflow Universe)
- Indoor/outdoor safe zone images (offices, canteens, car parks)
- Target: ~5000 images per class minimum

**Output:** `vision/models/scene_classifier.pt`

**States:**
```
STANDBY   → Safe zone confirmed. System silent. Minimal processing.
ENTERING  → Transitioning. Accumulating confidence reads.
ACTIVE    → Construction site confirmed. Full hazard pipeline running.
```

---

### Phase 2 — Streaming Simulator

**Goal:** Simulate the helmet POV camera for development and testing.

**What it does:**
- Serves video files as MJPEG stream at `http://localhost:4000/stream`
- Web controls page at `http://localhost:4000/` (play, pause, reset, switch video)
- Loops video playback
- Supports multiple video files selectable from the web UI

**Tech:** Python `http.server` + OpenCV video decode → MJPEG encode → HTTP multipart

---

### Phase 3 — Core Vision App

**Goal:** Main application that reads the stream and runs the full pipeline.

**Key design decisions:**
- Threaded frame capture (dedicated thread, always latest frame, no queue buildup)
- All inference on CUDA — `device='cuda:0'`
- Frame decode on GPU where OpenCV CUDA supports it
- Scene classifier runs every 30 frames
- Hazard detectors run every frame when ON_SITE
- Target: >60 FPS end-to-end on RTX 4060

**HUD Elements:**
- Top bar: Mode (STANDBY / ACTIVE), FPS, inference time, stream source
- Alert banner: Current highest-priority hazard message
- Hazard overlays: Bounding boxes, danger zone polygons
- Bottom bar: Stream URL, connection status

---

### Phase 4 — Hazard Detectors

#### 4.1 Overhead Suspended Object Detector
- Detect objects hanging above the worker's head (loads, beams, hooks)
- Alert if object is in the upper portion of frame and moving/unstable
- Model: YOLOv8 fine-tuned on construction overhead hazards

#### 4.2 Unguarded Edge / Ledge Detector
- Detect open floor edges, holes, drop-offs in the worker's path
- Semantic segmentation approach (depth discontinuity + edge geometry)
- Alert escalates as worker approaches the edge (lower in frame = closer)

#### 4.3 Approaching Vehicle Detector
- Detect forklifts, dumpers, excavators, trucks moving toward the worker
- Track velocity vector — alert only if moving toward camera
- Model: YOLOv8 with ByteTrack for motion direction

#### 4.4 Fire & Smoke Detector
- Pre-trained fire/smoke detection model (publicly available)
- Alert immediately on any fire or smoke detection — no hysteresis delay
- Highest priority alert in the risk engine

---

### Phase 5 — Risk Engine & Alerts

**Priority order (highest to lowest):**
1. CRITICAL — Fire / Smoke (immediate audio alarm)
2. HIGH — Worker about to fall (edge breach)
3. HIGH — Overhead load directly above
4. HIGH — Vehicle on collision course
5. MEDIUM — Overhead load nearby
6. MEDIUM — Vehicle in vicinity
7. LOW — On site, no immediate hazard (silent)

**Alert rules:**
- Only one alert at a time (highest priority wins)
- Audio cooldown: 5 seconds between same-type alerts
- De-escalation: 10 consecutive clear frames before downgrading risk
- Snapshots saved on every HIGH/CRITICAL event

---

## Hardware Target

| Component | Spec |
|---|---|
| GPU | NVIDIA RTX 4060, 8GB VRAM |
| CPU | Used only for I/O and orchestration |
| Audio | Laptop built-in speaker (`pw-play` / `paplay`) |
| Camera (dev) | Localhost MJPEG simulator |
| Camera (prod) | ESP32-CAM over Wi-Fi MJPEG |

---

## Key Parameters (config.yaml)

| Parameter | Default | Description |
|---|---|---|
| `scene.check_every_n_frames` | 30 | How often to run scene classifier |
| `scene.confidence_threshold` | 0.85 | Min confidence to count as a vote |
| `scene.activation_votes` | 10 | Votes needed to switch to ON_SITE |
| `scene.deactivation_votes` | 10 | Votes needed to switch to STANDBY |
| `detection.confidence_threshold` | 0.40 | Min YOLO detection confidence |
| `risk.fire_smoke_immediate` | true | Fire/smoke bypasses all debounce |
| `alerts.audio_cooldown_sec` | 5.0 | Min seconds between same alert type |
| `alerts.save_snapshots` | true | Save annotated frames on HIGH events |
| `stream.url` | localhost:4000/stream | Default stream source |
