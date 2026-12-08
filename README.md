# Helmet Vision — Mark 2

> Real-time construction site safety monitor for helmet-mounted POV cameras.

## Overview

Helmet Vision Mark 2 is a GPU-accelerated computer vision system that watches a construction worker's point-of-view camera feed and alerts them to life-threatening hazards in real time.

The system first determines whether the worker is on an active construction site (visual scene classification), then runs a full hazard detection pipeline only when on site — eliminating false alarms in safe zones.

## Architecture

```
POV Camera (ESP32-CAM / Simulator)
        │
        ▼
[Scene Classifier]  ──── SAFE ZONE ──► Silent Standby
        │
      ON SITE
        │
        ├── Overhead Suspended Object Detector
        ├── Unguarded Edge / Ledge Detector
        ├── Approaching Vehicle Detector
        ├── Fire & Smoke Detector
        └── Risk Engine ──► Audio Alert + HUD Overlay + Incident Log
```

## Key Design Principles

- **Visual-only** — no GPS, no extra sensors, camera is the only input
- **GPU-first** — all inference on NVIDIA CUDA, RTX 4060 target hardware
- **Scene gate** — hazard detection only activates on confirmed construction sites
- **No alert fatigue** — priority system, hysteresis, cooldown timers
- **Modular hazard detectors** — each hazard is an independent module

## Structure

```
Mini_Project/
├── simulator/      ← MJPEG stream server (POV camera simulator)
├── vision/         ← Main core application
│   ├── app.py
│   ├── config.yaml
│   ├── core/
│   │   ├── capture.py
│   │   ├── scene_classifier.py
│   │   ├── detector.py
│   │   ├── hazards/
│   │   ├── risk_engine.py
│   │   ├── alerts.py
│   │   └── overlay.py
│   ├── models/
│   └── train/
├── run_simulator.sh
├── run_vision.sh
└── stop_all.sh
```

## Quick Start

```bash
# Start the POV camera simulator
./run_simulator.sh

# Start the vision safety monitor
./run_vision.sh

# Stop everything
./stop_all.sh
```

## Previous Version

The original Mark 1 prototype is preserved on the `failed-mark1` branch.
