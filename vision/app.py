#!/usr/bin/env python3
"""
Helmet Vision Mark 2 — Main Application
Real-time construction site safety monitor for helmet-mounted POV cameras.

Usage:
    python app.py                          # Connect to simulator at localhost:4000
    python app.py --url http://IP:81/stream  # Connect to ESP32-CAM
    python app.py --video path/to/file.mp4   # Use a local video file
    python app.py --force-active             # Skip scene gate (testing)
    python app.py --headless --duration 10   # Headless test run
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Wayland / X11 compatibility
if "WAYLAND_DISPLAY" in os.environ and not os.environ.get("DISPLAY"):
    os.environ["DISPLAY"] = ":0"
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false;qt.qpa.*=false")

import cv2
import yaml

from core.capture          import StreamCapture, StreamState
from core.scene_classifier import SceneClassifier, SiteMode
from core.risk_engine      import RiskEngine, AlertOutput, RiskLevel
from core.alerts           import AlertManager
from core.overlay          import OverlayUI

# Hazard detectors
from core.hazards.overhead   import OverheadDetector
from core.hazards.edges      import EdgeDetector
from core.hazards.vehicles   import VehicleDetector
from core.hazards.fire_smoke import FireSmokeDetector


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    if not os.path.isfile(path):
        print(f"[WARN] Config not found: {path}. Using defaults.")
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Helmet Vision Mark 2")
    p.add_argument("--url",          type=str,   default=None,
                   help="Stream URL (default: http://localhost:4000/stream)")
    p.add_argument("--video",        type=str,   default=None,
                   help="Local video file path (overrides --url)")
    p.add_argument("--config",       type=str,   default="config.yaml")
    p.add_argument("--force-active", action="store_true",
                   help="Skip scene classifier — always run hazard detection")
    p.add_argument("--headless",     action="store_true",
                   help="No GUI window — log to console only")
    p.add_argument("--duration",     type=float, default=None,
                   help="Auto-exit after N seconds")
    return p.parse_args()


class HelmetVisionApp:

    def __init__(self, args: argparse.Namespace) -> None:
        self.args    = args
        self.config  = load_config(args.config)
        self.headless = args.headless

        stream_cfg = self.config.get("stream", {})

        # Determine source
        if args.video:
            self.source        = args.video
            self.is_video_file = True
            self.stream_url    = f"file://{os.path.abspath(args.video)}"
        else:
            self.source        = args.url or stream_cfg.get("url", "http://localhost:4000/stream")
            self.is_video_file = False
            self.stream_url    = self.source

        print("=" * 60)
        print("  HELMET VISION MARK 2 — Construction Safety Monitor")
        print("=" * 60)
        print(f"  Source  : {self.stream_url}")
        print(f"  Mode    : {'Video File' if self.is_video_file else 'MJPEG Stream'}")
        print(f"  GPU     : Initializing...")
        print("=" * 60)

        # Stream capture
        self.capture = StreamCapture(
            source             = self.source,
            is_video_file      = self.is_video_file,
            reconnect_interval = stream_cfg.get("reconnect_interval_sec", 3.0),
            loop_video         = stream_cfg.get("loop_video", True),
        )

        # Scene classifier
        det_cfg = self.config.get("detection", {})
        device  = det_cfg.get("device", "cuda:0")

        self.scene_classifier = SceneClassifier(self.config, device=device)
        if args.force_active or self.config.get("scene", {}).get("force_active", False):
            self.scene_classifier.force_active()
            print("[INFO] Scene gate BYPASSED — always ACTIVE")

        # YOLO detector
        self.yolo = self._load_yolo(det_cfg, device)

        # Hazard detectors
        self.overhead_det  = OverheadDetector(self.config)
        self.edge_det      = EdgeDetector(self.config)
        self.vehicle_det   = VehicleDetector(self.config)
        self.fire_smoke_det = FireSmokeDetector(self.config)

        # Risk engine
        self.risk_engine = RiskEngine(self.config)

        # Alert manager
        self.alert_manager = AlertManager(self.config)

        # UI overlay
        self.ui = OverlayUI(self.config)

        self.running = False

    def _load_yolo(self, det_cfg: Dict, device: str) -> Any:
        try:
            from ultralytics import YOLO
            model_path = det_cfg.get("model_path", "models/yolov8n.pt")
            if not os.path.isfile(model_path):
                # Fallback: let ultralytics download yolov8n
                model_path = "yolov8n.pt"
            print(f"[INFO] Loading YOLO: {model_path} on {device}")
            model = YOLO(model_path)
            print(f"[INFO] YOLO loaded — {len(model.names)} classes")
            return model
        except Exception as exc:
            print(f"[WARN] YOLO unavailable: {exc}")
            return None

    def run(self) -> None:
        self.capture.start()
        self.running = True

        window = self.config.get("display", {}).get(
            "window_title", "Helmet Vision Mark 2"
        )

        if not self.headless:
            try:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            except Exception as e:
                print(f"[WARN] GUI unavailable: {e} — switching to headless")
                self.headless = True

        start_t      = time.time()
        last_log_t   = time.time()
        last_infer_ms = 0.0

        try:
            while self.running:
                now = time.time()

                # Duration limit
                if self.args.duration and (now - start_t) >= self.args.duration:
                    print(f"[INFO] Duration limit reached. Exiting.")
                    break

                # ── Grab latest frame ────────────────────────────────────────
                has_frame, frame, _ = self.capture.get_latest_frame()
                stream_fps          = self.capture.get_fps()
                stream_state        = self.capture.get_state()

                # ── Scene classification ─────────────────────────────────────
                site_mode = SiteMode.STANDBY
                alert     = None

                if has_frame and frame is not None:
                    site_mode, scene_conf, scene_label = self.scene_classifier.update(frame)

                # ── Hazard detection (only when on site) ─────────────────────
                all_hazards = []
                if has_frame and frame is not None and self.scene_classifier.is_active:
                    t_infer = time.time()

                    yolo_result = None
                    if self.yolo is not None:
                        try:
                            det_cfg = self.config.get("detection", {})
                            results = self.yolo.predict(
                                source  = frame,
                                conf    = det_cfg.get("confidence_threshold", 0.35),
                                iou     = det_cfg.get("iou_threshold", 0.45),
                                imgsz   = det_cfg.get("imgsz", 640),
                                device  = det_cfg.get("device", "cuda:0"),
                                verbose = False,
                            )
                            yolo_result = results[0] if results else None
                        except Exception as exc:
                            print(f"[WARN] YOLO inference error: {exc}")

                    # Run all hazard detectors
                    all_hazards += self.overhead_det.detect(frame, yolo_result)
                    all_hazards += self.edge_det.detect(frame, yolo_result)
                    all_hazards += self.vehicle_det.detect(frame, yolo_result)
                    all_hazards += self.fire_smoke_det.detect(frame, yolo_result)

                    last_infer_ms = (time.time() - t_infer) * 1000.0

                # ── Risk engine ───────────────────────────────────────────────
                alert = self.risk_engine.process(
                    hazards    = all_hazards,
                    is_on_site = self.scene_classifier.is_active,
                )

                # ── Audio alerts & logging ────────────────────────────────────
                self.alert_manager.process(alert, frame if has_frame else None)

                # ── Render HUD ────────────────────────────────────────────────
                rendered = self.ui.draw(
                    frame       = frame if has_frame else None,
                    site_mode   = site_mode,
                    alert       = alert,
                    stream_url  = self.stream_url,
                    stream_fps  = stream_fps,
                    infer_ms    = last_infer_ms,
                    connected   = stream_state == StreamState.CONNECTED,
                )

                # ── Display / headless ────────────────────────────────────────
                if not self.headless:
                    cv2.imshow(window, rendered)
                    key = cv2.waitKey(15) & 0xFF

                    if key in (ord("q"), ord("Q"), 27):
                        print("[INFO] Quit.")
                        break
                    elif key in (ord("f"), ord("F")):
                        self.scene_classifier.force_active()
                        print("[INFO] Forced ACTIVE mode.")
                    elif key in (ord("s"), ord("S")):
                        self.scene_classifier.force_standby()
                        print("[INFO] Forced STANDBY mode.")

                    try:
                        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except Exception:
                        pass
                else:
                    if now - last_log_t >= 1.0:
                        last_log_t = now
                        risk_str   = alert.top_risk.value if alert else "LOW"
                        haz_count  = len(alert.active_hazards) if alert else 0
                        print(
                            f"[STATUS] Mode: {site_mode.value:<10} | "
                            f"FPS: {stream_fps:4.1f} | AI: {last_infer_ms:5.1f}ms | "
                            f"Hazards: {haz_count} | Risk: {risk_str}"
                        )
                    time.sleep(0.02)

        except KeyboardInterrupt:
            print("\n[INFO] Interrupted.")
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        self.running = False
        self.capture.stop()
        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        print("[INFO] Helmet Vision stopped.")


def main() -> None:
    args = parse_args()
    app  = HelmetVisionApp(args)
    app.run()


if __name__ == "__main__":
    main()
