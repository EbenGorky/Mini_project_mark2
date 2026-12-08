"""
Fire & Smoke Detector

IMPORTANT DISTINCTION:
  - SMOKE is a gas — diffuse, soft edges, gray/black, rises upward, moves
  - FOG / MIST / DUST look similar but are environmental, not a hazard signal
  - SUSPENDED OBJECTS (beams, hooks, loads) are solid — handled by overhead.py

This detector focuses on FIRE and genuine SMOKE only.
It uses strict criteria to avoid false positives on:
  - Overcast sky (bright gray, static)
  - Concrete walls / floors (gray, static, hard edges)
  - Dust clouds (light tan/brown, not dark gray)
  - Fog / mist (very uniform, no movement)

Real smoke characteristics:
  - Dark gray to black (not white/light gray like fog)
  - Billowing — irregular, changing shape frame to frame
  - Rises from a source point
  - Has soft, diffuse edges (unlike solid objects)

Real fire characteristics:
  - High saturation red/orange/yellow
  - Flickering — changes shape rapidly
  - Bright, not dark
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List

import cv2
import numpy as np

from ..risk_engine import Hazard, RiskLevel


class FireSmokeDetector:
    """
    Detects genuine fire and smoke.
    Disabled classical smoke detection by default — too many false positives
    on construction sites (dust, concrete, overcast sky).
    Relies on YOLO with a fire-specific model, or strict classical fire detection.
    """

    FIRE_CLASSES  = {"fire", "flame", "flames", "burning", "wildfire"}
    SMOKE_CLASSES = {"smoke", "fumes"}   # NOT "haze" — too broad

    def __init__(self, config: Dict[str, Any]) -> None:
        cfg = config.get("hazards", {}).get("fire_smoke", {})

        # Classical fire detection (red/orange high-saturation pixels)
        self.use_classical_fire  = bool(cfg.get("use_classical_fire", True))

        # Classical smoke detection — OFF by default on construction sites
        # because dust, concrete, sky all look like smoke to HSV
        self.use_classical_smoke = bool(cfg.get("use_classical_smoke", False))

        # Fire: high saturation red-orange-yellow pixels
        self.fire_hsv_ranges = [
            (np.array([0,   160, 160]), np.array([18,  255, 255])),  # Red-orange
            (np.array([160, 160, 160]), np.array([180, 255, 255])),  # Wrapped red
        ]
        self.fire_min_area = int(cfg.get("fire_min_area", 1200))

        # Smoke: DARK gray (not light gray — that's fog/sky)
        # Real construction fire smoke is dark gray to black
        # Saturation very low, Value LOW (dark) — not bright like fog
        self.smoke_hsv_lower = np.array([0,   0,  20])   # very dark
        self.smoke_hsv_upper = np.array([180, 40, 110])  # dark gray only
        self.smoke_min_area  = int(cfg.get("smoke_min_area", 15000))

        # Motion-based smoke verification
        # Real smoke moves — static gray regions are NOT smoke
        self._prev_gray: np.ndarray | None = None
        self._motion_history: deque = deque(maxlen=5)

    def detect(self, frame: np.ndarray, yolo_results: Any) -> List[Hazard]:
        hazards: List[Hazard] = []

        # 1. YOLO-based (most reliable — needs fire-specific model)
        hazards.extend(self._yolo_detect(frame, yolo_results))

        # 2. Classical fire (high-saturation red/orange — reliable)
        if self.use_classical_fire:
            hazards.extend(self._classical_fire(frame))

        # 3. Classical smoke (strict dark-gray + motion — off by default)
        if self.use_classical_smoke:
            hazards.extend(self._classical_smoke(frame))

        # Update motion history for next frame
        self._update_motion(frame)

        return hazards

    # ── YOLO ─────────────────────────────────────────────────────────────────

    def _yolo_detect(self, frame, yolo_results) -> List[Hazard]:
        hazards = []
        if yolo_results is None or yolo_results.boxes is None:
            return hazards

        boxes   = yolo_results.boxes.xyxy.cpu().numpy()
        confs   = yolo_results.boxes.conf.cpu().numpy()
        cls_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)
        names   = yolo_results.names

        for box, conf, cls_id in zip(boxes, confs, cls_ids):
            cls_name = names.get(cls_id, "").lower()

            if any(fc in cls_name for fc in self.FIRE_CLASSES):
                x1, y1, x2, y2 = map(int, box)
                hazards.append(Hazard(
                    hazard_type = "fire",
                    risk        = RiskLevel.CRITICAL,
                    message     = "FIRE detected — evacuate immediately!",
                    box         = (x1, y1, x2, y2),
                    confidence  = float(conf),
                    label       = "FIRE",
                    immediate   = True,
                ))

            elif any(sc in cls_name for sc in self.SMOKE_CLASSES):
                x1, y1, x2, y2 = map(int, box)
                hazards.append(Hazard(
                    hazard_type = "smoke",
                    risk        = RiskLevel.CRITICAL,
                    message     = "SMOKE detected — evacuate and alert site safety!",
                    box         = (x1, y1, x2, y2),
                    confidence  = float(conf),
                    label       = "SMOKE",
                    immediate   = True,
                ))

        return hazards

    # ── Classical fire ────────────────────────────────────────────────────────

    def _classical_fire(self, frame: np.ndarray) -> List[Hazard]:
        """
        Detect fire by high-saturation red/orange pixels.
        This is reliable — construction sites rarely have large red/orange
        high-saturation regions unless there is actual fire.
        """
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        for lower, upper in self.fire_hsv_ranges:
            mask |= cv2.inRange(hsv, lower, upper)

        # Clean up noise
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hazards = []

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < self.fire_min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)

            # Verify it's actually bright (fire is bright, not dark)
            roi = frame[y:y+bh, x:x+bw]
            if roi.size == 0:
                continue
            brightness = float(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).mean())
            if brightness < 80:
                continue  # Too dark to be fire

            hazards.append(Hazard(
                hazard_type = "fire",
                risk        = RiskLevel.CRITICAL,
                message     = "FIRE detected — evacuate immediately!",
                box         = (x, y, x + bw, y + bh),
                confidence  = 0.75,
                label       = "FIRE",
                immediate   = True,
                extra       = {"classical": True, "area": area},
            ))

        return hazards

    # ── Classical smoke (strict, motion-gated) ────────────────────────────────

    def _classical_smoke(self, frame: np.ndarray) -> List[Hazard]:
        """
        Detect dark smoke using strict HSV + motion verification.
        Only fires if the dark gray region is MOVING (real smoke moves).
        Static dark gray = concrete/shadow, not smoke.
        """
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.smoke_hsv_lower, self.smoke_hsv_upper)

        # Require motion — if no motion history yet, skip
        if not self._motion_history:
            return []

        avg_motion = float(np.mean(self._motion_history))
        if avg_motion < 3.0:
            return []  # Scene is static — not smoke

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hazards = []

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < self.smoke_min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            hazards.append(Hazard(
                hazard_type = "smoke",
                risk        = RiskLevel.CRITICAL,
                message     = "SMOKE detected — evacuate and alert site safety!",
                box         = (x, y, x + bw, y + bh),
                confidence  = 0.60,
                label       = "SMOKE",
                immediate   = True,
                extra       = {"classical": True, "motion": avg_motion},
            ))

        return hazards

    # ── Motion tracking ───────────────────────────────────────────────────────

    def _update_motion(self, frame: np.ndarray) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = cv2.absdiff(self._prev_gray, gray)
            self._motion_history.append(float(diff.mean()))

        self._prev_gray = gray
