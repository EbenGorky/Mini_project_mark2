"""
Overhead Suspended Object Detector
Detects solid objects hanging above the worker's head — steel beams,
concrete slabs, crane hooks, loads on rigging, scaffolding pipes, etc.

This is NOT smoke or fog detection. Suspended objects are:
  - Solid, with hard edges
  - Dark against a lighter background (sky, ceiling)
  - Located in the upper portion of the frame
  - Have a distinct rectangular or elongated shape

Two detection paths:
  1. YOLO — if a construction-specific model is loaded with crane/load classes
  2. Classical CV — dark solid object detection against bright background,
     works with any YOLO model including generic COCO yolov8n
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from ..risk_engine import Hazard, RiskLevel


# YOLO class names that indicate overhead hazards
# These match construction-specific models; yolov8n won't have most of these
OVERHEAD_YOLO_CLASSES = {
    "crane", "tower_crane", "mobile_crane", "tower crane", "mobile crane",
    "hook", "load", "suspended_load", "suspended load",
    "beam", "girder", "slab", "precast",
    "scaffold", "scaffolding",
    "pipe", "barrel", "container", "pallet",
    "forklift",
}


class OverheadDetector:
    """
    Detects solid suspended objects above the worker using:
    1. YOLO class matching (works with construction-specific models)
    2. Classical dark-object-against-bright-background detection
       (works with any model, including generic yolov8n)
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        cfg = config.get("hazards", {}).get("overhead", {})

        # Upper zone: objects whose CENTER is above this fraction = overhead
        self.overhead_zone_ratio = float(cfg.get("overhead_zone_ratio", 0.50))

        # If object bottom reaches below this fraction = HIGH risk (close overhead)
        self.danger_ratio = float(cfg.get("danger_ratio", 0.45))

        # Classical detector settings
        # Minimum contour area as fraction of frame area
        self.min_area_ratio  = float(cfg.get("classical_min_area_ratio", 0.008))
        # Minimum aspect ratio (width/height) — beams are wide, not tall
        self.min_aspect      = float(cfg.get("classical_min_aspect", 1.5))
        # Maximum aspect ratio
        self.max_aspect      = float(cfg.get("classical_max_aspect", 20.0))
        # How dark the object must be relative to surrounding sky (0-255)
        self.darkness_thresh = int(cfg.get("classical_darkness_thresh", 80))
        # How bright the background must be (sky/ceiling)
        self.bg_brightness   = int(cfg.get("classical_bg_brightness", 140))

        # Temporal smoothing — hold detections for N frames to avoid flicker
        self._hold_frames = int(cfg.get("hold_frames", 6))
        self._held: deque = deque(maxlen=self._hold_frames)

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray, yolo_results: Any) -> List[Hazard]:
        h, w = frame.shape[:2]
        hazards: List[Hazard] = []

        # Path 1: YOLO-based (construction model)
        hazards.extend(self._yolo_detect(frame, yolo_results, h, w))

        # Path 2: Classical CV (works with any model)
        hazards.extend(self._classical_detect(frame, h, w))

        # Deduplicate overlapping detections
        hazards = self._deduplicate(hazards)

        # Temporal hold — if we detected something recently, keep alerting
        if hazards:
            self._held.append(hazards)
        elif self._held:
            # Return last known detection with reduced confidence
            last = self._held[-1]
            held = []
            for hz in last:
                held.append(Hazard(
                    hazard_type = hz.hazard_type,
                    risk        = hz.risk,
                    message     = hz.message,
                    box         = hz.box,
                    confidence  = hz.confidence * 0.85,
                    label       = hz.label,
                    extra       = {**hz.extra, "held": True},
                ))
            return held

        return hazards

    # ── YOLO path ─────────────────────────────────────────────────────────────

    def _yolo_detect(self, frame, yolo_results, h, w) -> List[Hazard]:
        hazards = []
        if yolo_results is None or yolo_results.boxes is None:
            return hazards

        boxes   = yolo_results.boxes.xyxy.cpu().numpy()
        confs   = yolo_results.boxes.conf.cpu().numpy()
        cls_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)
        names   = yolo_results.names

        for box, conf, cls_id in zip(boxes, confs, cls_ids):
            cls_name = names.get(cls_id, "").lower().replace("-", "_").replace(" ", "_")
            if not any(oc.replace(" ", "_") in cls_name for oc in OVERHEAD_YOLO_CLASSES):
                continue

            x1, y1, x2, y2 = map(int, box)
            center_y = (y1 + y2) / 2

            if center_y / h > self.overhead_zone_ratio:
                continue

            bottom_ratio = y2 / h
            risk, msg = self._risk_from_position(bottom_ratio, cls_name)

            hazards.append(Hazard(
                hazard_type = "overhead",
                risk        = risk,
                message     = msg,
                box         = (x1, y1, x2, y2),
                confidence  = float(conf),
                label       = f"OVERHEAD {cls_name.upper()}",
                extra       = {"source": "yolo", "bottom_ratio": bottom_ratio},
            ))

        return hazards

    # ── Classical CV path ─────────────────────────────────────────────────────

    def _classical_detect(self, frame: np.ndarray, h: int, w: int) -> List[Hazard]:
        """
        Detect dark solid objects hanging in the upper portion of the frame
        against a bright background (sky, ceiling, open air).

        Key insight: suspended objects are SOLID with HARD EDGES.
        Smoke/fog/dust are diffuse with SOFT EDGES — filtered out by Canny.
        """
        hazards = []

        # Only look in the upper half of the frame (overhead zone)
        sky_y2 = int(h * self.overhead_zone_ratio)
        sky_y1 = int(h * 0.02)   # skip very top edge (often sky glare)
        if sky_y2 <= sky_y1:
            return hazards

        roi = frame[sky_y1:sky_y2, :]
        if roi.size == 0:
            return hazards

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Background must be bright (sky, ceiling, open air)
        # If the whole upper region is dark, we're indoors with no overhead hazard visible
        bg_mean = float(gray.mean())
        if bg_mean < self.bg_brightness:
            return hazards

        # Find dark pixels against the bright background
        # Dark = significantly darker than the background mean
        dark_thresh = max(30, int(bg_mean - self.darkness_thresh))
        _, dark_mask = cv2.threshold(gray, dark_thresh, 255, cv2.THRESH_BINARY_INV)

        # Use Canny to verify HARD EDGES — this eliminates fog/smoke/sky gradients
        edges = cv2.Canny(gray, 40, 120)

        # Only keep dark regions that also have strong edges (solid objects)
        # Dilate edges slightly to bridge small gaps in the object outline
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edge_dilated = cv2.dilate(edges, kernel)
        solid_mask = cv2.bitwise_and(dark_mask, edge_dilated)

        # Morphological closing to fill holes inside solid objects
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 8))
        closed  = cv2.morphologyEx(solid_mask, cv2.MORPH_CLOSE, close_k)

        # Remove thin cables/wires (too small to be a suspended load threat)
        open_k  = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 8))
        cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_k)

        cnts, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = int(h * w * self.min_area_ratio)

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            rx, ry, rw, rh = cv2.boundingRect(cnt)
            aspect = rw / max(1, rh)

            # Must be wide/elongated (beam, slab) or roughly square (hook, load)
            # Reject very tall thin shapes (poles, masts — not suspended loads)
            if aspect < self.min_aspect and rh > rw:
                continue
            if aspect > self.max_aspect:
                continue

            # Must be isolated — open bright space below it (it's hanging, not resting)
            below_y1 = sky_y1 + ry + rh
            below_y2 = min(h, below_y1 + int(rh * 0.8))
            if below_y2 > below_y1:
                below_roi = frame[below_y1:below_y2, rx:rx + rw]
                if below_roi.size > 0:
                    below_bright = float(cv2.cvtColor(below_roi, cv2.COLOR_BGR2GRAY).mean())
                    # Below the object must be bright (open air) — not another dark surface
                    if below_bright < self.bg_brightness * 0.75:
                        continue

            # Convert back to full-frame coordinates
            gx1 = rx
            gy1 = sky_y1 + ry
            gx2 = rx + rw
            gy2 = sky_y1 + ry + rh

            bottom_ratio = gy2 / h
            risk, msg = self._risk_from_position(bottom_ratio, "suspended object")

            hazards.append(Hazard(
                hazard_type = "overhead",
                risk        = risk,
                message     = msg,
                box         = (gx1, gy1, gx2, gy2),
                confidence  = 0.72,
                label       = "OVERHEAD OBJECT",
                extra       = {"source": "classical", "area": area, "aspect": aspect},
            ))

        return hazards

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _risk_from_position(self, bottom_ratio: float, label: str) -> Tuple[RiskLevel, str]:
        if bottom_ratio > self.danger_ratio:
            return (
                RiskLevel.HIGH,
                f"DANGER: Suspended {label} directly overhead — move out of drop zone!"
            )
        else:
            return (
                RiskLevel.MEDIUM,
                f"Overhead {label} detected — stay alert, keep clear below."
            )

    def _deduplicate(self, hazards: List[Hazard]) -> List[Hazard]:
        """Remove overlapping detections, keep highest confidence."""
        if len(hazards) <= 1:
            return hazards

        kept = []
        for hz in sorted(hazards, key=lambda h: h.confidence, reverse=True):
            overlap = False
            for k in kept:
                iou = self._iou(hz.box, k.box)
                if iou > 0.4:
                    overlap = True
                    break
            if not overlap:
                kept.append(hz)
        return kept

    @staticmethod
    def _iou(a: Tuple, b: Tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / max(1, ua)
