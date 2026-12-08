"""
Edge / Ledge Detector
Detects unguarded edges, open floor holes, and drop-offs in the worker's path.

Fall-from-height is the #1 cause of construction fatalities.

Approach:
- Detect depth discontinuities using Canny edge detection + line analysis
- Look for horizontal lines in the lower-middle frame that indicate ledge edges
- YOLO detections of "hole", "pit", "edge" supplement the classical detector
- Risk escalates as the edge appears lower in frame (closer to the worker)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..risk_engine import Hazard, RiskLevel


class EdgeDetector:
    """
    Detects unguarded ledges and floor openings using a combination of:
    1. Classical edge geometry (Canny + Hough lines)
    2. YOLO detections for explicitly labelled holes/edges
    """

    EDGE_CLASSES = {"hole", "pit", "opening", "edge", "ledge", "drop", "gap", "trench"}

    def __init__(self, config: Dict[str, Any]) -> None:
        cfg = config.get("hazards", {}).get("edges", {})

        # Vertical region to search for edges (fraction of frame height)
        self.search_top    = float(cfg.get("search_top_ratio", 0.30))
        self.search_bottom = float(cfg.get("search_bottom_ratio", 0.85))

        # A strong horizontal line in this zone = potential ledge
        self.danger_bottom = float(cfg.get("danger_bottom_ratio", 0.65))

        # Canny thresholds
        self.canny_low  = int(cfg.get("canny_low", 50))
        self.canny_high = int(cfg.get("canny_high", 150))

        # Minimum line length to count as a ledge edge (pixels)
        self.min_line_length = int(cfg.get("min_line_length_ratio_of_width", 25))

    def detect(
        self,
        frame: np.ndarray,
        yolo_results: Any,
    ) -> List[Hazard]:
        hazards: List[Hazard] = []

        h, w = frame.shape[:2]

        # 1. YOLO-based detection (explicit hole/edge labels)
        hazards.extend(self._yolo_edges(frame, yolo_results, h, w))

        # 2. Classical geometry-based ledge detection
        hazards.extend(self._classical_edges(frame, h, w))

        return hazards

    def _yolo_edges(self, frame, yolo_results, h, w) -> List[Hazard]:
        hazards = []
        if yolo_results is None or yolo_results.boxes is None:
            return hazards

        boxes   = yolo_results.boxes.xyxy.cpu().numpy()
        confs   = yolo_results.boxes.conf.cpu().numpy()
        cls_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)
        names   = yolo_results.names

        for box, conf, cls_id in zip(boxes, confs, cls_ids):
            cls_name = names.get(cls_id, "").lower()
            if not any(ec in cls_name for ec in self.EDGE_CLASSES):
                continue

            x1, y1, x2, y2 = map(int, box)
            center_y = (y1 + y2) / 2

            if center_y / h < self.search_top:
                continue

            bottom_ratio = y2 / h
            if bottom_ratio > self.danger_bottom:
                risk    = RiskLevel.HIGH
                message = f"DANGER: Unguarded {cls_name} directly ahead — STOP!"
            else:
                risk    = RiskLevel.MEDIUM
                message = f"Unguarded {cls_name} detected ahead — approach with caution."

            hazards.append(Hazard(
                hazard_type = "edge",
                risk        = risk,
                message     = message,
                box         = (x1, y1, x2, y2),
                confidence  = float(conf),
                label       = f"UNGUARDED {cls_name.upper()}",
            ))

        return hazards

    def _classical_edges(self, frame: np.ndarray, h: int, w: int) -> List[Hazard]:
        """
        Use Canny + Hough lines to find strong horizontal edges in the
        lower-middle portion of the frame that may indicate a ledge.
        """
        hazards = []

        # Crop to search region
        y_top = int(h * self.search_top)
        y_bot = int(h * self.search_bottom)
        roi   = frame[y_top:y_bot, :]

        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, self.canny_low, self.canny_high)

        min_len = int(w * self.min_line_length / 100)
        lines   = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=60,
            minLineLength=min_len,
            maxLineGap=20,
        )

        if lines is None:
            return hazards

        # Filter for near-horizontal lines (angle < 15 degrees)
        strong_lines = []
        for line in lines:
            coords = line[0] if line.ndim > 1 else line
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 15 or angle > 165:
                strong_lines.append((x1, y1 + y_top, x2, y2 + y_top))

        if not strong_lines:
            return hazards

        # Find the lowest (most dangerous) strong horizontal line
        lowest = max(strong_lines, key=lambda l: (l[1] + l[3]) / 2)
        lx1, ly1, lx2, ly2 = lowest
        line_y = (ly1 + ly2) / 2
        line_ratio = line_y / h

        # Only flag if the line spans a significant portion of the frame width
        line_width = abs(lx2 - lx1)
        if line_width < w * 0.25:
            return hazards

        if line_ratio > self.danger_bottom:
            risk    = RiskLevel.HIGH
            message = "DANGER: Unguarded edge or drop directly ahead — STOP immediately!"
        elif line_ratio > self.search_top + 0.1:
            risk    = RiskLevel.MEDIUM
            message = "Potential unguarded edge ahead — slow down and check."
        else:
            return hazards

        # Approximate bounding box around the detected edge line
        box = (lx1, max(0, ly1 - 20), lx2, min(h, ly2 + 20))

        hazards.append(Hazard(
            hazard_type = "edge",
            risk        = risk,
            message     = message,
            box         = box,
            confidence  = 0.65,
            label       = "UNGUARDED EDGE",
            extra       = {"line": (lx1, ly1, lx2, ly2), "classical": True},
        ))

        return hazards
