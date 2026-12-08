"""
Vehicle / Machinery Proximity Detector
Detects approaching forklifts, dumpers, excavators, and trucks.

Approach:
- YOLO detects vehicles in the frame
- ByteTrack-style centroid tracking estimates motion direction
- Alert only if vehicle is moving TOWARD the camera (growing bounding box)
- Risk escalates based on vehicle size in frame (closer = bigger = more dangerous)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..risk_engine import Hazard, RiskLevel


@dataclass
class VehicleTrack:
    track_id:   int
    box:        Tuple[int, int, int, int]
    area:       float
    prev_area:  float = 0.0
    age:        int   = 0


class VehicleDetector:
    """
    Detects and tracks construction vehicles.
    Flags vehicles that are approaching (increasing bounding box area).
    """

    VEHICLE_CLASSES = {
        "car", "truck", "bus", "motorcycle",
        "forklift", "excavator", "bulldozer", "loader",
        "crane", "dumper", "roller", "tractor",
        "vehicle", "machinery", "heavy machinery",
    }

    def __init__(self, config: Dict[str, Any]) -> None:
        cfg = config.get("hazards", {}).get("vehicles", {})

        # Fraction of frame area — vehicle larger than this = HIGH risk
        self.high_risk_area_ratio   = float(cfg.get("high_risk_area_ratio", 0.12))
        self.medium_risk_area_ratio = float(cfg.get("medium_risk_area_ratio", 0.04))

        # Growth rate threshold to classify as "approaching"
        self.approach_growth_rate = float(cfg.get("approach_growth_rate", 0.05))

        self._tracks: Dict[int, VehicleTrack] = {}
        self._next_id = 0

    def detect(
        self,
        frame: np.ndarray,
        yolo_results: Any,
    ) -> List[Hazard]:
        hazards: List[Hazard] = []

        if yolo_results is None or yolo_results.boxes is None:
            self._age_tracks()
            return hazards

        h, w    = frame.shape[:2]
        frame_area = h * w

        boxes   = yolo_results.boxes.xyxy.cpu().numpy()
        confs   = yolo_results.boxes.conf.cpu().numpy()
        cls_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)
        names   = yolo_results.names

        current_vehicles = []
        for box, conf, cls_id in zip(boxes, confs, cls_ids):
            cls_name = names.get(cls_id, "").lower()
            if not any(vc in cls_name for vc in self.VEHICLE_CLASSES):
                continue
            x1, y1, x2, y2 = map(int, box)
            area = (x2 - x1) * (y2 - y1)
            current_vehicles.append((cls_name, (x1, y1, x2, y2), float(conf), area))

        # Simple nearest-centroid tracking
        matched_ids = set()
        for cls_name, box, conf, area in current_vehicles:
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2

            best_id   = None
            best_dist = float("inf")
            for tid, track in self._tracks.items():
                if tid in matched_ids:
                    continue
                tx = (track.box[0] + track.box[2]) / 2
                ty = (track.box[1] + track.box[3]) / 2
                dist = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
                if dist < best_dist and dist < 150:
                    best_dist = dist
                    best_id   = tid

            if best_id is not None:
                track = self._tracks[best_id]
                prev_area = track.area
                track.prev_area = track.area
                track.area      = area
                track.box       = box
                track.age      += 1
                matched_ids.add(best_id)
                active_id = best_id
            else:
                new_id = self._next_id
                self._next_id += 1
                self._tracks[new_id] = VehicleTrack(
                    track_id=new_id, box=box, area=area, prev_area=area, age=0
                )
                matched_ids.add(new_id)
                active_id = new_id
                prev_area = area

            # Determine risk
            area_ratio   = area / frame_area
            growth_rate  = (area - prev_area) / max(1, area)
            approaching  = growth_rate > self.approach_growth_rate

            if area_ratio > self.high_risk_area_ratio and approaching:
                risk    = RiskLevel.HIGH
                message = f"DANGER: {cls_name.upper()} approaching fast — move out of the way!"
            elif area_ratio > self.high_risk_area_ratio:
                risk    = RiskLevel.HIGH
                message = f"DANGER: {cls_name.upper()} very close — maintain safe distance!"
            elif area_ratio > self.medium_risk_area_ratio:
                risk    = RiskLevel.MEDIUM
                message = f"{cls_name.capitalize()} operating nearby — stay alert."
            else:
                continue

            hazards.append(Hazard(
                hazard_type = "vehicle",
                risk        = risk,
                message     = message,
                box         = box,
                confidence  = conf,
                label       = cls_name.upper(),
                extra       = {"area_ratio": area_ratio, "approaching": approaching},
            ))

        # Remove stale tracks
        self._age_tracks(matched_ids)
        return hazards

    def _age_tracks(self, matched: set = None) -> None:
        matched = matched or set()
        stale = [tid for tid in self._tracks if tid not in matched]
        for tid in stale:
            del self._tracks[tid]
