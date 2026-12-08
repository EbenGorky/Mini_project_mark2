"""
Risk Engine
Collects hazards from all detectors, ranks them by priority,
applies hysteresis and cooldown timers, and produces the final alert.

Priority order (highest first):
  CRITICAL — Fire / Smoke
  HIGH     — Imminent fall, overhead load directly above, vehicle collision
  MEDIUM   — Nearby overhead load, vehicle in vicinity
  LOW      — On site, no immediate hazard (silent)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class RiskLevel(str, Enum):
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"

    def __gt__(self, other: "RiskLevel") -> bool:
        order = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL]
        return order.index(self) > order.index(other)

    def __ge__(self, other: "RiskLevel") -> bool:
        return self == other or self > other


@dataclass
class Hazard:
    """A single detected hazard from any detector module."""
    hazard_type: str                          # "overhead", "edge", "vehicle", "fire", "smoke"
    risk:        RiskLevel
    message:     str
    box:         Tuple[int, int, int, int]    # x1, y1, x2, y2
    confidence:  float
    label:       str                          # Short display label
    immediate:   bool = False                 # Bypass all hysteresis (fire/smoke)
    extra:       Dict[str, Any] = field(default_factory=dict)


@dataclass
class AlertOutput:
    """Final output from the risk engine for this frame."""
    active_hazards:  List[Hazard]
    top_risk:        RiskLevel
    top_message:     str
    top_hazard_type: str
    should_alert:    bool          # True if audio alert should fire
    is_on_site:      bool


# Risk level → display color (BGR)
RISK_COLORS = {
    RiskLevel.LOW:      (50,  205,  50),   # Green
    RiskLevel.MEDIUM:   (0,   191, 255),   # Amber
    RiskLevel.HIGH:     (50,   50, 240),   # Red
    RiskLevel.CRITICAL: (0,     0, 255),   # Pure red
}

PRIORITY_ORDER = [RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW]


class RiskEngine:
    """
    Aggregates hazards from all detectors and produces a single prioritised alert.
    Applies:
    - Hysteresis: N consecutive frames to escalate, M to de-escalate
    - Cooldown: minimum seconds between same-type audio alerts
    - Immediate bypass: fire/smoke skip all debounce
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        risk_cfg = config.get("risk", {})

        self.escalation_frames   = int(risk_cfg.get("escalation_frames", 3))
        self.deescalation_frames = int(risk_cfg.get("deescalation_frames", 10))
        self.audio_cooldown_sec  = float(risk_cfg.get("audio_cooldown_sec", 5.0))

        # Per-hazard-type state
        self._breach_counters: Dict[str, int] = {}
        self._clear_counters:  Dict[str, int] = {}
        self._active_risks:    Dict[str, RiskLevel] = {}

        # Audio cooldown tracking
        self._last_alert_time: Dict[str, float] = {}

        # Overall state
        self._current_top_risk = RiskLevel.LOW
        self._clear_frame_count = 0

    def process(
        self,
        hazards: List[Hazard],
        is_on_site: bool,
    ) -> AlertOutput:
        """
        Process all hazards for this frame and return the alert output.
        """
        if not is_on_site:
            self._reset_all()
            return AlertOutput(
                active_hazards  = [],
                top_risk        = RiskLevel.LOW,
                top_message     = "",
                top_hazard_type = "",
                should_alert    = False,
                is_on_site      = False,
            )

        # Group hazards by type, keep highest risk per type
        by_type: Dict[str, Hazard] = {}
        for h in hazards:
            if h.hazard_type not in by_type or h.risk >= by_type[h.hazard_type].risk:
                by_type[h.hazard_type] = h

        # Apply hysteresis per hazard type
        confirmed: List[Hazard] = []
        seen_types = set(by_type.keys())

        for htype, hazard in by_type.items():
            if hazard.immediate:
                # Fire/smoke: no debounce
                confirmed.append(hazard)
                self._active_risks[htype]    = hazard.risk
                self._breach_counters[htype] = self.escalation_frames
                self._clear_counters[htype]  = 0
                continue

            self._breach_counters[htype] = self._breach_counters.get(htype, 0) + 1
            self._clear_counters[htype]  = 0

            if self._breach_counters[htype] >= self.escalation_frames:
                self._active_risks[htype] = hazard.risk
                confirmed.append(hazard)

        # De-escalate hazard types not seen this frame
        for htype in list(self._active_risks.keys()):
            if htype not in seen_types:
                self._clear_counters[htype]  = self._clear_counters.get(htype, 0) + 1
                self._breach_counters[htype] = 0
                if self._clear_counters[htype] >= self.deescalation_frames:
                    del self._active_risks[htype]
                    self._clear_counters.pop(htype, None)
                    self._breach_counters.pop(htype, None)

        # Sort confirmed hazards by priority
        confirmed.sort(key=lambda h: PRIORITY_ORDER.index(h.risk))

        if not confirmed:
            return AlertOutput(
                active_hazards  = [],
                top_risk        = RiskLevel.LOW,
                top_message     = "On site — no immediate hazards detected.",
                top_hazard_type = "",
                should_alert    = False,
                is_on_site      = True,
            )

        top = confirmed[0]

        # Check audio cooldown
        now          = time.time()
        last_alert   = self._last_alert_time.get(top.hazard_type, 0.0)
        should_alert = (now - last_alert) >= self.audio_cooldown_sec

        if should_alert:
            self._last_alert_time[top.hazard_type] = now

        return AlertOutput(
            active_hazards  = confirmed,
            top_risk        = top.risk,
            top_message     = top.message,
            top_hazard_type = top.hazard_type,
            should_alert    = should_alert,
            is_on_site      = True,
        )

    def _reset_all(self) -> None:
        self._breach_counters.clear()
        self._clear_counters.clear()
        self._active_risks.clear()
        self._current_top_risk = RiskLevel.LOW
