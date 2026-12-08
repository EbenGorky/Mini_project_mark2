"""
HUD Overlay Renderer
Draws the heads-up display onto the video frame:
  - Top bar: mode badge, FPS, inference time, stream source
  - Alert banner: current highest-priority hazard message
  - Hazard boxes: bounding boxes with labels and risk colors
  - Bottom bar: stream URL, connection status
  - Standby screen: shown when in SAFE ZONE mode
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .risk_engine import AlertOutput, Hazard, RiskLevel, RISK_COLORS
from .scene_classifier import SiteMode


# BGR colors
C_BG       = (20,  20,  20)
C_PANEL    = (38,  38,  38)
C_BORDER   = (65,  65,  65)
C_TEXT     = (235, 235, 235)
C_ACCENT   = (0,   140, 255)   # Safety orange
C_GREEN    = (50,  205,  50)
C_AMBER    = (0,   191, 255)
C_RED      = (50,   50, 240)
C_CRITICAL = (0,     0, 255)


class OverlayUI:
    """Renders the full HUD onto a frame."""

    def __init__(self, config: Dict[str, Any]) -> None:
        display_cfg        = config.get("display", {})
        self.target_w      = int(display_cfg.get("target_width",  960))
        self.target_h      = int(display_cfg.get("target_height", 540))

        self._render_fps   = 0.0
        self._frame_count  = 0
        self._last_fps_t   = time.time()

    def draw(
        self,
        frame:       Optional[np.ndarray],
        site_mode:   SiteMode,
        alert:       Optional[AlertOutput],
        stream_url:  str  = "",
        stream_fps:  float = 0.0,
        infer_ms:    float = 0.0,
        connected:   bool  = True,
    ) -> np.ndarray:
        """Compose the full HUD and return the rendered canvas."""
        self._update_fps()

        # Build canvas
        if frame is None:
            canvas = np.full((self.target_h, self.target_w, 3), C_BG, dtype=np.uint8)
        else:
            h, w = frame.shape[:2]
            if w != self.target_w or h != self.target_h:
                canvas = cv2.resize(frame, (self.target_w, self.target_h))
            else:
                canvas = frame.copy()

        # Standby overlay
        if site_mode == SiteMode.STANDBY:
            self._draw_standby(canvas)
        else:
            # Draw hazard boxes
            if alert and alert.active_hazards:
                self._draw_hazard_boxes(canvas, alert.active_hazards)

            # Draw alert banner
            if alert and alert.top_risk > RiskLevel.LOW:
                self._draw_alert_banner(canvas, alert)

        # Top HUD bar (always visible)
        self._draw_top_bar(canvas, site_mode, stream_url, stream_fps, infer_ms, connected)

        # Bottom status bar
        self._draw_bottom_bar(canvas, site_mode, alert)

        return canvas

    # ── Standby Screen ────────────────────────────────────────────────────────

    def _draw_standby(self, canvas: np.ndarray) -> None:
        """Dark overlay with STANDBY message when in safe zone."""
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (canvas.shape[1], canvas.shape[0]), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)

        h, w = canvas.shape[:2]
        cx, cy = w // 2, h // 2

        # Icon circle
        cv2.circle(canvas, (cx, cy - 60), 40, C_GREEN, 3)
        cv2.putText(canvas, "✓", (cx - 14, cy - 44),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, C_GREEN, 2, cv2.LINE_AA)

        cv2.putText(canvas, "SAFE ZONE", (cx - 90, cy + 10),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, C_GREEN, 2, cv2.LINE_AA)
        cv2.putText(canvas, "Hazard detection is inactive",
                    (cx - 130, cy + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(canvas, "System will activate automatically on construction site",
                    (cx - 210, cy + 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 120, 120), 1, cv2.LINE_AA)

    # ── Hazard Boxes ──────────────────────────────────────────────────────────

    def _draw_hazard_boxes(self, canvas: np.ndarray, hazards: List[Hazard]) -> None:
        h_c, w_c = canvas.shape[:2]

        for hazard in hazards:
            color = RISK_COLORS.get(hazard.risk, C_AMBER)
            x1, y1, x2, y2 = hazard.box

            # Clamp to canvas
            x1 = max(0, min(x1, w_c - 1))
            y1 = max(0, min(y1, h_c - 1))
            x2 = max(0, min(x2, w_c - 1))
            y2 = max(0, min(y2, h_c - 1))

            # Bounding box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # Corner brackets
            cl = max(8, min(18, (x2 - x1) // 5, (y2 - y1) // 5))
            t  = 3
            for px, py, dx, dy in [
                (x1, y1,  1,  1),
                (x2, y1, -1,  1),
                (x1, y2,  1, -1),
                (x2, y2, -1, -1),
            ]:
                cv2.line(canvas, (px, py), (px + dx * cl, py), color, t)
                cv2.line(canvas, (px, py), (px, py + dy * cl), color, t)

            # Label badge
            label = f"{hazard.label}  {int(hazard.confidence * 100)}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            by1 = max(0, y1 - th - 8)
            by2 = y1
            cv2.rectangle(canvas, (x1, by1), (x1 + tw + 10, by2), color, -1)
            cv2.putText(canvas, label, (x1 + 5, by2 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 15), 1, cv2.LINE_AA)

    # ── Alert Banner ──────────────────────────────────────────────────────────

    def _draw_alert_banner(self, canvas: np.ndarray, alert: AlertOutput) -> None:
        h_c, w_c = canvas.shape[:2]
        color    = RISK_COLORS.get(alert.top_risk, C_AMBER)

        banner_y1 = 50
        banner_y2 = 90
        banner_h  = banner_y2 - banner_y1

        # Semi-transparent background
        sub = canvas[banner_y1:banner_y2, 8:w_c - 8].copy()
        cv2.rectangle(sub, (0, 0), (w_c, banner_h), (12, 12, 12), -1)
        cv2.addWeighted(sub, 0.88, canvas[banner_y1:banner_y2, 8:w_c - 8], 0.12, 0,
                        canvas[banner_y1:banner_y2, 8:w_c - 8])

        cv2.rectangle(canvas, (8, banner_y1), (w_c - 8, banner_y2), color, 2)
        cv2.rectangle(canvas, (8, banner_y1), (22, banner_y2), color, -1)

        prefix = {
            RiskLevel.CRITICAL: "🔴 CRITICAL",
            RiskLevel.HIGH:     "🟠 HIGH RISK",
            RiskLevel.MEDIUM:   "🟡 CAUTION",
        }.get(alert.top_risk, "")

        msg = f"{prefix}  {alert.top_message}"
        if len(msg) > 90:
            msg = msg[:87] + "..."

        cv2.putText(canvas, msg, (30, banner_y1 + 27),
                    cv2.FONT_HERSHEY_DUPLEX, 0.52,
                    (255, 255, 255), 1, cv2.LINE_AA)

        # Pulse effect for CRITICAL
        if alert.top_risk == RiskLevel.CRITICAL:
            pulse = int(abs(np.sin(time.time() * 4)) * 3)
            cv2.rectangle(canvas, (8 - pulse, banner_y1 - pulse),
                          (w_c - 8 + pulse, banner_y2 + pulse), color, 2)

    # ── Top HUD Bar ───────────────────────────────────────────────────────────

    def _draw_top_bar(
        self,
        canvas:     np.ndarray,
        site_mode:  SiteMode,
        stream_url: str,
        stream_fps: float,
        infer_ms:   float,
        connected:  bool,
    ) -> None:
        h_c, w_c = canvas.shape[:2]
        bar_h    = 44

        sub = canvas[0:bar_h, 0:w_c].copy()
        cv2.rectangle(sub, (0, 0), (w_c, bar_h), (16, 16, 16), -1)
        cv2.addWeighted(sub, 0.88, canvas[0:bar_h, 0:w_c], 0.12, 0, canvas[0:bar_h, 0:w_c])
        cv2.line(canvas, (0, bar_h), (w_c, bar_h), C_BORDER, 1)

        # Title
        cv2.putText(canvas, "HELMET VISION", (12, 28),
                    cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

        # Mode badge
        mode_text, mode_color = {
            SiteMode.STANDBY:  ("SAFE ZONE",   C_GREEN),
            SiteMode.ENTERING: ("ENTERING...", C_AMBER),
            SiteMode.ACTIVE:   ("ON SITE",     C_RED),
            SiteMode.LEAVING:  ("LEAVING...",  C_AMBER),
        }.get(site_mode, ("UNKNOWN", C_BORDER))

        bx1, bx2 = 190, 310
        cv2.rectangle(canvas, (bx1, 8), (bx2, 36), mode_color, -1)
        cv2.putText(canvas, mode_text, (bx1 + 8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 15, 15), 2, cv2.LINE_AA)

        # Stream source
        src = stream_url[:38] + "..." if len(stream_url) > 40 else stream_url
        cv2.putText(canvas, src, (325, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

        # Stats (right side)
        ai_str    = f" | AI: {infer_ms:.1f}ms" if infer_ms > 0 else ""
        stats_str = f"Stream: {stream_fps:.1f} fps | UI: {self._render_fps:.1f} fps{ai_str}"
        (sw, _), _ = cv2.getTextSize(stats_str, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(canvas, stats_str, (w_c - sw - 12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_ACCENT, 1, cv2.LINE_AA)

    # ── Bottom Status Bar ─────────────────────────────────────────────────────

    def _draw_bottom_bar(
        self,
        canvas:    np.ndarray,
        site_mode: SiteMode,
        alert:     Optional[AlertOutput],
    ) -> None:
        h_c, w_c  = canvas.shape[:2]
        bar_h     = 32
        y_start   = h_c - bar_h

        sub = canvas[y_start:h_c, 0:w_c].copy()
        cv2.rectangle(sub, (0, 0), (w_c, bar_h), (16, 16, 16), -1)
        cv2.addWeighted(sub, 0.88, canvas[y_start:h_c, 0:w_c], 0.12, 0,
                        canvas[y_start:h_c, 0:w_c])
        cv2.line(canvas, (0, y_start), (w_c, y_start), C_BORDER, 1)

        hazard_count = len(alert.active_hazards) if alert else 0
        risk_str     = alert.top_risk.value if alert else "LOW"
        risk_color   = RISK_COLORS.get(alert.top_risk if alert else RiskLevel.LOW, C_GREEN)

        status = f"Active Hazards: {hazard_count}  |  Risk: {risk_str}  |  Q: Quit  |  F: Force-active  |  S: Standby"
        cv2.putText(canvas, status, (12, y_start + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)

        # Risk indicator dot
        cv2.circle(canvas, (w_c - 20, y_start + 16), 8, risk_color, -1)

    # ── FPS Tracking ──────────────────────────────────────────────────────────

    def _update_fps(self) -> None:
        self._frame_count += 1
        now     = time.time()
        elapsed = now - self._last_fps_t
        if elapsed >= 0.5:
            self._render_fps  = self._frame_count / elapsed
            self._frame_count = 0
            self._last_fps_t  = now
