"""
Alert Manager
Handles audio alerts via the laptop speaker and incident logging.

Audio: Uses pw-play (PipeWire) or paplay (PulseAudio) to play tones.
       Generates tones on-the-fly using numpy — no audio files needed.
Logging: CSV + JSONL event log + annotated JPEG snapshots.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .risk_engine import AlertOutput, RiskLevel


# Tone frequencies per risk level (Hz)
TONE_FREQUENCIES = {
    RiskLevel.CRITICAL: [1200, 800, 1200, 800],   # Alternating urgent
    RiskLevel.HIGH:     [880, 880],                # Double beep
    RiskLevel.MEDIUM:   [660],                     # Single beep
    RiskLevel.LOW:      [],                        # Silent
}

TONE_DURATION_MS = 180   # Duration of each beep
TONE_SAMPLE_RATE = 22050


class AlertManager:
    """Plays audio alerts and logs incidents to disk."""

    def __init__(self, config: Dict[str, Any]) -> None:
        alert_cfg = config.get("alerts", {})

        self.audio_enabled    = bool(alert_cfg.get("audio_enabled", True))
        self.log_enabled      = bool(alert_cfg.get("log_events", True))
        self.save_snapshots   = bool(alert_cfg.get("save_snapshots", True))
        self.log_dir          = Path(alert_cfg.get("log_dir", "logs"))

        self.log_dir.mkdir(parents=True, exist_ok=True)
        (self.log_dir / "snapshots").mkdir(exist_ok=True)

        self._csv_path  = self.log_dir / "events.csv"
        self._jsonl_path = self.log_dir / "events.jsonl"
        self._audio_lock = threading.Lock()
        self._audio_busy = False

        self._init_csv()

    def process(
        self,
        alert: AlertOutput,
        frame: Optional[np.ndarray] = None,
    ) -> None:
        """Call every frame with the risk engine output."""
        if not alert.is_on_site or alert.top_risk == RiskLevel.LOW:
            return

        if alert.should_alert:
            self._play_audio(alert.top_risk)

        if alert.top_risk >= RiskLevel.HIGH:
            self._log_event(alert)
            if self.save_snapshots and frame is not None:
                self._save_snapshot(alert, frame)

    # ── Audio ─────────────────────────────────────────────────────────────────

    def _play_audio(self, risk: RiskLevel) -> None:
        """Play a non-blocking audio tone via system audio."""
        if not self.audio_enabled:
            return

        freqs = TONE_FREQUENCIES.get(risk, [])
        if not freqs:
            return

        thread = threading.Thread(
            target=self._play_tones,
            args=(freqs,),
            daemon=True,
        )
        thread.start()

    def _play_tones(self, frequencies: List[int]) -> None:
        with self._audio_lock:
            if self._audio_busy:
                return
            self._audio_busy = True

        try:
            samples_per_tone = int(TONE_SAMPLE_RATE * TONE_DURATION_MS / 1000)
            silence_samples  = int(TONE_SAMPLE_RATE * 0.06)  # 60ms gap between beeps
            audio_data       = np.array([], dtype=np.int16)

            for freq in frequencies:
                t     = np.linspace(0, TONE_DURATION_MS / 1000, samples_per_tone, False)
                wave  = np.sin(2 * np.pi * freq * t)
                # Apply fade in/out to avoid clicks
                fade  = np.ones_like(wave)
                fade_len = min(200, samples_per_tone // 4)
                fade[:fade_len]  = np.linspace(0, 1, fade_len)
                fade[-fade_len:] = np.linspace(1, 0, fade_len)
                wave  = (wave * fade * 28000).astype(np.int16)
                silence = np.zeros(silence_samples, dtype=np.int16)
                audio_data = np.concatenate([audio_data, wave, silence])

            # Write raw PCM to temp file and play
            with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as f:
                f.write(audio_data.tobytes())
                tmp_path = f.name

            # Try pw-play (PipeWire) first, then paplay (PulseAudio), then aplay
            played = False
            for cmd in [
                ["pw-play", "--rate", str(TONE_SAMPLE_RATE), "--channels", "1",
                 "--format", "s16", tmp_path],
                ["paplay", "--raw", "--rate", str(TONE_SAMPLE_RATE),
                 "--channels=1", "--format=s16le", tmp_path],
                ["aplay", "-r", str(TONE_SAMPLE_RATE), "-c", "1",
                 "-f", "S16_LE", tmp_path],
            ]:
                try:
                    subprocess.run(cmd, timeout=3, capture_output=True)
                    played = True
                    break
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    continue

            if not played:
                print(f"[ALERT] Audio: no audio player found (pw-play/paplay/aplay)")

            os.unlink(tmp_path)

        finally:
            with self._audio_lock:
                self._audio_busy = False

    # ── Logging ───────────────────────────────────────────────────────────────

    def _init_csv(self) -> None:
        if not self._csv_path.exists():
            with open(self._csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "risk_level", "hazard_type", "message", "confidence"])

    def _log_event(self, alert: AlertOutput) -> None:
        if not self.log_enabled:
            return

        ts  = datetime.now().isoformat()
        top = alert.active_hazards[0] if alert.active_hazards else None
        conf = top.confidence if top else 0.0

        row = [ts, alert.top_risk.value, alert.top_hazard_type, alert.top_message, f"{conf:.2f}"]

        with open(self._csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        record = {
            "timestamp":    ts,
            "risk_level":   alert.top_risk.value,
            "hazard_type":  alert.top_hazard_type,
            "message":      alert.top_message,
            "confidence":   conf,
            "hazard_count": len(alert.active_hazards),
        }
        with open(self._jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _save_snapshot(self, alert: AlertOutput, frame: np.ndarray) -> None:
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{alert.top_risk.value}_{alert.top_hazard_type}_{ts}.jpg"
        path     = self.log_dir / "snapshots" / filename

        annotated = frame.copy()
        cv2.putText(
            annotated,
            f"{alert.top_risk.value}: {alert.top_message[:60]}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(path), annotated)
