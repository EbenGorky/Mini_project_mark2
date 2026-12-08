"""
Stream Capture — threaded MJPEG frame grabber.
Always holds the latest frame; never blocks the main pipeline.
Supports MJPEG HTTP streams (ESP32-CAM / simulator) and local video files.
"""

from __future__ import annotations

import threading
import time
import urllib.request
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np


class StreamState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTING   = "connecting"
    CONNECTED    = "connected"
    RECONNECTING = "reconnecting"
    OFFLINE      = "offline"
    ERROR        = "error"


class StreamCapture:
    """
    Background thread that continuously reads frames from an MJPEG stream
    or video file. The main thread calls get_latest_frame() at any time
    without blocking.
    """

    def __init__(
        self,
        source: str,
        is_video_file: bool = False,
        reconnect_interval: float = 3.0,
        loop_video: bool = True,
    ) -> None:
        self.source             = source
        self.is_video_file      = is_video_file
        self.reconnect_interval = reconnect_interval
        self.loop_video         = loop_video

        self._lock              = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._timestamp: float  = 0.0
        self._state             = StreamState.DISCONNECTED
        self._thread: Optional[threading.Thread] = None
        self._running           = False
        self._reconnect_count   = 0

        # FPS tracking
        self._fps_counter       = 0
        self._fps_last_time     = time.time()
        self._fps               = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def get_latest_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Returns (has_frame, frame, timestamp). Non-blocking."""
        with self._lock:
            if self._frame is None:
                return False, None, 0.0
            return True, self._frame.copy(), self._timestamp

    def get_state(self) -> StreamState:
        with self._lock:
            return self._state

    def get_fps(self) -> float:
        with self._lock:
            return self._fps

    def get_reconnect_count(self) -> int:
        with self._lock:
            return self._reconnect_count

    def change_source(self, source: str, is_video_file: bool = False) -> None:
        """Hot-swap the stream source without restarting the thread."""
        with self._lock:
            self.source        = source
            self.is_video_file = is_video_file
            self._frame        = None
            self._state        = StreamState.CONNECTING
            self._reconnect_count = 0

    # ── Internal Thread ───────────────────────────────────────────────────────

    def _run(self) -> None:
        while self._running:
            with self._lock:
                source        = self.source
                is_video_file = self.is_video_file

            if is_video_file:
                self._read_video_file(source)
            else:
                self._read_mjpeg_stream(source)

            if not self._running:
                break

            with self._lock:
                self._state = StreamState.RECONNECTING
                self._reconnect_count += 1

            time.sleep(self.reconnect_interval)

    def _read_video_file(self, path: str) -> None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            with self._lock:
                self._state = StreamState.ERROR
            return

        with self._lock:
            self._state = StreamState.CONNECTED

        while self._running:
            # Check for source change
            with self._lock:
                if self.source != path or not self.is_video_file:
                    break

            ok, frame = cap.read()
            if not ok:
                if self.loop_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            self._push_frame(frame)
            time.sleep(1.0 / 30.0)

        cap.release()

    def _read_mjpeg_stream(self, source: str) -> None:
        url = source if source.startswith("http") else f"http://{source}:4000/stream"

        with self._lock:
            self._state = StreamState.CONNECTING

        try:
            req = urllib.request.urlopen(url, timeout=5)
        except Exception as exc:
            print(f"[CAPTURE] Cannot connect to {url}: {exc}")
            with self._lock:
                self._state = StreamState.OFFLINE
            return

        with self._lock:
            self._state = StreamState.CONNECTED

        buf = b""
        try:
            while self._running:
                # Check for source change
                with self._lock:
                    if self.source != source:
                        break

                chunk = req.read(4096)
                if not chunk:
                    break
                buf += chunk

                # Find JPEG boundaries
                start = buf.find(b"\xff\xd8")
                end   = buf.find(b"\xff\xd9")
                if start != -1 and end != -1 and end > start:
                    jpg_data = buf[start:end + 2]
                    buf = buf[end + 2:]

                    arr   = np.frombuffer(jpg_data, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        self._push_frame(frame)

        except Exception as exc:
            print(f"[CAPTURE] Stream error: {exc}")
        finally:
            try:
                req.close()
            except Exception:
                pass
            with self._lock:
                self._state = StreamState.OFFLINE

    def _push_frame(self, frame: np.ndarray) -> None:
        now = time.time()
        with self._lock:
            self._frame     = frame
            self._timestamp = now
            self._fps_counter += 1
            elapsed = now - self._fps_last_time
            if elapsed >= 1.0:
                self._fps          = self._fps_counter / elapsed
                self._fps_counter  = 0
                self._fps_last_time = now
