#!/usr/bin/env python3
"""
Helmet Vision — POV Camera Simulator
Streams a video file as MJPEG over HTTP at localhost:4000/stream.

Endpoints:
  GET  /stream          — MJPEG stream
  GET  /                — Web controls UI
  GET  /status          — JSON status (frame, total, fps, paused, files...)
  POST /play            — Resume playback
  POST /pause           — Pause playback
  POST /next            — Next video
  POST /prev            — Previous video
  POST /seek            — Seek to frame  { "frame": N }
  POST /select          — Select video by index { "index": N }
"""

import argparse
import glob
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

DEFAULT_PORT = 4000
VIDEOS_DIR   = Path(__file__).parent / "videos"

# ── Shared state ──────────────────────────────────────────────────────────────

class State:
    def __init__(self):
        self.lock          = threading.Lock()
        self.jpeg          = None       # latest JPEG bytes
        self.frame_idx     = 0          # current frame number
        self.total_frames  = 0          # total frames in current video
        self.video_idx     = 0          # index into video_files list
        self.video_files   = []         # full paths
        self.current_file  = ""         # basename of current video
        self.fps           = 30
        self.paused        = False
        self.running       = True
        # Control signals (set by HTTP handlers, consumed by reader thread)
        self.seek_to       = None       # frame number to seek to
        self.do_next       = False
        self.do_prev       = False
        self.select_idx    = None       # jump to specific video index

state = State()

# ── Video reader thread ───────────────────────────────────────────────────────

def find_videos():
    files = []
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"):
        files.extend(glob.glob(str(VIDEOS_DIR / ext)))
    return sorted(files)


def blank_frame(msg="No video files in simulator/videos/"):
    f = np.zeros((480, 640, 3), dtype=np.uint8)
    f[:] = (28, 28, 28)
    cv2.putText(f, "Helmet Vision Simulator", (30, 180),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 140, 0), 2)
    cv2.putText(f, msg, (30, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1)
    cv2.putText(f, "Add .mp4 files and refresh", (30, 280),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1)
    return f


def push_frame(frame: np.ndarray):
    _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    with state.lock:
        state.jpeg = jpg.tobytes()


def reader_thread():
    while state.running:
        files = find_videos()

        if not files:
            push_frame(blank_frame())
            with state.lock:
                state.video_files  = []
                state.current_file = ""
                state.total_frames = 0
                state.frame_idx    = 0
            time.sleep(1.0)
            continue

        with state.lock:
            state.video_files = files
            vi   = state.video_idx % len(files)
            state.video_idx = vi
            path = files[vi]
            state.current_file = os.path.basename(path)

        print(f"[SIM] Opening: {os.path.basename(path)}")
        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            print(f"[SIM] Cannot open: {path}")
            with state.lock:
                state.video_idx = (state.video_idx + 1) % len(files)
            time.sleep(0.5)
            continue

        src_fps     = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_delay = 1.0 / src_fps

        with state.lock:
            state.fps          = max(1, int(src_fps))
            state.total_frames = total
            state.frame_idx    = 0

        reload = False

        while state.running and not reload:
            # ── Handle control signals ────────────────────────────────────────
            with state.lock:
                # Video switch signals
                if state.select_idx is not None:
                    state.video_idx  = state.select_idx % len(files)
                    state.select_idx = None
                    reload = True
                    break
                if state.do_next:
                    state.do_next   = False
                    state.video_idx = (state.video_idx + 1) % len(files)
                    reload = True
                    break
                if state.do_prev:
                    state.do_prev   = False
                    state.video_idx = (state.video_idx - 1) % len(files)
                    reload = True
                    break
                # Seek signal
                if state.seek_to is not None:
                    target = max(0, min(state.seek_to, total - 1))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    state.frame_idx = target
                    state.seek_to   = None

                paused = state.paused

            # ── Paused: serve last frame, don't advance ───────────────────────
            if paused:
                time.sleep(0.05)
                continue

            # ── Read next frame ───────────────────────────────────────────────
            t0 = time.time()
            ok, frame = cap.read()

            if not ok:
                # End of video — loop back
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                with state.lock:
                    state.frame_idx = 0
                continue

            push_frame(frame)

            with state.lock:
                state.frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            # Pace to source FPS
            elapsed = time.time() - t0
            wait    = frame_delay - elapsed
            if wait > 0:
                time.sleep(wait)

        cap.release()

# ── HTML UI ───────────────────────────────────────────────────────────────────

CONTROLS_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Helmet Vision — Simulator</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#0e0e0e;color:#e8e8e8;font-family:'Segoe UI',sans-serif;padding:18px;max-width:1000px;margin:auto}
  h1{color:#ff8c00;font-size:1.4rem;margin-bottom:14px;letter-spacing:.5px}
  h1 span{color:#aaa;font-size:.9rem;font-weight:400;margin-left:8px}

  /* Stream */
  .stream-wrap{position:relative;background:#000;border:2px solid #2a2a2a;border-radius:8px;overflow:hidden;margin-bottom:14px}
  .stream-wrap img{width:100%;display:block}
  .stream-overlay{position:absolute;top:8px;right:10px;background:rgba(0,0,0,.6);
    border-radius:4px;padding:3px 8px;font-size:.75rem;color:#ff8c00;letter-spacing:.5px}

  /* Progress bar */
  .progress-wrap{margin-bottom:14px}
  .progress-label{display:flex;justify-content:space-between;font-size:.75rem;color:#888;margin-bottom:4px}
  #progress{width:100%;height:6px;-webkit-appearance:none;appearance:none;
    background:#2a2a2a;border-radius:3px;cursor:pointer;outline:none}
  #progress::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;
    border-radius:50%;background:#ff8c00;cursor:pointer;margin-top:-4px}
  #progress::-webkit-slider-runnable-track{height:6px;border-radius:3px;
    background:linear-gradient(to right,#ff8c00 var(--pct,0%),#2a2a2a var(--pct,0%))}

  /* Controls row */
  .controls{display:flex;align-items:center;gap:8px;margin-bottom:14px;flex-wrap:wrap}
  button{border:none;border-radius:6px;cursor:pointer;font-size:.9rem;font-weight:600;
    padding:8px 16px;transition:opacity .15s}
  button:hover{opacity:.82}
  button:active{opacity:.65}
  .btn-play {background:#22c55e;color:#000}
  .btn-pause{background:#f59e0b;color:#000}
  .btn-nav  {background:#2a2a2a;color:#e8e8e8;font-size:1.1rem;padding:8px 14px}
  .btn-nav:hover{background:#3a3a3a}

  /* Video list */
  .section-title{font-size:.8rem;color:#888;text-transform:uppercase;letter-spacing:.8px;margin-bottom:8px}
  .video-list{display:flex;flex-direction:column;gap:6px}
  .video-item{display:flex;align-items:center;gap:10px;background:#1a1a1a;border:1px solid #2a2a2a;
    border-radius:6px;padding:9px 12px;cursor:pointer;transition:background .15s}
  .video-item:hover{background:#242424}
  .video-item.active{border-color:#ff8c00;background:#1f1800}
  .video-thumb{width:36px;height:36px;background:#2a2a2a;border-radius:4px;
    display:flex;align-items:center;justify-content:center;font-size:1.2rem;flex-shrink:0}
  .video-name{font-size:.88rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}
  .video-dur{font-size:.75rem;color:#888;flex-shrink:0}

  /* Status bar */
  .status-bar{background:#141414;border:1px solid #222;border-radius:6px;
    padding:8px 12px;font-size:.78rem;color:#888;display:flex;gap:16px;flex-wrap:wrap}
  .status-bar b{color:#e8e8e8}

  /* Keyboard hints */
  .hints{margin-top:10px;font-size:.72rem;color:#555}
  kbd{background:#222;border:1px solid #444;border-radius:3px;padding:1px 5px;color:#aaa}
</style>
</head>
<body>

<h1>⛑️ Helmet Vision <span>POV Camera Simulator</span></h1>

<!-- Live stream -->
<div class="stream-wrap">
  <img id="stream" src="/stream" alt="stream">
  <div class="stream-overlay" id="badge">● LIVE</div>
</div>

<!-- Progress bar -->
<div class="progress-wrap">
  <div class="progress-label">
    <span id="time-cur">0:00</span>
    <span id="time-total">0:00</span>
  </div>
  <input type="range" id="progress" min="0" max="1000" value="0" step="1">
</div>

<!-- Playback controls -->
<div class="controls">
  <button class="btn-nav" id="btn-prev" title="Previous video (A)">⏮</button>
  <button class="btn-play" id="btn-playpause" onclick="togglePlay()">⏸ Pause</button>
  <button class="btn-nav" id="btn-next" title="Next video (D)">⏭</button>
</div>

<!-- Video list -->
<div class="section-title">Videos in simulator/videos/</div>
<div class="video-list" id="video-list">Loading...</div>

<!-- Status bar -->
<div class="status-bar" id="status-bar">Loading...</div>

<div class="hints">
  Keyboard: <kbd>Space</kbd> Play/Pause &nbsp;
  <kbd>A</kbd> Prev &nbsp; <kbd>D</kbd> Next &nbsp;
  <kbd>←</kbd><kbd>→</kbd> Seek ±5s &nbsp;
  <kbd>R</kbd> Restart
</div>

<script>
let paused   = false;
let fps      = 30;
let total    = 0;
let curFrame = 0;
let seeking  = false;
let videoFiles = [];
let activeIdx  = 0;

// ── API helpers ──────────────────────────────────────────────────────────────
const post = (url, body={}) =>
  fetch(url, {method:'POST', headers:{'Content-Type':'application/json'},
              body: JSON.stringify(body)});

// ── Play / Pause ─────────────────────────────────────────────────────────────
function togglePlay() {
  if (paused) {
    post('/play');
    paused = false;
  } else {
    post('/pause');
    paused = true;
  }
  updatePlayBtn();
}

function updatePlayBtn() {
  const btn = document.getElementById('btn-playpause');
  btn.textContent = paused ? '▶ Play' : '⏸ Pause';
  btn.className   = paused ? 'btn-play' : 'btn-pause';
}

// ── Navigation ───────────────────────────────────────────────────────────────
document.getElementById('btn-prev').onclick = () => post('/prev');
document.getElementById('btn-next').onclick = () => post('/next');

// ── Progress bar ─────────────────────────────────────────────────────────────
const bar = document.getElementById('progress');

bar.addEventListener('mousedown', () => { seeking = true; });
bar.addEventListener('touchstart', () => { seeking = true; });

bar.addEventListener('input', () => {
  if (!total) return;
  const frame = Math.round((bar.value / 1000) * total);
  document.getElementById('time-cur').textContent = fmtTime(frame / Math.max(1, fps));
  // Update track fill
  bar.style.setProperty('--pct', (bar.value / 10) + '%');
});

bar.addEventListener('change', () => {
  if (!total) return;
  const frame = Math.round((bar.value / 1000) * total);
  post('/seek', {frame});
  seeking = false;
});

// ── Video list ────────────────────────────────────────────────────────────────
function buildVideoList(files, activeFile) {
  const list = document.getElementById('video-list');
  if (!files.length) {
    list.innerHTML = '<div style="color:#555;padding:10px">No videos found. Add .mp4 files to simulator/videos/</div>';
    return;
  }
  list.innerHTML = files.map((f, i) => {
    const active = (f === activeFile) ? 'active' : '';
    return `<div class="video-item ${active}" onclick="selectVideo(${i})">
      <div class="video-thumb">🎬</div>
      <div class="video-name" title="${f}">${f}</div>
    </div>`;
  }).join('');
  videoFiles = files;
}

function selectVideo(idx) {
  post('/select', {index: idx});
}

// ── Status polling ────────────────────────────────────────────────────────────
function fmtTime(sec) {
  const s = Math.floor(sec);
  return `${Math.floor(s/60)}:${String(s%60).padStart(2,'0')}`;
}

async function poll() {
  try {
    const d = await (await fetch('/status')).json();

    fps      = d.fps || 30;
    total    = d.total_frames || 0;
    curFrame = d.frame_index  || 0;
    paused   = d.paused       || false;

    // Progress bar (don't update while user is dragging)
    if (!seeking && total > 0) {
      const pct = curFrame / total;
      bar.value = Math.round(pct * 1000);
      bar.style.setProperty('--pct', (pct * 100).toFixed(2) + '%');
      document.getElementById('time-cur').textContent   = fmtTime(curFrame / fps);
      document.getElementById('time-total').textContent = fmtTime(total    / fps);
    }

    // Play/pause button
    updatePlayBtn();

    // Video list
    buildVideoList(d.video_files || [], d.current_file || '');

    // Status bar
    document.getElementById('status-bar').innerHTML =
      `File: <b>${d.current_file || 'none'}</b> &nbsp;|&nbsp;
       Frame: <b>${curFrame}</b> / <b>${total}</b> &nbsp;|&nbsp;
       FPS: <b>${fps}</b> &nbsp;|&nbsp;
       State: <b>${paused ? '⏸ Paused' : '▶ Playing'}</b>`;

    // Badge
    document.getElementById('badge').textContent = paused ? '⏸ PAUSED' : '● LIVE';

  } catch(e) {
    document.getElementById('status-bar').innerHTML = '<span style="color:#f87171">⚠ Cannot reach simulator</span>';
  }
}

setInterval(poll, 400);
poll();

// ── Keyboard shortcuts ────────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  switch(e.key) {
    case ' ':      e.preventDefault(); togglePlay(); break;
    case 'a': case 'A': post('/prev'); break;
    case 'd': case 'D': post('/next'); break;
    case 'r': case 'R': post('/seek', {frame: 0}); break;
    case 'ArrowLeft':
      e.preventDefault();
      post('/seek', {frame: Math.max(0, curFrame - Math.round(fps * 5))});
      break;
    case 'ArrowRight':
      e.preventDefault();
      post('/seek', {frame: Math.min(total - 1, curFrame + Math.round(fps * 5))});
      break;
  }
});
</script>
</body>
</html>
"""

# ── HTTP handler ──────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        # Suppress noisy per-frame stream logs
        if "/stream" not in (args[0] if args else ""):
            print(f"[SIM] {self.address_string()} — {fmt % args}")

    # ── GET ───────────────────────────────────────────────────────────────────

    def do_GET(self):
        if self.path == "/stream":
            self._serve_stream()
        elif self.path == "/status":
            self._serve_status()
        elif self.path in ("/", "/index.html"):
            self._serve_html()
        else:
            self.send_error(404)

    # ── POST ──────────────────────────────────────────────────────────────────

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = {}
        if length:
            try:
                body = json.loads(self.rfile.read(length))
            except Exception:
                pass

        if self.path == "/play":
            with state.lock:
                state.paused = False
            self._ok("playing")

        elif self.path == "/pause":
            with state.lock:
                state.paused = True
            self._ok("paused")

        elif self.path == "/next":
            with state.lock:
                state.do_next = True
            self._ok("next")

        elif self.path == "/prev":
            with state.lock:
                state.do_prev = True
            self._ok("prev")

        elif self.path == "/seek":
            frame = int(body.get("frame", 0))
            with state.lock:
                state.seek_to = frame
            self._ok(f"seek:{frame}")

        elif self.path == "/select":
            idx = int(body.get("index", 0))
            with state.lock:
                state.select_idx = idx
            self._ok(f"select:{idx}")

        else:
            self.send_error(404)

    # ── Responders ────────────────────────────────────────────────────────────

    def _serve_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            while state.running:
                with state.lock:
                    jpg = state.jpeg
                    fps = state.fps
                if jpg is None:
                    time.sleep(0.05)
                    continue
                hdr = (b"--frame\r\nContent-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                self.wfile.write(hdr + jpg + b"\r\n")
                self.wfile.flush()
                time.sleep(1.0 / max(1, fps))
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _serve_status(self):
        with state.lock:
            d = {
                "current_file":  state.current_file,
                "frame_index":   state.frame_idx,
                "total_frames":  state.total_frames,
                "fps":           state.fps,
                "paused":        state.paused,
                "video_count":   len(state.video_files),
                "video_files":   [os.path.basename(f) for f in state.video_files],
            }
        body = json.dumps(d).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_html(self):
        body = CONTROLS_HTML.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _ok(self, msg):
        body = json.dumps({"ok": True, "msg": msg}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Helmet Vision POV Simulator")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    threading.Thread(target=reader_thread, daemon=True).start()

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)

    print("=" * 52)
    print("  Helmet Vision — POV Camera Simulator")
    print("=" * 52)
    print(f"  Stream   : http://localhost:{args.port}/stream")
    print(f"  Controls : http://localhost:{args.port}/")
    print(f"  Videos   : {VIDEOS_DIR}")
    print()
    print("  UI Controls:")
    print("    ▶/⏸  Play / Pause")
    print("    ⏮ ⏭  Previous / Next video")
    print("    ━━━  Progress bar — click or drag to seek")
    print("    🎬   Click any video in the list to switch")
    print()
    print("  Keyboard:")
    print("    Space      Play / Pause")
    print("    A / D      Previous / Next video")
    print("    ← / →      Seek ±5 seconds")
    print("    R          Restart from beginning")
    print("  Ctrl+C to quit")
    print("=" * 52)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SIM] Shutting down.")
        state.running = False

if __name__ == "__main__":
    main()
