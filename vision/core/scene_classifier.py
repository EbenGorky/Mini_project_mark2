"""
Scene Classifier — Visual gate that determines if the worker is on a
construction site or in a safe zone.

Uses a fine-tuned MobileNetV3-Large CNN.
Runs every N frames (configurable) to minimize GPU cost.
Applies hysteresis: requires K consecutive confident reads before switching mode.

Modes:
  STANDBY  — Safe zone. Hazard pipeline is OFF.
  ENTERING — Accumulating votes. Transitioning toward ACTIVE.
  ACTIVE   — Construction site confirmed. Hazard pipeline is ON.
  LEAVING  — Accumulating votes. Transitioning toward STANDBY.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


class SiteMode(str, Enum):
    STANDBY  = "STANDBY"
    ENTERING = "ENTERING"
    ACTIVE   = "ACTIVE"
    LEAVING  = "LEAVING"


# ImageNet normalization (MobileNetV3 pretrained)
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


class SceneClassifier:
    """
    Lightweight MobileNetV3-Large binary classifier.
    Class 0 = SAFE_ZONE, Class 1 = CONSTRUCTION_SITE
    """

    # Must match ImageFolder alphabetical order: construction_site=0, safe_zone=1
    CLASS_SITE = 0
    CLASS_SAFE = 1

    def __init__(self, config: Dict[str, Any], device: str = "cuda:0") -> None:
        scene_cfg = config.get("scene", {})

        self.check_every_n    = int(scene_cfg.get("check_every_n_frames", 30))
        self.conf_threshold   = float(scene_cfg.get("confidence_threshold", 0.80))
        self.activation_votes = int(scene_cfg.get("activation_votes", 8))
        self.deactivation_votes = int(scene_cfg.get("deactivation_votes", 10))
        # Resolve model path relative to this file's parent (vision/)
        _raw_path = scene_cfg.get("model_path", "models/scene_classifier.pt")
        _base     = Path(__file__).parent.parent  # vision/
        self.model_path = (_base / _raw_path).resolve()

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"[SCENE] Classifier device: {self.device}")

        self._model: Optional[nn.Module] = None
        self._load_model()

        # State machine
        self._mode            = SiteMode.STANDBY
        self._site_votes      = 0
        self._safe_votes      = 0
        self._frame_counter   = 0
        self._last_confidence = 0.0
        self._last_label      = "SAFE_ZONE"

    # ── Model Loading ─────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        """Load fine-tuned weights if available, else use ImageNet pretrained."""
        model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2)

        # Replace classifier head for binary output
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, 2)

        if self.model_path.exists():
            print(f"[SCENE] Loading fine-tuned weights: {self.model_path}")
            state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state_dict)
        else:
            print(f"[SCENE] No fine-tuned weights found at {self.model_path}.")
            print(f"[SCENE] Running with ImageNet pretrained weights (reduced accuracy).")
            print(f"[SCENE] Run vision/train/train_scene_classifier.py to train.")

        model.eval()
        model.to(self.device)
        self._model = model

    # ── Inference ─────────────────────────────────────────────────────────────

    def update(self, frame: np.ndarray) -> Tuple[SiteMode, float, str]:
        """
        Call every frame. Runs inference every check_every_n frames.
        Returns (current_mode, confidence, label).
        """
        self._frame_counter += 1

        if self._frame_counter % self.check_every_n != 0:
            return self._mode, self._last_confidence, self._last_label

        label, confidence = self._infer(frame)
        self._last_confidence = confidence
        self._last_label      = label

        self._update_state(label, confidence)
        return self._mode, confidence, label

    def _infer(self, frame: np.ndarray) -> Tuple[str, float]:
        """Run one forward pass. Returns (label, confidence)."""
        if self._model is None:
            return "SAFE_ZONE", 0.0

        # BGR → RGB for PIL
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = _TRANSFORM(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self._model(tensor)
            probs  = torch.softmax(logits, dim=1)[0]

        site_prob = float(probs[self.CLASS_SITE])
        safe_prob = float(probs[self.CLASS_SAFE])

        if site_prob > safe_prob:
            return "CONSTRUCTION_SITE", site_prob
        else:
            return "SAFE_ZONE", safe_prob

    def _update_state(self, label: str, confidence: float) -> None:
        """Hysteresis state machine — slow to activate, slow to deactivate."""
        is_confident = confidence >= self.conf_threshold
        is_site      = label == "CONSTRUCTION_SITE"

        if is_confident and is_site:
            self._site_votes += 1
            self._safe_votes  = 0
        elif is_confident and not is_site:
            self._safe_votes += 1
            self._site_votes  = 0
        # Low confidence — don't count either way

        # Activate: enough consecutive site votes from any non-active state
        if self._site_votes >= self.activation_votes:
            self._mode       = SiteMode.ACTIVE
            self._site_votes = 0
            self._safe_votes = 0
            print("[SCENE] ✅ Construction site confirmed — ACTIVE mode")

        # Deactivate: enough consecutive safe votes from any non-standby state
        elif self._safe_votes >= self.deactivation_votes:
            self._mode       = SiteMode.STANDBY
            self._site_votes = 0
            self._safe_votes = 0
            print("[SCENE] 🔕 Safe zone confirmed — STANDBY mode")

        # Transitional states
        elif self._site_votes > 0 and self._mode != SiteMode.ACTIVE:
            self._mode = SiteMode.ENTERING
        elif self._safe_votes > 0 and self._mode != SiteMode.STANDBY:
            self._mode = SiteMode.LEAVING

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def mode(self) -> SiteMode:
        return self._mode

    @property
    def is_active(self) -> bool:
        """True when hazard detection should run."""
        return self._mode in (SiteMode.ACTIVE, SiteMode.ENTERING)

    def force_active(self) -> None:
        """Override for testing — force ACTIVE mode."""
        self._mode = SiteMode.ACTIVE

    def force_standby(self) -> None:
        """Override for testing — force STANDBY mode."""
        self._mode = SiteMode.STANDBY
