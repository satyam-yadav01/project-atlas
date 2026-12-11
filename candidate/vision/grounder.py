"""
Async plain-English object grounder (non-blocking).
Supports OpenAI-compatible and Gemini REST APIs via environment variables,
plus a deterministic offline/mock mode for local testing and FPS benchmarking.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

GROUNDING_SYSTEM_PROMPT = (
    "You locate a single target object in an image from a plain-English description. "
    "Return ONLY strict JSON with no markdown: "
    '{"found": true/false, "bbox_norm": [x1, y1, x2, y2], "confidence": 0.0-1.0}. '
    "Coordinates are normalized to [0, 1] (top-left to bottom-right). "
    "If the object is not visible, return {\"found\": false, \"bbox_norm\": null, \"confidence\": 0.0}."
)


def _load_dotenv() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class VisionGrounder:
    """Background-threaded VLM/LLM grounder that never blocks the frame loop."""

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 12.0,
    ) -> None:
        _load_dotenv()
        self.api_url = (api_url or os.environ.get("VISION_API_URL", "")).strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY", "")).strip()
        self.model = (model or os.environ.get("VISION_MODEL", "gpt-4o-mini")).strip()
        self.timeout_s = timeout_s

        if mode == "auto":
            self.mode = "api" if (self.api_url and self.api_key) else "offline"
        else:
            self.mode = mode

        self._lock = threading.Lock()
        self._in_flight = False
        self._latest_result: Optional[Dict[str, Any]] = None
        self._last_sync_ts_ms: Optional[float] = None

    def request_grounding(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        timestamp_ms: float,
    ) -> bool:
        """Non-blocking trigger. Returns True if a new background job was started."""
        with self._lock:
            if self._in_flight:
                return False
            self._in_flight = True

        frame_copy = frame_bgr.copy()
        t = threading.Thread(
            target=self._worker,
            args=(frame_copy, prompt, timestamp_ms),
            daemon=True,
        )
        t.start()
        return True

    def poll_result(self) -> Optional[Dict[str, Any]]:
        """Non-blocking poll. Consumes and returns the latest grounding result if ready."""
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            return res

    def sync_age_ms(self, now_ms: float) -> Optional[float]:
        with self._lock:
            if self._last_sync_ts_ms is None:
                return None
            return max(0.0, round(now_ms - self._last_sync_ts_ms, 2))

    def _worker(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float) -> None:
        try:
            if self.mode == "api":
                res = self._call_live_api(frame_bgr, prompt)
            else:
                res = self._offline_ground(frame_bgr, prompt)
            res["timestamp_ms"] = timestamp_ms
            res["wall_ms"] = time.perf_counter() * 1000.0
            with self._lock:
                self._latest_result = res
                self._last_sync_ts_ms = timestamp_ms
        except Exception as exc:
            with self._lock:
                self._latest_result = {
                    "found": False,
                    "bbox_px": None,
                    "confidence": 0.0,
                    "error": str(exc),
                    "timestamp_ms": timestamp_ms,
                }
        finally:
            with self._lock:
                self._in_flight = False

    def _call_live_api(self, frame_bgr: np.ndarray, prompt: str) -> Dict[str, Any]:
        h, w = frame_bgr.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("Failed to encode frame for VLM request.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        is_gemini = "generativelanguage.googleapis.com" in self.api_url
        if is_gemini:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{GROUNDING_SYSTEM_PROMPT}\nTarget: {prompt}"},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }
                ]
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Locate: {prompt}"},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    },
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        if is_gemini:
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = raw["choices"][0]["message"]["content"]

        parsed = self._extract_json(text)
        found = bool(parsed.get("found", False))
        bbox_norm = parsed.get("bbox_norm")
        if not found or not bbox_norm or len(bbox_norm) != 4:
            return {"found": False, "bbox_px": None, "confidence": 0.0}

        x1 = int(np.clip(bbox_norm[0], 0.0, 1.0) * w)
        y1 = int(np.clip(bbox_norm[1], 0.0, 1.0) * h)
        x2 = int(np.clip(bbox_norm[2], 0.0, 1.0) * w)
        y2 = int(np.clip(bbox_norm[3], 0.0, 1.0) * h)
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return {"found": False, "bbox_px": None, "confidence": 0.0}

        return {
            "found": True,
            "bbox_px": [x1, y1, x2 - x1, y2 - y1],
            "confidence": float(parsed.get("confidence", 0.85)),
        }

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {"found": False}
        return json.loads(match.group(0))

    def _offline_ground(self, frame_bgr: np.ndarray, prompt: str) -> Dict[str, Any]:
        """
        Lightweight local color + saliency grounder for offline testing & benchmarking.
        Parses common color keywords from the plain-English prompt.
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        p = prompt.lower()

        if "red" in p:
            m1 = cv2.inRange(hsv, (0, 90, 70), (12, 255, 255))
            m2 = cv2.inRange(hsv, (168, 90, 70), (180, 255, 255))
            mask = cv2.bitwise_or(m1, m2)
        elif "green" in p:
            mask = cv2.inRange(hsv, (38, 70, 60), (88, 255, 255))
        elif "blue" in p:
            mask = cv2.inRange(hsv, (95, 80, 60), (135, 255, 255))
        elif "yellow" in p or "orange" in p:
            mask = cv2.inRange(hsv, (14, 90, 80), (36, 255, 255))
        else:
            # Generic high-saturation foreground saliency
            mask = cv2.inRange(hsv, (0, 80, 70), (180, 255, 255))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return {"found": False, "bbox_px": None, "confidence": 0.0}

        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = int(np.argmax(areas)) + 1
        area = int(stats[best_idx, cv2.CC_STAT_AREA])
        if area < 150:
            return {"found": False, "bbox_px": None, "confidence": 0.0}

        x = int(stats[best_idx, cv2.CC_STAT_LEFT])
        y = int(stats[best_idx, cv2.CC_STAT_TOP])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        return {"found": True, "bbox_px": [x, y, bw, bh], "confidence": 0.9}