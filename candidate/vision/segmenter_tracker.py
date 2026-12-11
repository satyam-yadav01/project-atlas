"""
High-FPS local segmentation, morphological mask cleaning, and spatial geometry extraction.
All spatial metrics (centroid, area, bbox, oriented angle) are computed directly from the binary mask.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def clean_binary_mask(
    raw_mask: np.ndarray,
    prev_centroid: Optional[Tuple[float, float]] = None,
    min_area_px: int = 120,
) -> np.ndarray:
    """Morphological open/close + best connected-component selection."""
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(raw_mask, dtype=np.uint8)

    best_label = -1
    best_score = -1.0
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        if prev_centroid is not None:
            dist = math.hypot(centroids[lbl][0] - prev_centroid[0], centroids[lbl][1] - prev_centroid[1])
            score = area / (1.0 + 0.02 * dist)
        else:
            score = area
        if score > best_score:
            best_score = score
            best_label = lbl

    if best_label == -1:
        return np.zeros_like(raw_mask, dtype=np.uint8)

    out = np.zeros_like(raw_mask, dtype=np.uint8)
    out[labels == best_label] = 255
    return out


def extract_mask_geometry(mask: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Compute exact spatial geometry directly from a cleaned binary mask (0 / 255):
    - centroid_px, centroid_norm
    - tight axis-aligned bbox [x, y, w, h]
    - principal-axis orientation_deg in [-90, 90) from central image moments
    - oriented bounding box corners (minAreaRect)
    - area_px and area_pct
    """
    h, w = mask.shape[:2]
    m = cv2.moments(mask, binaryImage=True)
    area_px = float(m["m00"])
    if area_px < 1.0:
        return None

    cx = float(m["m10"] / area_px)
    cy = float(m["m01"] / area_px)

    # Principal-axis angle from second-order central moments
    mu20 = m["mu20"]
    mu02 = m["mu02"]
    mu11 = m["mu11"]
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(angle_rad)

    ys, xs = np.where(mask > 0)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bbox = [x_min, y_min, x_max - x_min + 1, y_max - y_min + 1]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_pts: List[List[int]] = []
    if contours:
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        obb_pts = np.int32(cv2.boxPoints(rect)).tolist()

    return {
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / w, 5), round(cy / h, 5)],
        "bbox": bbox,
        "obb_points": obb_pts,
        "orientation_deg": round(orientation_deg, 2),
        "area_px": int(round(area_px)),
        "area_pct": round(100.0 * area_px / float(w * h), 3),
    }


class FastMaskTracker:
    """
    Fast local color-model + ROI segmentation tracker.
    Initialized/refreshed by async VLM grounding; runs at high FPS on CPU.
    """

    def __init__(
        self,
        max_jump_frac: float = 0.25,
        lost_patience: int = 4,
        min_area_px: int = 120,
    ) -> None:
        self.max_jump_frac = max_jump_frac
        self.lost_patience = lost_patience
        self.min_area_px = min_area_px

        self._hist: Optional[np.ndarray] = None
        self._last_bbox: Optional[List[int]] = None
        self._last_centroid: Optional[Tuple[float, float]] = None
        self._last_ts_ms: Optional[float] = None
        self._velocity_px_s: Tuple[float, float] = (0.0, 0.0)
        self._miss_count: int = 0
        self.status: str = "REACQUIRING"

    def update_from_grounding(self, frame_bgr: np.ndarray, grounding: Dict[str, Any]) -> None:
        """Update target appearance model and ROI from an async grounding result."""
        if not grounding.get("found") or not grounding.get("bbox_px"):
            self._miss_count += 1
            if self._miss_count >= self.lost_patience:
                self.status = "LOST"
                self._last_bbox = None
            return

        h, w = frame_bgr.shape[:2]
        x, y, bw, bh = grounding["bbox_px"]
        x1 = max(0, min(w - 1, int(x)))
        y1 = max(0, min(h - 1, int(y)))
        x2 = max(x1 + 1, min(w, int(x + bw)))
        y2 = max(y1 + 1, min(h, int(y + bh)))

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Focus on core pixels inside the grounded box to avoid background bleed
        rh, rw = hsv_roi.shape[:2]
        pad_y, pad_x = int(rh * 0.15), int(rw * 0.15)
        core = hsv_roi[pad_y : max(pad_y + 1, rh - pad_y), pad_x : max(pad_x + 1, rw - pad_x)]
        sat_mask = cv2.inRange(core, (0, 40, 40), (180, 255, 255))
        if cv2.countNonZero(sat_mask) < 20:
            sat_mask = None

        hist = cv2.calcHist([core], [0, 1], sat_mask, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)

        self._hist = hist
        self._last_bbox = [x1, y1, x2 - x1, y2 - y1]
        self._last_centroid = (x1 + 0.5 * (x2 - x1), y1 + 0.5 * (y2 - y1))
        self._miss_count = 0
        self.status = "TRACKING"

    def segment_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Segment and track target on the current frame. Never blocks."""
        h, w = frame_bgr.shape[:2]
        empty_mask = np.zeros((h, w), dtype=np.uint8)

        if self._hist is None:
            self.status = "REACQUIRING" if self._miss_count < self.lost_patience else "LOST"
            return empty_mask, self._empty_metrics()

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        prob = cv2.calcBackProject([hsv], [0, 1], self._hist, [0, 180, 0, 256], 1.0)
        cv2.GaussianBlur(prob, (5, 5), 0, dst=prob)

        # Search inside expanded ROI if tracking, else full frame during reacquisition
        if self._last_bbox is not None and self.status == "TRACKING":
            x, y, bw, bh = self._last_bbox
            pad = max(36, int(0.9 * max(bw, bh)))
            rx1 = max(0, x - pad)
            ry1 = max(0, y - pad)
            rx2 = min(w, x + bw + pad)
            ry2 = min(h, y + bh + pad)
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            roi_mask[ry1:ry2, rx1:rx2] = 255
            prob = cv2.bitwise_and(prob, roi_mask)

        _, raw_mask = cv2.threshold(prob, 45, 255, cv2.THRESH_BINARY)
        mask = clean_binary_mask(raw_mask, prev_centroid=self._last_centroid, min_area_px=self.min_area_px)
        geom = extract_mask_geometry(mask)

        # Reject impossible teleports
        if geom is not None and self._last_centroid is not None and self.status == "TRACKING":
            cx, cy = geom["centroid_px"]
            jump = math.hypot(cx - self._last_centroid[0], cy - self._last_centroid[1])
            if jump > self.max_jump_frac * math.hypot(w, h):
                geom = None
                mask = empty_mask

        if geom is None:
            self._miss_count += 1
            self.status = "LOST" if self._miss_count >= self.lost_patience else "REACQUIRING"
            self._velocity_px_s = (0.0, 0.0)
            return empty_mask, self._empty_metrics()

        # Valid mask found
        cx, cy = geom["centroid_px"]
        if self._last_centroid is not None and self._last_ts_ms is not None:
            dt_s = max(1e-3, (timestamp_ms - self._last_ts_ms) / 1000.0)
            vx = (cx - self._last_centroid[0]) / dt_s
            vy = (cy - self._last_centroid[1]) / dt_s
            self._velocity_px_s = (round(vx, 2), round(vy, 2))

        self._last_centroid = (cx, cy)
        self._last_bbox = geom["bbox"]
        self._last_ts_ms = timestamp_ms
        self._miss_count = 0
        self.status = "TRACKING"

        geom["velocity_px_s"] = [self._velocity_px_s[0], self._velocity_px_s[1]]
        geom["status"] = self.status
        return mask, geom

    def _empty_metrics(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "obb_points": [],
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
            "velocity_px_s": [0.0, 0.0],
        }