"""
PROJECT ATLAS — Level 3 Runner (Dual Input: Video File or Live Stream).
Exposes `process_frame(frame, timestamp_ms, description)` and CLI flags:
  python candidate/vision/runner.py --prompt "the red object" --video path/to/video.mp4
  python candidate/vision/runner.py --prompt "the red object" --live 0
  python candidate/vision/runner.py --prompt "the red object" --live path/to/frames_dir
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import FastMaskTracker


class VisionPipeline:
    def __init__(
        self,
        grounder_mode: str = "auto",
        reground_interval_frames: int = 30,
    ) -> None:
        self.grounder = VisionGrounder(mode=grounder_mode)
        self.tracker = FastMaskTracker()
        self.reground_interval_frames = reground_interval_frames
        self.frame_idx = 0

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> Tuple[Dict[str, Any], np.ndarray]:
        t0 = time.perf_counter()

        # 1. Poll any completed async grounding result (non-blocking)
        g_res = self.grounder.poll_result()
        if g_res is not None:
            self.tracker.update_from_grounding(frame, g_res)

        # 2. Trigger async grounding on startup, lost/reacquiring, or periodic keyframe
        need_ground = (
            self.frame_idx == 0
            or self.tracker.status in ("LOST", "REACQUIRING")
            or (self.frame_idx % self.reground_interval_frames == 0)
        )
        if need_ground:
            self.grounder.request_grounding(frame, description, timestamp_ms)

        # 3. Fast local segmentation & spatial geometry extraction
        mask, metrics = self.tracker.segment_frame(frame, timestamp_ms)

        elapsed_s = max(1e-6, time.perf_counter() - t0)
        fps_instant = round(1.0 / elapsed_s, 2)

        record = {
            "frame_idx": self.frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": metrics["status"],
            "centroid_px": metrics["centroid_px"],
            "centroid_norm": metrics["centroid_norm"],
            "bbox": metrics["bbox"],
            "orientation_deg": metrics["orientation_deg"],
            "area_px": metrics["area_px"],
            "area_pct": metrics["area_pct"],
            "velocity_px_s": metrics["velocity_px_s"],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": self.grounder.sync_age_ms(timestamp_ms),
        }
        self.frame_idx += 1
        return record, mask


def draw_overlay(frame: np.ndarray, mask: np.ndarray, record: Dict[str, Any]) -> np.ndarray:
    vis = frame.copy()
    status = record["status"]
    color = (0, 220, 80) if status == "TRACKING" else ((0, 180, 255) if status == "REACQUIRING" else (0, 0, 230))

    if record["area_px"] > 0:
        # Semi-transparent mask overlay
        tint = np.zeros_like(vis)
        tint[mask > 0] = (0, 255, 100)
        vis = cv2.addWeighted(vis, 1.0, tint, 0.35, 0)

        # Cleaned contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

        # Tight bbox
        if record["bbox"]:
            x, y, bw, bh = record["bbox"]
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 200, 0), 1)

        # Centroid crosshair + principal-axis orientation arrow
        if record["centroid_px"]:
            cx, cy = int(round(record["centroid_px"][0])), int(round(record["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            if record["orientation_deg"] is not None:
                rad = math.radians(record["orientation_deg"])
                ex = int(round(cx + 45 * math.cos(rad)))
                ey = int(round(cy + 45 * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 255, 255), 2, tipLength=0.25)

    # Status badge + live FPS
    cv2.rectangle(vis, (8, 8), (340, 62), (20, 20, 20), -1)
    cv2.putText(vis, f"STATUS: {status} | FPS: {record['fps_instant']:.1f}", (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.putText(vis, f"AREA: {record['area_px']}px ({record['area_pct']}%) | ANG: {record['orientation_deg']}",
                (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    return vis


def iter_frames(video_path: Optional[str], live_source: Optional[str]) -> Iterator[Tuple[np.ndarray, float]]:
    if video_path:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (idx * 1000.0 / fps)
                idx += 1
        finally:
            cap.release()
        return

    if live_source is not None:
        p = Path(live_source)
        if p.is_dir():
            files = sorted(
                f for f in p.iterdir()
                if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
            )
            for idx, f in enumerate(files):
                frame = cv2.imread(str(f))
                if frame is not None:
                    yield frame, idx * 33.33
            return

        src: Any = int(live_source) if live_source.isdigit() else live_source
        cap = cv2.VideoCapture(src)
        t_start = time.perf_counter()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (time.perf_counter() - t_start) * 1000.0
        finally:
            cap.release()


def run_cli(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    out_dir: str = "candidate/vision/out",
    grounder_mode: str = "auto",
    show: bool = False,
) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    video_out_path = out_path / "annotated.mp4"

    pipeline = VisionPipeline(grounder_mode=grounder_mode)
    writer: Optional[cv2.VideoWriter] = None

    with tracks_path.open("w", encoding="utf-8") as f_out:
        for frame, ts_ms in iter_frames(video, live):
            record, mask = pipeline.process_frame(frame, ts_ms, prompt)
            f_out.write(json.dumps(record) + "\n")

            vis = draw_overlay(frame, mask, record)
            if writer is None:
                h, w = vis.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(video_out_path), fourcc, 30.0, (w, h))
            writer.write(vis)

            if show:
                win_name = "PROJECT ATLAS - Level 3 Vision"
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    return tracks_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PROJECT ATLAS Level 3 Vision Pipeline")
    parser.add_argument("--prompt", required=True, help="Plain-English object description")
    parser.add_argument("--video", default=None, help="Path to input video file")
    parser.add_argument("--live", default=None, help="Webcam index, stream URL, or frame directory")
    parser.add_argument("--out-dir", default="candidate/vision/out", help="Output directory")
    parser.add_argument("--mode", default="auto", choices=["auto", "api", "offline"])
    parser.add_argument("--show", action="store_true", help="Display live preview window")
    args = parser.parse_args()

    if not args.video and args.live is None:
        parser.error("Provide either --video <path> or --live <camera|dir|stream>.")
    run_cli(args.prompt, args.video, args.live, args.out_dir, args.mode, args.show)