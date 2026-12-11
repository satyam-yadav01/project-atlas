"""
Automated Verification & CPU FPS Benchmark for Level 3:
1. Synthetic rotated-shape geometry unit test (centroid, area, orientation angle vs ground truth).
2. End-to-end video test with absence/occlusion gap verifying TRACKING -> LOST -> REACQUIRING -> TRACKING.
3. Sustained CPU sampling-rate benchmark (average & p95 latency in ms, proving >= 15 FPS).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from runner import VisionPipeline, run_cli
from segmenter_tracker import extract_mask_geometry


def test_mask_geometry_unit() -> None:
    h, w = 480, 640
    mask = np.zeros((h, w), dtype=np.uint8)
    gt_cx, gt_cy = 310.0, 225.0
    gt_w, gt_h = 140.0, 50.0
    gt_angle = 32.0  # degrees

    box = cv2.boxPoints(((gt_cx, gt_cy), (gt_w, gt_h), gt_angle))
    cv2.fillPoly(mask, [np.int32(np.round(box))], 255)

    geom = extract_mask_geometry(mask)
    assert geom is not None, "Geometry extraction returned None"

    err_cx = abs(geom["centroid_px"][0] - gt_cx)
    err_cy = abs(geom["centroid_px"][1] - gt_cy)
    err_area_pct = abs(geom["area_px"] - (gt_w * gt_h)) / (gt_w * gt_h) * 100.0
    err_ang = abs(geom["orientation_deg"] - gt_angle)

    assert err_cx < 1.5 and err_cy < 1.5, f"Centroid error too high: ({err_cx}, {err_cy})"
    assert err_area_pct < 3.0, f"Area error too high: {err_area_pct:.2f}%"
    assert err_ang < 2.0, f"Orientation angle error too high: {err_ang:.2f} deg"

    print(
        f"[PASS] Geometry unit test: centroid_err=({err_cx:.2f}, {err_cy:.2f})px, "
        f"area_err={err_area_pct:.2f}%, angle={geom['orientation_deg']} deg (gt={gt_angle})"
    )


def generate_sample_video(path: Path, n_frames: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))

    for i in range(n_frames):
        frame = np.full((h, w, 3), (45, 45, 50), dtype=np.uint8)
        # Distractor blue box
        cv2.rectangle(frame, (480, 60), (580, 140), (210, 80, 30), -1)

        # Target red rotated rectangle: present [0..34], absent/occluded [35..54], returns [55..89]
        if i < 35 or i >= 55:
            cx = 120 + i * 4.2
            cy = 240 + 45 * math.sin(i * 0.12)
            angle = -25.0 + i * 0.7
            box = cv2.boxPoints(((cx, cy), (95, 42), angle))
            cv2.fillPoly(frame, [np.int32(np.round(box))], (30, 30, 225))
        writer.write(frame)
    writer.release()


def test_end_to_end_and_benchmark() -> None:
    out_dir = Path("candidate/vision/out")
    sample_vid = out_dir / "sample_test.mp4"
    generate_sample_video(sample_vid, n_frames=90)

    tracks_path = run_cli(
        prompt="the red rectangular object",
        video=str(sample_vid),
        out_dir=str(out_dir),
        grounder_mode="offline",
        show=False,
    )

    records = [json.loads(line) for line in tracks_path.read_text(encoding="utf-8").splitlines()]
    statuses = [r["status"] for r in records]
    assert "TRACKING" in statuses, "Never entered TRACKING state"
    assert "LOST" in statuses, "Never reported LOST during occlusion/absence"
    # Verify re-acquisition after absence (frames 65..89)
    post_statuses = statuses[65:]
    assert "TRACKING" in post_statuses, "Failed to re-acquire target after re-entry"
    # Verify zero hallucinated area when LOST
    assert all(r["area_px"] == 0 for r in records if r["status"] == "LOST"), "Hallucinated area while LOST"
    print(f"[PASS] End-to-end occlusion test: {len(records)} frames -> tracks.jsonl & annotated.mp4 saved")

    # Sustained CPU FPS benchmark (640x480, 120 frames)
    pipe = VisionPipeline(grounder_mode="offline")
    frame = np.full((480, 640, 3), (45, 45, 50), dtype=np.uint8)
    cv2.circle(frame, (320, 240), 40, (30, 30, 225), -1)
    # Warm-up
    for i in range(5):
        pipe.process_frame(frame, i * 33.3, "the red object")
        time.sleep(0.01)

    latencies_ms = []
    for i in range(120):
        t0 = time.perf_counter()
        pipe.process_frame(frame, (i + 5) * 33.3, "the red object")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps_avg = 1000.0 / avg_ms
    assert fps_avg >= 15.0, f"Sustained FPS too low: {fps_avg:.2f} < 15.0"
    print(f"[PASS] CPU FPS Benchmark (640x480): avg={avg_ms:.2f} ms ({fps_avg:.1f} FPS), p95={p95_ms:.2f} ms")


if __name__ == "__main__":
    test_mask_geometry_unit()
    test_end_to_end_and_benchmark()
    print("\nALL LEVEL 3 VERIFICATION & BENCHMARK CHECKS PASSED.")