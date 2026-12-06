"""Compare YOLO and RT-DETR on every frame of one video.

Runs both models on each frame, draws each model's boxes plus a live FPS
counter on its own half, and writes a full-length side-by-side video at
the source frame rate, so the speed difference is visible while watching.

Both models are pretrained on COCO. No training is done here.

Usage:
    pip install -r requirements.txt
    python compare_full.py videos/traffic_light.mp4
    python compare_full.py videos/traffic_street.mp4 results/traffic_street_full.mp4
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent
CONF = 0.25
FPS_WINDOW = 30  # frames used for the rolling FPS shown on screen


def rolling_fps(times: deque[float]) -> float:
    """Frames per second from the recent inference times."""
    if not times:
        return 0.0
    return 1.0 / (sum(times) / len(times))


def label(frame, text: str, color: tuple[int, int, int]) -> None:
    cv2.putText(frame, text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path,
                        default=ROOT / "videos" / "traffic_light.mp4", nargs="?",
                        help="video to compare (default: videos/traffic_light.mp4)")
    parser.add_argument("output", type=Path, nargs="?",
                        help="output video path (default: results/<name>_full.mp4)")
    args = parser.parse_args()

    video_path = args.video
    out_path = args.output or ROOT / "results" / f"{video_path.stem}_full.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    yolo = YOLO("yolo11n.pt")
    rtdetr = RTDETR("rtdetr-l.pt")

    cap = cv2.VideoCapture(str(video_path))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{video_path}: {n_frames} frames at {fps_src} fps, {width}x{height}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps_src, (width * 2, height))

    yolo_times: deque[float] = deque(maxlen=FPS_WINDOW)
    rtdetr_times: deque[float] = deque(maxlen=FPS_WINDOW)
    yolo_counts, rtdetr_counts = [], []
    done = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        start = time.perf_counter()
        result_yolo = yolo(frame, conf=CONF, verbose=False)
        yolo_times.append(time.perf_counter() - start)

        start = time.perf_counter()
        result_rtdetr = rtdetr(frame, conf=CONF, verbose=False)
        rtdetr_times.append(time.perf_counter() - start)

        frame_yolo = result_yolo[0].plot()
        frame_rtdetr = result_rtdetr[0].plot()
        yolo_counts.append(len(result_yolo[0].boxes))
        rtdetr_counts.append(len(result_rtdetr[0].boxes))

        label(frame_yolo,
              f"YOLO11n  {rolling_fps(yolo_times):.1f} FPS  "
              f"{len(result_yolo[0].boxes)} objects", (0, 255, 0))
        label(frame_rtdetr,
              f"RT-DETR-L  {rolling_fps(rtdetr_times):.1f} FPS  "
              f"{len(result_rtdetr[0].boxes)} objects", (0, 200, 255))
        writer.write(cv2.hconcat([frame_yolo, frame_rtdetr]))

        done += 1
        if done % 100 == 0:
            print(f"frame {done}/{n_frames}: YOLO {rolling_fps(yolo_times):.1f} FPS, "
                  f"RT-DETR {rolling_fps(rtdetr_times):.1f} FPS")

    cap.release()
    writer.release()

    print(f"Done: {done} frames from {video_path.name}")
    print(f"YOLO11n: {rolling_fps(yolo_times):.1f} FPS, "
          f"avg {sum(yolo_counts) / len(yolo_counts):.1f} objects/frame")
    print(f"RT-DETR-L: {rolling_fps(rtdetr_times):.1f} FPS, "
          f"avg {sum(rtdetr_counts) / len(rtdetr_counts):.1f} objects/frame")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
