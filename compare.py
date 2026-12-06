"""Compare YOLO and RT-DETR on the same video frames.

Runs YOLO11n and RT-DETR-L on the same evenly spaced frames of each sample
video, measures inference speed (FPS) and detection counts, and writes a
side-by-side annotated video for every clip.

Both models are pretrained on COCO. No training is done here.

Usage:
    pip install -r requirements.txt
    python compare.py
    python compare.py --videos traffic_street people_crossing
    python compare.py --frames 30 --conf 0.5
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
from ultralytics import RTDETR, YOLO

# Paths are relative to this file, so the script works from any folder.
ROOT = Path(__file__).resolve().parent
VIDEOS_DIR = ROOT / "videos"
RESULTS_DIR = ROOT / "results"

# One entry per sample video: name -> file.
VIDEOS = {
    "traffic_street": VIDEOS_DIR / "traffic_street.mp4",
    "people_crossing": VIDEOS_DIR / "people_crossing.mp4",
    "traffic_light": VIDEOS_DIR / "traffic_light.mp4",
}


@dataclass
class ModelResult:
    """Speed and detection counts for one model on one video."""

    model: str
    frames_run: int
    avg_inference_ms: float
    fps: float
    avg_detections_per_frame: float
    total_detections: int
    detections_by_class: dict[str, int]


def sample_indices(n_frames: int, n_samples: int) -> list[int]:
    """Evenly spaced frame indices, the same for both models."""
    if n_frames <= n_samples:
        return list(range(n_frames))
    step = n_frames / n_samples
    return sorted({int(i * step) for i in range(n_samples)})


def run_model(model, name: str, video_path: Path, indices: list[int], conf: float):
    """Run one model on the given frames.

    Returns the measured result and the annotated frames, in order.
    """
    cap = cv2.VideoCapture(str(video_path))
    frames, times, counts = [], [], []
    class_counts: dict[str, int] = {}

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        start = cv2.getTickCount()
        results = model(frame, conf=conf, verbose=False)
        elapsed_ms = (cv2.getTickCount() - start) / cv2.getTickFrequency() * 1000
        times.append(elapsed_ms)

        boxes = results[0].boxes
        counts.append(len(boxes))
        frames.append(results[0].plot())
        for cls in boxes.cls.tolist():
            label = results[0].names[int(cls)]
            class_counts[label] = class_counts.get(label, 0) + 1
    cap.release()

    avg_ms = sum(times) / len(times)
    result = ModelResult(
        model=name,
        frames_run=len(times),
        avg_inference_ms=round(avg_ms, 1),
        fps=round(1000 / avg_ms, 2),
        avg_detections_per_frame=round(sum(counts) / len(counts), 2),
        total_detections=sum(counts),
        detections_by_class=dict(sorted(class_counts.items(), key=lambda x: -x[1])),
    )
    return result, frames


def save_side_by_side(frames_a, frames_b, out_path: Path, fps: float) -> None:
    """Write two frame lists next to each other as one video."""
    height, width = frames_a[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width * 2, height))
    for frame_a, frame_b in zip(frames_a, frames_b):
        cv2.putText(frame_a, "YOLO11n", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame_b, "RT-DETR-L", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2)
        writer.write(cv2.hconcat([frame_a, frame_b]))
    writer.release()


def compare_video(name: str, path: Path, yolo, rtdetr, n_frames: int, conf: float):
    """Compare both models on one video and save its side-by-side clip."""
    cap = cv2.VideoCapture(str(path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    indices = sample_indices(total_frames, n_frames)
    result_yolo, frames_yolo = run_model(yolo, "YOLO11n", path, indices, conf)
    result_rtdetr, frames_rtdetr = run_model(rtdetr, "RT-DETR-L", path, indices, conf)
    save_side_by_side(frames_yolo, frames_rtdetr,
                      RESULTS_DIR / f"{name}_side_by_side.mp4", fps_src)

    print(f"{name}: YOLO {result_yolo.fps} FPS, "
          f"{result_yolo.avg_detections_per_frame} detections/frame | "
          f"RT-DETR {result_rtdetr.fps} FPS, "
          f"{result_rtdetr.avg_detections_per_frame} detections/frame")
    return {"yolo": asdict(result_yolo), "rtdetr": asdict(result_rtdetr)}


def write_results_table(all_results: dict, n_frames: int, conf: float) -> None:
    """Write the results table as Markdown."""
    lines = [
        "# YOLO11n vs RT-DETR-L on sample videos",
        "",
        f"Frames sampled per video: {n_frames} (same frames for both models), "
        f"confidence {conf}.",
        "FPS is inference-only, measured on the machine that ran the test.",
        "",
        "| Video | Model | FPS | Avg detections / frame | Total detections |",
        "|---|---|---|---|---|",
    ]
    for video, models in all_results.items():
        for key in ("yolo", "rtdetr"):
            result = models[key]
            lines.append(
                f"| {video} | {result['model']} | {result['fps']} | "
                f"{result['avg_detections_per_frame']} | {result['total_detections']} |"
            )
    (RESULTS_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs="+", choices=list(VIDEOS),
                        default=list(VIDEOS),
                        help="which sample videos to compare")
    parser.add_argument("--frames", type=int, default=60,
                        help="frames sampled per video (default: 60)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="detection confidence threshold (default: 0.25)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    yolo = YOLO("yolo11n.pt")
    rtdetr = RTDETR("rtdetr-l.pt")

    all_results = {}
    for name in args.videos:
        all_results[name] = compare_video(
            name, VIDEOS[name], yolo, rtdetr, args.frames, args.conf
        )

    (RESULTS_DIR / "results.json").write_text(json.dumps(all_results, indent=2))
    write_results_table(all_results, args.frames, args.conf)
    print("Wrote results/results.json, results/RESULTS.md and side-by-side videos.")


if __name__ == "__main__":
    main()
