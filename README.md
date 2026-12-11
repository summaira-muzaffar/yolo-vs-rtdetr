<div align="center">

<h1>YOLO vs RT-DETR</h1>

**Same videos, same frames, both models. The fast one wins on speed, the heavy one sees more.**

![Licence MIT](https://img.shields.io/badge/Licence-MIT-green) ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![YOLO11n](https://img.shields.io/badge/YOLO11n-dc2626) ![RT-DETR-L](https://img.shields.io/badge/RT--DETR--L-2563eb)

[Why I tested this](#why-i-tested-this) · [What it does](#what-it-does) · [How it works](#how-it-works) · [Results](#results) · [How to run it](#how-to-run-it)

</div>

Same videos, same frames, both models. No training, both models are
pretrained on COCO.

## Why I tested this

I kept hearing that RT-DETR is the newer, smarter detector, and YOLO
is the fast one everyone actually uses. I wanted to see the difference
myself, on real video, not on a benchmark table.

So I ran both on the same three videos, frame by frame, and watched
what each one actually sees. YOLO is fast and clean. RT-DETR sees
more, even small things like traffic lights and handbags, but it is
slower and noisier, with duplicate boxes and wrong labels at low
confidence.

The point is simple. Speed and accuracy are a tradeoff, and the right
model depends on what you need. If you need real time, YOLO. If you
need to catch small objects and can afford the wait, RT-DETR is worth
a look.

## What it does

- Runs YOLO11n and RT-DETR-L on the same frames of three sample videos.
- Measures speed in FPS and counts detections per frame.
- Writes a side-by-side video for each clip, YOLO on the left,
  RT-DETR on the right.
- `compare_full.py` runs both models on every frame of one video and
  draws a live FPS counter on each half, so the speed difference is
  visible while watching.

## How it works

![Architecture](architecture.svg)

- It takes the same frames from three sample videos in videos/.
- compare.py runs YOLO11n and RT-DETR-L on those frames.
- FPS means frames per second, so a higher FPS means a faster model.
- It counts how many objects each model finds in each frame.
- It writes a side by side video for each clip, with YOLO on the left and RT-DETR on the right.
- compare_full.py runs every frame of one video and shows a live FPS counter on each half.

## Videos

Free stock videos from Mixkit, free licence.

| Video | What it shows | Length |
|---|---|---|
| traffic_street.mp4 | Cars on a street | 17 s |
| people_crossing.mp4 | Crowds crossing a junction | 20 s |
| traffic_light.mp4 | Intersection with cars and people | 27 s |

## How to run it

```bash
pip install -r requirements.txt
python compare.py
```

That compares all three videos, 60 sampled frames each, and writes the
results to `results/`.

```bash
python compare.py --videos traffic_light --frames 30 --conf 0.5
python compare_full.py videos/traffic_light.mp4
```

The model weights (`yolo11n.pt`, `rtdetr-l.pt`) download themselves on
the first run.

## Results

Measured on CPU, 60 sampled frames per video, confidence 0.25.

| Video | Model | FPS | Avg detections / frame |
|---|---|---|---|
| traffic_street | YOLO11n | 4.59 | 3.62 |
| traffic_street | RT-DETR-L | 0.40 | 11.95 |
| people_crossing | YOLO11n | 6.46 | 11.87 |
| people_crossing | RT-DETR-L | 0.42 | 63.32 |
| traffic_light | YOLO11n | 6.31 | 17.68 |
| traffic_light | RT-DETR-L | 0.39 | 44.55 |

## What the numbers mean

- YOLO is 7 to 14 times faster on CPU here. RT-DETR-L is a much
  heavier model, about 1.4 seconds per frame on this CPU.
- RT-DETR finds more per frame, including small things YOLO misses,
  like traffic lights and handbags.
- But at confidence 0.25 it is also noisier: overlapping duplicate
  boxes on the same person, and some wrong labels. More detections
  does not mean more correct detections.
- YOLO is cleaner and faster. RT-DETR sees more small objects but
  needs a higher confidence or filtering to clean up the extras.

## GPU results

Same videos, every frame, run on a Colab T4 GPU.

| Video | Model | FPS | Avg detections / frame |
|---|---|---|---|
| traffic_light | YOLO11n | 79.7 | 17.8 |
| traffic_light | RT-DETR-L | 25.9 | 44.7 |
| traffic_street | YOLO11n | 63.6 | 3.7 |
| traffic_street | RT-DETR-L | 24.0 | 12.1 |
| people_crossing | YOLO11n | 79.3 | 11.8 |
| people_crossing | RT-DETR-L | 23.2 | 62.4 |

On GPU the gap shrinks to about 3 times, but YOLO still wins on
speed, and RT-DETR still finds far more per frame.

## Files

| File | What it is |
|---|---|
| compare.py | Sampled-frame comparison for all videos |
| compare_full.py | Full-video comparison with live FPS counters |
| requirements.txt | Python packages |
| videos/ | The three sample videos |
| results/ | Results table, full numbers, side-by-side videos |

## License

MIT. See LICENSE.
