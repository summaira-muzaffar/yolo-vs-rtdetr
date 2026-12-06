# YOLO11n vs RT-DETR-L on sample videos

Frames sampled per video: 60 (same frames for both models), confidence 0.25.
FPS is inference-only, measured on the machine that ran the test.

| Video | Model | FPS | Avg detections / frame | Total detections |
|---|---|---|---|---|
| traffic_street | YOLO11n | 4.59 | 3.62 | 217 |
| traffic_street | RT-DETR-L | 0.4 | 11.95 | 717 |
| people_crossing | YOLO11n | 6.46 | 11.87 | 712 |
| people_crossing | RT-DETR-L | 0.42 | 63.32 | 3799 |
| traffic_light | YOLO11n | 6.31 | 17.68 | 1061 |
| traffic_light | RT-DETR-L | 0.39 | 44.55 | 2673 |
