# SafeVision
### Edge AI-Powered Real-Time Operator Safety Monitoring for Industrial Heavy Machinery

SafeVision is a computer-vision-based safety monitoring system that runs entirely on edge hardware (a laptop webcam, an industrial IP camera, or an NVIDIA Jetson) to protect operators and workers around heavy machinery. It unifies three safety checks in one lightweight pipeline:

1. **Operator fatigue / drowsiness detection** — Eye Aspect Ratio (EAR) and head-nod tracking via MediaPipe Face Mesh.
2. **PPE compliance monitoring** — hard hat / vest / goggles detection via a YOLOv8 object detector.
3. **Unsafe proximity detection** — virtual restricted-zone alerts when a worker enters a machine's danger radius.

All processing happens locally — no cloud connectivity required — so it works on remote sites with no internet access and responds in real time (sub-200ms per frame on GPU-accelerated edge hardware).

---

## Project structure

```
SafeVision/
├── README.md
├── requirements.txt
├── .gitignore
├── models/                     # place fine-tuned weights here (git-ignored)
└── src/
    ├── fatigue_detection.py    # MediaPipe-based drowsiness detection
    ├── ppe_detection.py        # YOLOv8-based PPE / person detection
    ├── proximity_detection.py  # restricted-zone breach detection
    └── dashboard.py            # Streamlit live monitoring dashboard
```

## How it works

| Module | Technique | Output |
|---|---|---|
| `fatigue_detection.py` | MediaPipe Face Mesh → Eye Aspect Ratio + head-nod heuristic | `drowsy: bool`, `ear: float` |
| `ppe_detection.py` | YOLOv8 object detection | bounding boxes + violation flags |
| `proximity_detection.py` | Point-in-polygon test on person centroid vs. defined zones | `Breach` events per zone |
| `dashboard.py` | Streamlit | combines all three into one live video dashboard with alert log + compliance metrics |

## Quickstart

```bash
git clone <your-repo-url>
cd SafeVision
pip install -r requirements.txt

# Run individual modules standalone (needs a webcam):
python src/fatigue_detection.py
python src/ppe_detection.py
python src/proximity_detection.py   # runs a synthetic test, no webcam needed

# Run the full dashboard:
streamlit run src/dashboard.py
```

## Important note on PPE detection accuracy

Out of the box, `ppe_detection.py` defaults to the stock `yolov8n.pt` weights, which are trained on COCO and can only detect a generic **"person"** class — they do **not** know what a hard hat or safety vest looks like. This is fine for demoing the proximity/person-tracking pieces, but for **real PPE compliance detection** you need to fine-tune YOLOv8 on a PPE-labeled dataset:

1. Get a labeled dataset — e.g. search "PPE detection" or "Construction Site Safety" on [Roboflow Universe](https://universe.roboflow.com). These export ready-to-train YOLOv8 datasets.
2. Fine-tune:
   ```bash
   yolo detect train data=ppe_dataset.yaml model=yolov8n.pt epochs=50 imgsz=640
   ```
3. Point the dashboard/module at your new weights:
   ```python
   PPEDetector(model_path="models/ppe_yolov8.pt")
   ```
4. Update `DEFAULT_VIOLATION_CLASSES` in `ppe_detection.py` to match your trained class names (e.g. `no_helmet`, `no_vest`).

## Tech stack

- **YOLOv8 (Ultralytics)** — real-time object detection for PPE / person detection
- **MediaPipe Face Mesh** — facial landmark detection for fatigue monitoring
- **OpenCV** — video capture, frame processing, visualization
- **Streamlit** — live monitoring dashboard
- **Python 3.10+**

## Roadmap

- [ ] Fine-tune YOLOv8 on a PPE-labeled dataset for real helmet/vest detection
- [ ] Deploy on NVIDIA Jetson Nano/Xavier with TensorRT optimization
- [ ] Add audio alerting (e.g. via `pygame` or OS audio API)
- [ ] Multi-camera support in the dashboard
- [ ] Export incident logs to CSV/PDF for OSHA / ISO 45001 audit trails

## License

MIT — see `LICENSE` (or add one before making the repo public).
