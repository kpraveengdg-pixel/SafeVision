"""
ppe_detection.py
------------------
PPE (Personal Protective Equipment) and person detection using YOLOv8
(Ultralytics), run fully on-device ("edge") for real-time compliance checks.

IMPORTANT - honest note for your demo/report:
    Out of the box, the stock YOLOv8 model (trained on COCO) only knows how
    to detect a generic "person" class -- it does NOT know what a hard hat
    or safety vest is. To get real PPE classes (hardhat / vest / goggles /
    no-hardhat / no-vest) you need to fine-tune YOLOv8 on a PPE dataset.

    Two practical options:
      1. Fine-tune yourself on a public dataset such as the "Construction
         Site Safety" or "PPE Detection" datasets on Roboflow Universe.
         Roboflow lets you export a ready-to-train YOLOv8 dataset in a few
         clicks: https://universe.roboflow.com  (search "PPE detection")
      2. For a fast demo without training, download an already-fine-tuned
         community PPE checkpoint and point `model_path` at it.

    This module works with EITHER:
      - the stock 'yolov8n.pt' (person detection only, for the proximity
        and person-tracking demo), or
      - a custom-trained PPE weights file (e.g. 'ppe_yolov8.pt') with
        classes like ['helmet', 'no_helmet', 'vest', 'no_vest', ...]

    Swap the `model_path` and `ppe_classes` args once you have your
    fine-tuned weights -- the rest of the pipeline (drawing, alerting,
    dashboard) does not need to change.
"""

from dataclasses import dataclass, field
from typing import List

import cv2
from ultralytics import YOLO


# Classes that count as a "violation" once you're using a PPE-fine-tuned
# model. Edit this list to match your trained model's class names.
DEFAULT_VIOLATION_CLASSES = {"no_helmet", "no_hardhat", "no_vest", "no_goggles"}
DEFAULT_COMPLIANT_CLASSES = {"helmet", "hardhat", "vest", "goggles"}
PERSON_CLASS_NAME = "person"


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2)
    is_violation: bool = False


@dataclass
class PPEResult:
    detections: List[Detection] = field(default_factory=list)
    persons: List[Detection] = field(default_factory=list)
    violation_count: int = 0


class PPEDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.45,
        violation_classes=None,
    ):
        """
        Args:
            model_path: path or name of YOLOv8 weights. Defaults to the
                stock pretrained 'yolov8n.pt' (auto-downloaded by
                ultralytics on first run) which only detects 'person'.
                Point this at your fine-tuned PPE weights for real
                helmet/vest detection.
            confidence: minimum detection confidence to keep a box.
            violation_classes: set of class-name strings that should be
                treated as a compliance violation (e.g. {"no_helmet"}).
        """
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.violation_classes = violation_classes or DEFAULT_VIOLATION_CLASSES

    def process(self, frame_bgr) -> PPEResult:
        results = self.model.predict(frame_bgr, conf=self.confidence, verbose=False)
        result = PPEResult()

        if not results:
            return result

        r = results[0]
        names = r.names  # class id -> name mapping

        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]

            is_violation = label in self.violation_classes
            det = Detection(
                label=label,
                confidence=conf,
                box=(x1, y1, x2, y2),
                is_violation=is_violation,
            )

            if label == PERSON_CLASS_NAME:
                result.persons.append(det)
            else:
                result.detections.append(det)

            if is_violation:
                result.violation_count += 1

        return result

    def draw_debug(self, frame_bgr, result: PPEResult):
        for det in result.persons:
            x1, y1, x2, y2 = det.box
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(
                frame_bgr,
                f"person {det.confidence:.2f}",
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                1,
            )

        for det in result.detections:
            x1, y1, x2, y2 = det.box
            color = (0, 0, 255) if det.is_violation else (0, 200, 0)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame_bgr,
                f"{det.label} {det.confidence:.2f}",
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

        if result.violation_count > 0:
            cv2.putText(
                frame_bgr,
                f"PPE VIOLATIONS: {result.violation_count}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        return frame_bgr


if __name__ == "__main__":
    # Quick local webcam demo: `python ppe_detection.py`
    cap = cv2.VideoCapture(0)
    detector = PPEDetector(model_path="yolov8n.pt")  # swap for PPE weights
    print("Press 'q' to quit.")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        result = detector.process(frame)
        frame = detector.draw_debug(frame, result)
        cv2.imshow("SafeVision - PPE / Person Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
