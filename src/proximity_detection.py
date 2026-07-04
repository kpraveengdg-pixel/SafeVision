"""
proximity_detection.py
------------------------
Unsafe human-machine proximity detection using virtual safety zones.

A "zone" is a polygon drawn in pixel coordinates over the camera frame,
representing e.g. the danger radius around an active excavator, crane
swing area, or conveyor. Any detected person whose bounding-box centroid
falls inside a restricted zone triggers an immediate alert.

Usage:
    from proximity_detection import ZoneMonitor
    monitor = ZoneMonitor()
    monitor.add_zone("crane_1", [(100, 100), (400, 100), (400, 400), (100, 400)])
    breaches = monitor.check(person_boxes)   # list of Detection.box tuples
"""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Zone:
    name: str
    polygon: np.ndarray  # Nx2 array of (x, y) points


@dataclass
class Breach:
    zone_name: str
    person_box: Tuple[int, int, int, int]


class ZoneMonitor:
    def __init__(self):
        self.zones: List[Zone] = []

    def add_zone(self, name: str, points: List[Tuple[int, int]]):
        polygon = np.array(points, dtype=np.int32)
        self.zones.append(Zone(name=name, polygon=polygon))

    def check(self, person_boxes: List[Tuple[int, int, int, int]]) -> List[Breach]:
        """
        Args:
            person_boxes: list of (x1, y1, x2, y2) bounding boxes, typically
                the `.box` field from PPEDetector's person Detections.
        Returns:
            list of Breach objects for every person currently inside any zone.
        """
        breaches = []
        for box in person_boxes:
            x1, y1, x2, y2 = box
            cx, cy = int((x1 + x2) / 2), int(y2)  # use bottom-center ("feet")
            for zone in self.zones:
                inside = cv2.pointPolygonTest(zone.polygon, (cx, cy), False) >= 0
                if inside:
                    breaches.append(Breach(zone_name=zone.name, person_box=box))
        return breaches

    def draw_debug(self, frame_bgr, breaches: List[Breach] = None):
        breaches = breaches or []
        breached_zone_names = {b.zone_name for b in breaches}

        for zone in self.zones:
            color = (0, 0, 255) if zone.name in breached_zone_names else (0, 255, 255)
            overlay = frame_bgr.copy()
            cv2.fillPoly(overlay, [zone.polygon], color)
            cv2.addWeighted(overlay, 0.25, frame_bgr, 0.75, 0, frame_bgr)
            cv2.polylines(frame_bgr, [zone.polygon], True, color, 2)
            x, y = zone.polygon[0]
            cv2.putText(
                frame_bgr,
                zone.name,
                (int(x), int(y) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        if breaches:
            cv2.putText(
                frame_bgr,
                f"PROXIMITY ALERT: {len(breaches)} breach(es)",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        return frame_bgr


if __name__ == "__main__":
    # Standalone demo with a synthetic person box moving across the frame.
    monitor = ZoneMonitor()
    monitor.add_zone("excavator_swing_radius", [(200, 150), (500, 150), (500, 450), (200, 450)])

    frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    test_box = (300, 300, 360, 420)  # inside the zone
    breaches = monitor.check([test_box])
    frame = monitor.draw_debug(frame, breaches)
    cv2.rectangle(frame, test_box[:2], test_box[2:], (255, 255, 255), 2)
    cv2.imwrite("proximity_demo_output.png", frame)
    print(f"Breaches detected: {len(breaches)} -> saved proximity_demo_output.png")
