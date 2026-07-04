"""
fatigue_detection.py
---------------------
Real-time operator fatigue / drowsiness detection using MediaPipe Face Mesh.

Method:
    - Detect facial landmarks with MediaPipe Face Mesh.
    - Compute Eye Aspect Ratio (EAR) for both eyes.
    - If EAR stays below a threshold for N consecutive frames -> "drowsy" alert.
    - Also estimates a simple head-nod signal from vertical nose movement.

Usage:
    from fatigue_detection import FatigueDetector
    detector = FatigueDetector()
    result = detector.process(frame)   # frame: BGR numpy array from OpenCV
    # result = {"ear": float, "drowsy": bool, "head_nod": bool, "landmarks": ...}
"""

import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

# Landmark indices for the eyes (MediaPipe Face Mesh, 468-point model)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
NOSE_TIP = 1


def _euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    """Compute EAR for one eye given 6 landmark indices."""
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    p1, p2, p3, p4, p5, p6 = pts
    vertical_1 = _euclidean(p2, p6)
    vertical_2 = _euclidean(p3, p5)
    horizontal = _euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


class FatigueDetector:
    def __init__(
        self,
        ear_threshold: float = 0.21,
        consecutive_frames: int = 15,
        nod_history_len: int = 20,
        nod_threshold_px: float = 18.0,
    ):
        """
        Args:
            ear_threshold: EAR below this value counts as "eyes closing".
            consecutive_frames: number of consecutive low-EAR frames before
                raising a drowsiness alert (acts as a debounce / avoids
                false positives from a single blink).
            nod_history_len: how many frames of nose-y position to keep
                for head-nod detection.
            nod_threshold_px: vertical pixel movement of the nose tip that
                counts as a "nod" (head dropping forward/down).
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        self._low_ear_counter = 0
        self._nose_y_history = deque(maxlen=nod_history_len)
        self.nod_threshold_px = nod_threshold_px
        self.last_alert_time = 0.0

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        output = {
            "face_found": False,
            "ear": None,
            "drowsy": False,
            "head_nod": False,
            "landmarks": None,
        }

        if not results.multi_face_landmarks:
            self._low_ear_counter = 0
            return output

        landmarks = results.multi_face_landmarks[0].landmark
        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0

        # Drowsiness debounce logic
        if ear < self.ear_threshold:
            self._low_ear_counter += 1
        else:
            self._low_ear_counter = 0

        drowsy = self._low_ear_counter >= self.consecutive_frames

        # Simple head-nod heuristic
        nose_y = landmarks[NOSE_TIP].y * h
        self._nose_y_history.append(nose_y)
        head_nod = False
        if len(self._nose_y_history) == self._nose_y_history.maxlen:
            drop = self._nose_y_history[-1] - min(self._nose_y_history)
            head_nod = drop > self.nod_threshold_px

        output.update(
            {
                "face_found": True,
                "ear": round(ear, 3),
                "drowsy": drowsy,
                "head_nod": head_nod,
                "landmarks": landmarks,
            }
        )

        if drowsy or head_nod:
            self.last_alert_time = time.time()

        return output

    def draw_debug(self, frame_bgr, result):
        """Draw EAR value and alert banner on the frame for demo purposes."""
        h, w = frame_bgr.shape[:2]
        if result["face_found"]:
            cv2.putText(
                frame_bgr,
                f"EAR: {result['ear']:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
        if result["drowsy"]:
            cv2.rectangle(frame_bgr, (0, 0), (w, h), (0, 0, 255), 8)
            cv2.putText(
                frame_bgr,
                "DROWSINESS ALERT",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
            )
        elif result["head_nod"]:
            cv2.putText(
                frame_bgr,
                "Head nod detected",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2,
            )
        return frame_bgr

    def close(self):
        self.face_mesh.close()


if __name__ == "__main__":
    # Quick local webcam demo: `python fatigue_detection.py`
    cap = cv2.VideoCapture(0)
    detector = FatigueDetector()
    print("Press 'q' to quit.")
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        result = detector.process(frame)
        frame = detector.draw_debug(frame, result)
        cv2.imshow("SafeVision - Fatigue Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
