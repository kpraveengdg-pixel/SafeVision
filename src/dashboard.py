"""
dashboard.py
-------------
SafeVision real-time monitoring dashboard (Streamlit).

Combines:
    - Fatigue / drowsiness detection (fatigue_detection.FatigueDetector)
    - PPE / person detection        (ppe_detection.PPEDetector)
    - Restricted-zone proximity     (proximity_detection.ZoneMonitor)

into a single live camera dashboard with alert history and compliance
stats, matching the "Real-Time Dashboard & Logging" feature described in
the SafeVision project write-up.

Run with:
    streamlit run dashboard.py
"""

import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fatigue_detection import FatigueDetector
from ppe_detection import PPEDetector
from proximity_detection import ZoneMonitor

st.set_page_config(page_title="SafeVision Dashboard", layout="wide")

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "log" not in st.session_state:
    st.session_state.log = deque(maxlen=200)
if "frame_count" not in st.session_state:
    st.session_state.frame_count = 0
if "violation_count" not in st.session_state:
    st.session_state.violation_count = 0
if "drowsy_events" not in st.session_state:
    st.session_state.drowsy_events = 0
if "proximity_events" not in st.session_state:
    st.session_state.proximity_events = 0


@st.cache_resource
def load_models(ppe_weights: str):
    fatigue = FatigueDetector()
    ppe = PPEDetector(model_path=ppe_weights)
    zones = ZoneMonitor()
    # Default demo zone -- adjust to your camera's field of view / machine location
    zones.add_zone("machine_danger_zone", [(50, 250), (300, 250), (300, 480), (50, 480)])
    return fatigue, ppe, zones


def log_event(event_type: str, detail: str):
    st.session_state.log.appendleft(
        {"time": datetime.now().strftime("%H:%M:%S"), "type": event_type, "detail": detail}
    )


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.title("SafeVision Controls")
ppe_weights = st.sidebar.text_input(
    "PPE / YOLO weights path",
    value="yolov8n.pt",
    help="Use your fine-tuned PPE weights here for real helmet/vest detection. "
    "Defaults to stock yolov8n.pt (person detection only).",
)
run = st.sidebar.toggle("Start camera", value=False)
camera_index = st.sidebar.number_input("Camera index", min_value=0, max_value=5, value=0)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Modules active:**\n"
    "- Fatigue / drowsiness detection\n"
    "- Person + PPE detection\n"
    "- Restricted zone proximity alerts"
)

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("SafeVision — Edge AI Operator Safety Monitoring")
st.caption("Real-Time Operator Safety Monitoring for Industrial Heavy Machinery")

col_video, col_stats = st.columns([2, 1])

with col_video:
    frame_placeholder = st.empty()

with col_stats:
    st.subheader("Live Compliance Metrics")
    metric_cols = st.columns(3)
    m_frames = metric_cols[0].empty()
    m_violations = metric_cols[1].empty()
    m_drowsy = metric_cols[2].empty()

    st.subheader("Alert Log")
    log_placeholder = st.empty()

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
if run:
    fatigue_detector, ppe_detector, zone_monitor = load_models(ppe_weights)
    cap = cv2.VideoCapture(int(camera_index))

    if not cap.isOpened():
        st.error(
            "Could not open camera. If running on a server without a webcam, "
            "this dashboard will not receive a video feed -- run locally, or "
            "adapt VideoCapture to read from a video file / RTSP stream instead."
        )
    else:
        while run:
            ok, frame = cap.read()
            if not ok:
                st.warning("Camera frame not received.")
                break

            frame = cv2.flip(frame, 1)
            st.session_state.frame_count += 1

            # --- Fatigue detection ---
            fatigue_result = fatigue_detector.process(frame)
            frame = fatigue_detector.draw_debug(frame, fatigue_result)
            if fatigue_result["drowsy"]:
                st.session_state.drowsy_events += 1
                log_event("Fatigue", "Drowsiness detected (low EAR sustained)")

            # --- PPE / person detection ---
            ppe_result = ppe_detector.process(frame)
            frame = ppe_detector.draw_debug(frame, ppe_result)
            if ppe_result.violation_count > 0:
                st.session_state.violation_count += ppe_result.violation_count
                log_event("PPE", f"{ppe_result.violation_count} violation(s) detected")

            # --- Proximity / zone detection ---
            person_boxes = [d.box for d in ppe_result.persons]
            breaches = zone_monitor.check(person_boxes)
            frame = zone_monitor.draw_debug(frame, breaches)
            if breaches:
                st.session_state.proximity_events += len(breaches)
                for b in breaches:
                    log_event("Proximity", f"Person entered '{b.zone_name}'")

            # --- Render frame ---
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            # --- Metrics ---
            m_frames.metric("Frames processed", st.session_state.frame_count)
            m_violations.metric("PPE violations", st.session_state.violation_count)
            m_drowsy.metric("Fatigue alerts", st.session_state.drowsy_events)

            # --- Log table ---
            if st.session_state.log:
                df = pd.DataFrame(list(st.session_state.log))
                log_placeholder.dataframe(df, use_container_width=True, height=300)

            time.sleep(0.01)

        cap.release()
else:
    st.info("Toggle 'Start camera' in the sidebar to begin live monitoring.")
    frame_placeholder.image(
        np.full((360, 640, 3), 30, dtype=np.uint8), caption="Camera feed will appear here"
    )
