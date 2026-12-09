"""Streamlit version of the live object detector."""

import cv2
import streamlit as st

from detection import Camera, ObjectDetector, draw_detections
from detection.config import DEFAULT_MIN_SCORE, MODEL_NAME

st.set_page_config(page_title="Object Detection", layout="wide")
st.title("Live Object Detection (DETR)")


@st.cache_resource(show_spinner="Loading model...")
def load_detector() -> ObjectDetector:
    return ObjectDetector(MODEL_NAME)


# ---- Sidebar controls ----
st.sidebar.header("Settings")
camera_index = st.sidebar.number_input("Camera index", min_value=0, value=0, step=1)
min_score = st.sidebar.slider("Minimum confidence", 0.1, 1.0, DEFAULT_MIN_SCORE, 0.05)
run = st.sidebar.checkbox("Start camera", value=False)

detector = load_detector()
frame_slot = st.empty()
info_slot = st.empty()

if not run:
    st.info("Tick **Start camera** in the sidebar to begin.")
else:
    try:
        with Camera(int(camera_index)) as cam:
            while True:
                frame = cam.read()
                if frame is None:
                    st.warning("Camera stopped returning frames.")
                    break

                detections = detector.detect(frame, min_score)
                draw_detections(frame, detections)

                frame_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                 channels="RGB", use_container_width=True)

                rows = [
                    {
                        "Object": d.label,
                        "Confidence": f"{d.score:.1%}",
                        "x min": d.xmin,
                        "y min": d.ymin,
                        "x max": d.xmax,
                        "y max": d.ymax,
                    }
                    for d in detections
                ]
                with info_slot.container():
                    st.subheader(f"Detected objects ({len(rows)})")
                    if rows:
                        st.dataframe(rows, use_container_width=True, hide_index=True)
                    else:
                        st.write("Nothing detected above the confidence threshold.")
    except RuntimeError as err:
        st.error(str(err))
