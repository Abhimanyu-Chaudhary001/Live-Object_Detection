"""Helpers for drawing detections onto frames."""

from collections.abc import Iterable

import cv2
import numpy as np

from .config import BOX_COLOR, BOX_THICKNESS, FONT_SCALE
from .detector import Detection


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    """Draw boxes and labels in place and return the frame."""
    for d in detections:
        cv2.rectangle(frame, (d.xmin, d.ymin), (d.xmax, d.ymax),
                      BOX_COLOR, BOX_THICKNESS)
        cv2.putText(frame, f"{d.label} {d.score:.2f}",
                    (d.xmin, max(d.ymin - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE,
                    BOX_COLOR, BOX_THICKNESS, cv2.LINE_AA)
    return frame
