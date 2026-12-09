"""Object detection model wrapper."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from transformers import pipeline

from .config import DEFAULT_MIN_SCORE, MODEL_NAME


@dataclass(frozen=True)
class Detection:
    """One detected object. Coordinates are pixels from the top-left corner."""

    label: str
    score: float
    xmin: int
    ymin: int
    xmax: int
    ymax: int


class ObjectDetector:
    """Runs a Hugging Face object-detection pipeline on OpenCV (BGR) frames."""

    def __init__(self, model_name: str = MODEL_NAME):
        self._pipe = pipeline("object-detection", model=model_name)

    def detect(
        self, frame_bgr: np.ndarray, min_score: float = DEFAULT_MIN_SCORE
    ) -> list[Detection]:
        # OpenCV frames are BGR; the model expects RGB.
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        raw = self._pipe(Image.fromarray(rgb))

        detections = [
            Detection(
                label=r["label"],
                score=float(r["score"]),
                xmin=r["box"]["xmin"],
                ymin=r["box"]["ymin"],
                xmax=r["box"]["xmax"],
                ymax=r["box"]["ymax"],
            )
            for r in raw
            if r["score"] >= min_score
        ]
        return sorted(detections, key=lambda d: d.score, reverse=True)
