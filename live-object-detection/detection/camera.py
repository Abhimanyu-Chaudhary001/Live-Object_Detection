"""Webcam access as a context manager, so the device is always released."""

import cv2
import numpy as np

from .config import DEFAULT_CAMERA_INDEX


class Camera:
    def __init__(self, index: int = DEFAULT_CAMERA_INDEX):
        self.index = index
        self._cap = None

    def __enter__(self) -> "Camera":
        self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"Could not open camera {self.index}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or None if the camera stopped delivering."""
        ok, frame = self._cap.read()
        return frame if ok else None
