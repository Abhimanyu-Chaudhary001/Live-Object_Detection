"""Desktop (OpenCV window) version of the live object detector."""

import argparse

import cv2

from detection import Camera, ObjectDetector, draw_detections
from detection.config import DEFAULT_CAMERA_INDEX, DEFAULT_MIN_SCORE, MODEL_NAME


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live object detection from a webcam.")
    p.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX,
                   help="camera index (default: %(default)s)")
    p.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE,
                   help="minimum confidence 0-1 (default: %(default)s)")
    p.add_argument("--model", default=MODEL_NAME,
                   help="Hugging Face object-detection model (default: %(default)s)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    detector = ObjectDetector(args.model)

    try:
        with Camera(args.camera) as cam:
            while True:
                frame = cam.read()
                if frame is None:
                    break

                detections = detector.detect(frame, args.min_score)
                for d in detections:
                    print(f"{d.label:<15} {d.score:.2f}  "
                          f"({d.xmin}, {d.ymin}) -> ({d.xmax}, {d.ymax})")

                cv2.imshow("Object Detection (press q to quit)",
                           draw_detections(frame, detections))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # helps the window close properly on macOS


if __name__ == "__main__":
    main()
