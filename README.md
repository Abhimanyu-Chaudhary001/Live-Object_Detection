# Live Object Detection

Real-time object detection from your webcam using the
[DETR ResNet-50](https://huggingface.co/facebook/detr-resnet-50) model from Hugging Face.
It comes with two interfaces that share the same code:

- **Streamlit web app** (`app.py`): video feed plus a live table of detected objects, their confidence, and bounding-box coordinates.
- **Desktop script** (`run_cli.py`): an OpenCV window with boxes and labels; detections are also printed to the terminal.

## Project structure

```
.
├── app.py              # Streamlit interface
├── run_cli.py          # OpenCV desktop interface
├── detection/          # Reusable package
│   ├── __init__.py
│   ├── config.py       # Default settings (model, threshold, colors)
│   ├── camera.py       # Webcam context manager
│   ├── detector.py     # Model wrapper + Detection dataclass
│   └── drawing.py      # Draw boxes and labels on frames
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The model weights (about 160 MB) are downloaded automatically on first run.

## Usage

### Streamlit app

```bash
streamlit run app.py
```

Open the sidebar, choose the camera index and minimum confidence, then tick **Start camera**.
Below the video, a table lists every detected object with:

| Column | Meaning |
|---|---|
| Object | Detected label |
| Confidence | Model score as a percentage |
| x min, y min | Top-left corner of the box (pixels) |
| x max, y max | Bottom-right corner of the box (pixels) |

### Desktop script

```bash
python run_cli.py
python run_cli.py --camera 1 --min-score 0.8
```

Press **q** in the video window to quit.

| Option | Default | Description |
|---|---|---|
| `--camera` | `0` | Camera index |
| `--min-score` | `0.7` | Minimum confidence (0-1) |
| `--model` | `facebook/detr-resnet-50` | Any Hugging Face object-detection model |

## Using the package in your own code

```python
from detection import Camera, ObjectDetector

detector = ObjectDetector()
with Camera(0) as cam:
    frame = cam.read()
    for d in detector.detect(frame, min_score=0.8):
        print(d.label, d.score, d.xmin, d.ymin, d.xmax, d.ymax)
```

## Notes

- Coordinates are in pixels from the top-left corner of the frame, where `(0, 0)` is the top-left.
- DETR is slow on CPU, so expect a low frame rate unless you have a GPU.
- Both interfaces read the camera with OpenCV, so they only work when the app runs on the same machine as the webcam. For a deployed web app, use `st.camera_input` or `streamlit-webrtc` instead.
- If the camera does not open, try another index (`1`, `2`, ...) and check that no other app is using it. On macOS, allow camera access for your terminal.
