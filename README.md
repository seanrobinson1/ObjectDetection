# YOLO Webcam Detection

Run a pretrained YOLO object detector on a Mac webcam. Detected
objects are shown with bounding boxes in a live window. The first run downloads
the `yolo11n.pt` model weights.

## Requirements

- macOS
- Python 3.9 or newer
- A webcam, with camera access allowed for your terminal or Python app

## Install

From this project directory, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and its dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Alternatively, install dependencies from `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Run

With the virtual environment activated:

```bash
webcam-yolo
```

If macOS selects an iPhone via Continuity Camera instead of the built-in
camera, choose the built-in camera in the webcam picker. To bypass the picker
and specify an AVFoundation camera index directly:

```bash
webcam-yolo --camera-index 1
```

The app waits briefly for the selected camera to start and reports an error if
it does not provide a frame.

The live window has a model dropdown beside the video. Select **YOLO11n** or
**YOLOv8n** to switch between those pretrained model versions. The selected
weights are downloaded on first use. Video detection and model loading run in
the background so the window remains responsive while switching models. The
left panel also shows the latest inference latency and a rolling 30-frame
average.

You can also run the package as a Python module:

```bash
python -m webcam_yolo
```

The module accepts the same option, for example
`python -m webcam_yolo --camera-index 1`.

Close the live window to stop detection. If the camera cannot be opened, allow
camera access in **System Settings → Privacy & Security → Camera** for the app
running Python, then try again.

## Notes

- The app starts with the lightweight pretrained `yolo11n.pt` model.
- The window displays the detector's default confidence threshold of 0.25.
- The `.venv/` directory and downloaded model weights should not be committed.
