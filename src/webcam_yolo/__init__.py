"""Run a pretrained YOLO detector on the macOS webcam."""

import argparse
import sys
import time

import cv2
from AVFoundation import AVMediaTypeVideo, AVCaptureDevice
from ultralytics import YOLO

from .utils import choose_camera


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera-index",
        type=int,
        help="Use this AVFoundation camera index without showing the picker",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    devices = AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo)
    if not devices:
        print("No webcams were found by macOS.", file=sys.stderr)
        return 1

    camera_index = args.camera_index
    if camera_index is None:
        camera_index = choose_camera(devices)
        if camera_index is None:
            return 0
    elif camera_index < 0 or camera_index >= len(devices):
        print(
            f"Camera index must be between 0 and {len(devices) - 1}.",
            file=sys.stderr,
        )
        return 2

    camera = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

    if not camera.isOpened():
        print(
            f"Could not open camera index {camera_index}. Check macOS camera "
            "permissions in System Settings → Privacy & Security → Camera.",
            file=sys.stderr,
        )
        return 1

    try:
        for _ in range(20):
            success, frame = camera.read()
            if success:
                break
            time.sleep(0.1)
        else:
            print(
                f"Camera '{devices[camera_index].localizedName()}' opened "
                "but did not provide a frame. Try choosing another webcam.",
                file=sys.stderr,
            )
            return 1

        model = YOLO("yolo11n.pt")
        while True:
            success, frame = camera.read()
            if not success:
                print(
                    f"Lost the camera feed from "
                    f"'{devices[camera_index].localizedName()}'.",
                    file=sys.stderr,
                )
                return 1

            results = model.predict(frame, conf=0.25, verbose=False)
            display_frame = results[0].plot()
            cv2.imshow("YOLO Webcam Detection - press q to quit", display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


__all__ = ["main"]
