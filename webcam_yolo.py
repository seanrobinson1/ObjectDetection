#!/usr/bin/env python3
"""Run a pretrained YOLO detector on the macOS webcam."""

import argparse
import sys
import time
import tkinter as tk
from tkinter import messagebox
from typing import Optional

import cv2
from AVFoundation import AVMediaTypeVideo, AVCaptureDevice
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera-index",
        type=int,
        help="Use this AVFoundation camera index without showing the picker",
    )
    return parser.parse_args()


def choose_camera(devices: list) -> Optional[int]:
    root = tk.Tk()
    root.title("Choose a webcam")
    root.resizable(False, False)

    selected_index: Optional[int] = None
    cameras = tk.Listbox(root, width=48, height=min(len(devices), 8))
    for index, device in enumerate(devices):
        cameras.insert(tk.END, f"{index}: {device.localizedName()}")
    cameras.selection_set(0)
    cameras.activate(0)
    cameras.pack(padx=16, pady=(16, 8), fill=tk.BOTH, expand=True)

    def use_selected_camera() -> None:
        nonlocal selected_index
        selection = cameras.curselection()
        if selection:
            selected_index = selection[0]
            root.destroy()
        else:
            messagebox.showwarning(
                "Choose a webcam", "Select a webcam from the list.", parent=root
            )

    buttons = tk.Frame(root)
    buttons.pack(padx=16, pady=(0, 16), fill=tk.X)
    tk.Button(buttons, text="Cancel", command=root.destroy).pack(side=tk.RIGHT)
    tk.Button(
        buttons, text="Use selected webcam", command=use_selected_camera
    ).pack(side=tk.RIGHT, padx=(0, 8))
    cameras.bind("<Double-Button-1>", lambda _event: use_selected_camera())

    root.mainloop()
    return selected_index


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
        frame = None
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


if __name__ == "__main__":
    raise SystemExit(main())
