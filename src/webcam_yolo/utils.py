"""User-interface helpers for selecting a webcam."""

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO


MODEL_OPTIONS = {
    "YOLO11n": "yolo11n.pt",
    "YOLOv8n": "yolov8n.pt",
}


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


def show_live_detection(camera, model: YOLO, camera_name: str) -> int:
    root = tk.Tk()
    root.title(f"YOLO Webcam Detection - {camera_name}")

    controls = tk.Frame(root, padx=12, pady=12)
    controls.pack(side=tk.LEFT, fill=tk.Y)
    tk.Label(controls, text="Detection model", font=("", 13, "bold")).pack(
        anchor=tk.W, pady=(0, 8)
    )
    tk.Label(controls, text="YOLO version").pack(anchor=tk.W)

    model_name = tk.StringVar(value="YOLO11n")
    model_picker = ttk.Combobox(
        controls,
        textvariable=model_name,
        values=list(MODEL_OPTIONS),
        state="readonly",
    )
    model_picker.pack(pady=(4, 12))

    model_status = tk.StringVar(value="Active: YOLO11n")
    tk.Label(controls, textvariable=model_status, wraplength=180).pack(anchor=tk.W)

    video = tk.Label(root, anchor=tk.CENTER)
    video.pack(side=tk.RIGHT, padx=8, pady=8)

    active_model = model
    active_model_name = "YOLO11n"
    stop_event = threading.Event()
    model_updates = queue.Queue()
    model_load_results = queue.Queue()
    frames = queue.Queue(maxsize=1)
    worker_errors = queue.Queue()

    def put_latest_frame(image: Image.Image) -> None:
        if frames.full():
            try:
                frames.get_nowait()
            except queue.Empty:
                pass
        try:
            frames.put_nowait(image)
        except queue.Full:
            pass

    def detection_worker() -> None:
        current_model = model
        try:
            while not stop_event.is_set():
                try:
                    current_model = model_updates.get_nowait()
                except queue.Empty:
                    pass

                success, frame = camera.read()
                if not success:
                    worker_errors.put(
                        f"Lost the camera feed from '{camera_name}'."
                    )
                    stop_event.set()
                    break

                result = current_model.predict(frame, conf=0.25, verbose=False)[0]
                rendered = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
                put_latest_frame(Image.fromarray(rendered))
        except Exception as error:
            worker_errors.put(f"Detection failed: {error}")
            stop_event.set()

    worker = threading.Thread(target=detection_worker, daemon=True)

    def select_model(_event=None) -> None:
        selected_name = model_name.get()
        model_picker.configure(state=tk.DISABLED)
        model_status.set(f"Loading {selected_name}...")

        def load_model() -> None:
            try:
                replacement_model = YOLO(MODEL_OPTIONS[selected_name])
            except Exception as error:
                model_load_results.put((selected_name, None, error))
            else:
                model_load_results.put((selected_name, replacement_model, None))

        threading.Thread(target=load_model, daemon=True).start()

    model_picker.bind("<<ComboboxSelected>>", select_model)

    def poll_workers() -> None:
        nonlocal active_model, active_model_name
        try:
            while True:
                selected_name, replacement_model, error = (
                    model_load_results.get_nowait()
                )
                model_picker.configure(state="readonly")
                if error is not None:
                    model_name.set(active_model_name)
                    model_status.set(f"Active: {active_model_name}")
                    messagebox.showerror(
                        "Could not load model",
                        f"Failed to load {selected_name}: {error}",
                        parent=root,
                    )
                else:
                    active_model = replacement_model
                    active_model_name = selected_name
                    model_name.set(selected_name)
                    model_updates.put(active_model)
                    model_status.set(f"Active: {active_model_name}")
        except queue.Empty:
            pass

        try:
            while True:
                preview = frames.get_nowait()
                preview.thumbnail((960, 640), Image.Resampling.LANCZOS)
                image = ImageTk.PhotoImage(preview)
                video.configure(image=image)
                video.image = image
        except queue.Empty:
            pass

        try:
            error = worker_errors.get_nowait()
        except queue.Empty:
            error = None
        if error is not None:
            messagebox.showerror("Webcam detection error", error, parent=root)
            root.destroy()
            return
        if not worker.is_alive():
            root.destroy()
            return
        root.after(20, poll_workers)

    def close_window() -> None:
        stop_event.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)
    worker.start()
    root.after(20, poll_workers)
    try:
        root.mainloop()
    finally:
        stop_event.set()
        worker.join(timeout=1)
    return 0
