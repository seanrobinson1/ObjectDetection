"""User-interface helpers for selecting a webcam."""

from collections import deque
import queue
import threading
import time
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

    latency_status = tk.StringVar(value="Waiting for first inference...")
    latency_section = tk.Frame(controls)
    latency_section.pack(anchor=tk.W, fill=tk.X, pady=(16, 0))
    tk.Label(
        latency_section, text="Inference latency", font=("", 11, "bold")
    ).pack(anchor=tk.W)
    tk.Label(
        latency_section, textvariable=latency_status, justify=tk.LEFT, padx=12
    ).pack(anchor=tk.W)

    webcam_fps = tk.StringVar(value="Waiting for camera frames...")
    fps_section = tk.Frame(controls)
    fps_section.pack(anchor=tk.W, fill=tk.X, pady=(16, 0))
    tk.Label(fps_section, text="Webcam FPS", font=("", 11, "bold")).pack(
        anchor=tk.W
    )
    tk.Label(fps_section, textvariable=webcam_fps, justify=tk.LEFT, padx=12).pack(
        anchor=tk.W
    )

    video = tk.Label(root, anchor=tk.CENTER)
    video.pack(side=tk.RIGHT, padx=8, pady=8)

    active_model = model
    active_model_name = "YOLO11n"
    stop_event = threading.Event()
    model_updates = queue.Queue()
    model_load_results = queue.Queue()
    camera_frames = queue.Queue(maxsize=1)
    preview_frames = queue.Queue(maxsize=1)
    worker_errors = queue.Queue()
    latency_samples = deque(maxlen=30)
    capture_times = deque(maxlen=30)
    latency_lock = threading.Lock()

    def replace_latest(target_queue, item) -> None:
        if target_queue.full():
            try:
                target_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            target_queue.put_nowait(item)
        except queue.Full:
            pass

    def capture_worker() -> None:
        try:
            while not stop_event.is_set():
                success, frame = camera.read()
                if not success:
                    worker_errors.put(
                        f"Lost the camera feed from '{camera_name}'."
                    )
                    stop_event.set()
                    break

                with latency_lock:
                    capture_times.append(time.perf_counter())
                replace_latest(camera_frames, frame)
        except Exception as error:
            worker_errors.put(f"Webcam capture failed: {error}")
            stop_event.set()

    def detection_worker() -> None:
        current_model = model
        try:
            while not stop_event.is_set():
                try:
                    current_model = model_updates.get_nowait()
                except queue.Empty:
                    pass
                else:
                    with latency_lock:
                        latency_samples.clear()

                try:
                    frame = camera_frames.get(timeout=0.1)
                except queue.Empty:
                    continue

                inference_start = time.perf_counter()
                result = current_model.predict(frame, conf=0.25, verbose=False)[0]
                inference_ms = (time.perf_counter() - inference_start) * 1000
                with latency_lock:
                    latency_samples.append(inference_ms)
                rendered = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)
                replace_latest(preview_frames, Image.fromarray(rendered))
        except Exception as error:
            worker_errors.put(f"Detection failed: {error}")
            stop_event.set()

    capture_thread = threading.Thread(target=capture_worker, daemon=True)
    detection_thread = threading.Thread(target=detection_worker, daemon=True)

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
                preview = preview_frames.get_nowait()
                preview.thumbnail((960, 640), Image.Resampling.LANCZOS)
                image = ImageTk.PhotoImage(preview)
                video.configure(image=image)
                video.image = image
        except queue.Empty:
            pass

        with latency_lock:
            if latency_samples:
                latest_latency = latency_samples[-1]
                average_latency = sum(latency_samples) / len(latency_samples)
            else:
                latest_latency = average_latency = None
            current_fps = (
                (len(capture_times) - 1) / (capture_times[-1] - capture_times[0])
                if len(capture_times) > 1
                else None
            )
        if latest_latency is not None and average_latency is not None:
            latency_status.set(
                f"Latest: {latest_latency:.1f} ms\n"
                f"30-frame avg: {average_latency:.1f} ms"
            )
        if current_fps is not None:
            webcam_fps.set(f"{current_fps:.1f} frames/sec")

        try:
            error = worker_errors.get_nowait()
        except queue.Empty:
            error = None
        if error is not None:
            messagebox.showerror("Webcam detection error", error, parent=root)
            root.destroy()
            return
        if not capture_thread.is_alive() or not detection_thread.is_alive():
            root.destroy()
            return
        root.after(20, poll_workers)

    def close_window() -> None:
        stop_event.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)
    capture_thread.start()
    detection_thread.start()
    root.after(20, poll_workers)
    try:
        root.mainloop()
    finally:
        stop_event.set()
        capture_thread.join(timeout=1)
        detection_thread.join(timeout=1)
    return 0
