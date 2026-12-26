"""User-interface helpers for selecting a webcam."""

import tkinter as tk
from tkinter import messagebox
from typing import Optional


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
