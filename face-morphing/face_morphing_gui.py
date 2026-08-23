"""Tkinter front-end for the face morphing pipeline.

The heavy work runs in a background thread so the UI stays responsive; results
are pushed back to the Tk event loop with `self.after(0, ...)`.
"""

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from face_morphing import (
    BASE_DIR,
    DEFAULT_INPUT_FOLDER,
    generate_face_average,
    run_pipeline,
)


class FaceMorphingGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Morphing Studio")
        self.geometry("760x430")
        self.resizable(True, True)

        self._build_ui()

    def _build_ui(self):
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.tab_morph = ttk.Frame(notebook)
        self.tab_average = ttk.Frame(notebook)

        notebook.add(self.tab_morph, text="Morphing")
        notebook.add(self.tab_average, text="Face Averager")

        self._build_morph_tab(self.tab_morph)
        self._build_average_tab(self.tab_average)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self, textvariable=self.status_var, anchor="w").pack(fill=tk.X, padx=12, pady=(0, 10))

    def _build_morph_tab(self, parent):
        self.morph_input = tk.StringVar(value=DEFAULT_INPUT_FOLDER)
        self.morph_output = tk.StringVar(value=BASE_DIR)
        self.morph_steps = tk.IntVar(value=50)
        self.morph_blend = tk.StringVar(value="cross_dissolve")
        self.morph_blur = tk.IntVar(value=41)

        self._folder_row(parent, "Input image folder", self.morph_input, 0)
        self._folder_row(parent, "Output folder", self.morph_output, 1)

        ttk.Label(parent, text="Blending method").grid(row=2, column=0, sticky="w", padx=8, pady=8)
        ttk.Combobox(
            parent,
            textvariable=self.morph_blend,
            values=["cross_dissolve", "alpha_feathering", "poisson"],
            state="readonly",
            width=30,
        ).grid(row=2, column=1, sticky="w", padx=8, pady=8)

        ttk.Label(parent, text="Steps per pair").grid(row=3, column=0, sticky="w", padx=8, pady=8)
        ttk.Spinbox(parent, from_=5, to=200, increment=5, textvariable=self.morph_steps, width=10).grid(
            row=3, column=1, sticky="w", padx=8, pady=8
        )

        ttk.Label(parent, text="Alpha feathering blur").grid(row=4, column=0, sticky="w", padx=8, pady=8)
        ttk.Spinbox(parent, from_=1, to=151, increment=2, textvariable=self.morph_blur, width=10).grid(
            row=4, column=1, sticky="w", padx=8, pady=8
        )

        ttk.Button(parent, text="Run morphing", command=self.run_morphing).grid(
            row=5, column=0, columnspan=2, sticky="we", padx=8, pady=14
        )

        parent.columnconfigure(1, weight=1)

    def _build_average_tab(self, parent):
        self.avg_input = tk.StringVar(value=DEFAULT_INPUT_FOLDER)
        self.avg_output = tk.StringVar(value=os.path.join(BASE_DIR, "average_face.png"))

        self._folder_row(parent, "Image folder to average", self.avg_input, 0)

        ttk.Label(parent, text="Output image").grid(row=1, column=0, sticky="w", padx=8, pady=8)
        ttk.Entry(parent, textvariable=self.avg_output).grid(row=1, column=1, sticky="we", padx=8, pady=8)
        ttk.Button(parent, text="Browse", command=self._browse_output_file).grid(row=1, column=2, padx=8, pady=8)

        info = (
            "Computes the average face over N images: every face is warped onto a common "
            "landmark shape and the pixels are averaged into a synthetic representative face."
        )
        ttk.Label(parent, text=info, wraplength=690, justify="left").grid(
            row=2, column=0, columnspan=3, sticky="w", padx=8, pady=(8, 14)
        )

        ttk.Button(parent, text="Generate average face", command=self.run_averager).grid(
            row=3, column=0, columnspan=3, sticky="we", padx=8, pady=8
        )

        parent.columnconfigure(1, weight=1)

    def _folder_row(self, parent, label, var, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=8)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="we", padx=8, pady=8)
        ttk.Button(parent, text="Browse", command=lambda: self._browse_folder(var)).grid(
            row=row, column=2, padx=8, pady=8
        )

    def _browse_folder(self, target_var):
        path = filedialog.askdirectory(initialdir=target_var.get() or BASE_DIR)
        if path:
            target_var.set(path)

    def _browse_output_file(self):
        path = filedialog.asksaveasfilename(
            title="Save average face",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPG", "*.jpg"), ("JPEG", "*.jpeg")],
            initialdir=os.path.dirname(self.avg_output.get()) or BASE_DIR,
        )
        if path:
            self.avg_output.set(path)

    def run_morphing(self):
        self.status_var.set("Morphing in progress...")

        def _task():
            try:
                outputs = run_pipeline(
                    input_folder=self.morph_input.get(),
                    output_folder=self.morph_output.get(),
                    num_steps=int(self.morph_steps.get()),
                    blend_method=self.morph_blend.get(),
                    feather_blur=int(self.morph_blur.get()),
                )
                self.after(0, lambda: self._on_morph_success(outputs))
            except Exception as exc:
                self.after(0, lambda: self._on_error(exc))

        threading.Thread(target=_task, daemon=True).start()

    def run_averager(self):
        self.status_var.set("Computing average face...")

        def _task():
            try:
                output = generate_face_average(
                    input_folder=self.avg_input.get(),
                    output_path=self.avg_output.get(),
                )
                self.after(0, lambda: self._on_averager_success(output))
            except Exception as exc:
                self.after(0, lambda: self._on_error(exc))

        threading.Thread(target=_task, daemon=True).start()

    def _on_morph_success(self, outputs):
        self.status_var.set("Morphing completed")
        messagebox.showinfo(
            "Done",
            "Outputs generated successfully:\n"
            f"Video: {outputs['video']}\n"
            f"GIF: {outputs['gif']}\n"
            f"Average face: {outputs['average']}",
        )

    def _on_averager_success(self, output):
        self.status_var.set("Average face completed")
        messagebox.showinfo("Done", f"Average face saved to:\n{output}")

    def _on_error(self, exc):
        self.status_var.set("Error")
        messagebox.showerror("Error", str(exc))


if __name__ == "__main__":
    app = FaceMorphingGUI()
    app.mainloop()
