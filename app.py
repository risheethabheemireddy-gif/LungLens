"""LungLens desktop research demonstration. Run with: python app.py"""
from __future__ import annotations

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

ROOT = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent)
RESULTS = ROOT / "results"
GATE_PATH = RESULTS / "chest_gate.keras"
GATE_CONFIG = RESULTS / "chest_gate.json"
MODELS = (
    ("MobileNetV2 · pooled patient split", "mobilenetv2_pooled.keras",
     "mobilenetv2_pooled_metrics.json", "threshold_selected_on_validation"),
    ("MobileNetV2 · original Kaggle split", "mobilenetv2_improved.keras",
     "mobilenetv2_improved_test_metrics.json", "threshold_selected_on_training_validation"),
)
FONT = "Segoe UI"
BG, WHITE, INK, MUTED, LINE = "#f4f7fb", "#ffffff", "#162237", "#62738a", "#dce5f0"
BLUE, BLUE_DARK, VIEW = "#2159c9", "#1747ad", "#101a2b"
PALE_BLUE, GREEN, RED, AMBER = "#e9f1ff", "#138263", "#c44243", "#a46a12"
PALE_GREEN, PALE_RED, PALE_AMBER = "#e5f6ef", "#feeeee", "#fff4dc"
KINDS = {
    "NORMAL": ("NEGATIVE SCREEN", "No pneumonia indicators", GREEN, PALE_GREEN),
    "PNEUMONIA": ("POSITIVE SCREEN", "Possible pneumonia", RED, PALE_RED),
    "REJECTED": ("IMAGE REJECTED", "Chest X-ray check failed", AMBER, PALE_AMBER),
}


@dataclass(frozen=True)
class Analysis:
    kind: str
    probability: float | None
    chest_score: float
    elapsed: float


class Engine:
    def __init__(self):
        self.ready = threading.Event()
        self.error = None
        self.gate = self.model = None
        self.threshold = self.gate_threshold = 0.5
        self.channels = 3
        self.info = {}
        self.confusion_matrix = None

    @staticmethod
    def valid_score(value, name):
        value = float(np.asarray(value).reshape(-1)[0])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {name}: {value}")
        return value

    @staticmethod
    def rgb(image):
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        return np.asarray(image.convert("RGB"), dtype=np.float32)[None, ...]

    def classifier_input(self, image):
        if self.channels == 3:
            return self.rgb(image)
        if self.channels != 1:
            raise ValueError(f"Unsupported model channel count: {self.channels}")
        import cv2
        gray = cv2.resize(np.asarray(image.convert("L")), (224, 224),
                          interpolation=cv2.INTER_AREA)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return gray.astype(np.float32)[None, ..., None]

    def load(self):
        try:
            if not GATE_PATH.is_file() or not GATE_CONFIG.is_file():
                raise FileNotFoundError("Chest X-ray check files are missing in results/. Run train_chest_gate.py first.")
            choice = next(((title, RESULTS / model, RESULTS / metrics, key)
                           for title, model, metrics, key in MODELS
                           if (RESULTS / model).is_file() and (RESULTS / metrics).is_file()), None)
            if choice is None:
                raise FileNotFoundError("No matching classifier and metrics found in results/.")
            title, model_path, metrics_path, key = choice
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            gate_config = json.loads(GATE_CONFIG.read_text(encoding="utf-8"))
            self.threshold = self.valid_score(metrics[key], "decision threshold")
            self.gate_threshold = self.valid_score(gate_config["threshold"], "chest check threshold")
            import tensorflow as tf
            self.gate = tf.keras.models.load_model(GATE_PATH, compile=False)
            self.model = tf.keras.models.load_model(model_path, compile=False)
            self.channels = int(self.model.input_shape[-1])
            accuracy, auc = metrics.get("test_accuracy"), metrics.get("test_roc_auc")
            matrix = metrics.get("test_confusion_matrix")
            if (isinstance(matrix, list) and len(matrix) == 2
                    and all(isinstance(row, list) and len(row) == 2 for row in matrix)):
                self.confusion_matrix = [[int(value) for value in row] for row in matrix]
            pooled = model_path.name == "mobilenetv2_pooled.keras"
            self.info = {
                "Model": title,
                "Evaluation": "Pooled patient split" if pooled else "Original Kaggle test split",
                "Test accuracy": f"{float(accuracy):.2%}" if accuracy is not None else "Unavailable",
                "ROC AUC": f"{float(auc):.3f}" if auc is not None else "Unavailable",
                "Decision threshold": f"{self.threshold:.1%}",
                "Metrics file": metrics_path.name,
            }
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.ready.set()

    def analyze(self, image):
        started = time.perf_counter()
        chest = self.valid_score(self.gate.predict(self.rgb(image), verbose=0), "chest check")
        if chest < self.gate_threshold:
            return Analysis("REJECTED", None, chest, time.perf_counter() - started)
        score = self.valid_score(self.model.predict(self.classifier_input(image), verbose=0),
                                 "pneumonia probability")
        kind = "PNEUMONIA" if score >= self.threshold else "NORMAL"
        return Analysis(kind, score, chest, time.perf_counter() - started)


class App:
    def __init__(self, root):
        self.root, self.engine = root, Engine()
        self.image = self.path = self.photo = self.analysis = None
        self.busy = False
        root.title("LungLens | Chest X-ray screening")
        root.geometry("1180x680")
        root.minsize(920, 630)
        root.configure(bg=BG)
        self.style()
        self.build()
        root.bind("<Control-o>", lambda _: self.open_image())
        threading.Thread(target=self.engine.load, daemon=True).start()
        self.poll()

    def style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("History.Treeview", rowheight=30, font=(FONT, 9), background=WHITE,
                        fieldbackground=WHITE, foreground=INK, borderwidth=0)
        style.configure("History.Treeview.Heading", font=(FONT, 9, "bold"), background=BG,
                        foreground=MUTED, relief="flat")
        style.map("History.Treeview", background=[("selected", PALE_BLUE)],
                  foreground=[("selected", INK)])
        style.configure("Busy.Horizontal.TProgressbar", troughcolor=BG,
                        background=BLUE, thickness=5)

    def label(self, parent, text, size=10, color=INK, bold=False, bg=WHITE, **kwargs):
        return tk.Label(parent, text=text, fg=color, bg=bg,
                        font=(FONT, size, "bold" if bold else "normal"), **kwargs)

    def card(self, parent, heading):
        frame = tk.Frame(parent, bg=WHITE, highlightbackground=LINE, highlightthickness=1)
        self.label(frame, heading.upper(), 9, MUTED, True).pack(anchor="w", padx=20, pady=(10, 6))
        return frame

    def button(self, parent, text, command, primary=False):
        bg, fg = (BLUE, WHITE) if primary else (WHITE, INK)
        button = tk.Button(parent, text=text, command=command, font=(FONT, 10, "bold"),
                           bg=bg, fg=fg, activebackground=BLUE_DARK if primary else PALE_BLUE,
                           activeforeground=WHITE if primary else INK, bd=0, relief="flat",
                           padx=15, pady=10, cursor="hand2")
        return button

    def build(self):
        head = tk.Frame(self.root, bg=WHITE, padx=25, pady=10)
        head.pack(fill="x")
        brand = tk.Frame(head, bg=WHITE)
        brand.pack(side="left")
        self.label(brand, "LungLens", 22, BLUE, True).pack(anchor="w")
        self.label(brand, "CHEST X-RAY SCREENING  /  RESEARCH DEMONSTRATION", 9, MUTED).pack(anchor="w")
        self.state_label = self.label(head, "  Loading models…  ", 10, AMBER, True,
                                      bg=PALE_AMBER)
        self.state_label.pack(side="right")

        footer = tk.Frame(self.root, bg=BG, padx=25, pady=4)
        footer.pack(side="bottom", fill="x")
        self.status = self.label(footer, "Loading models…", 9, MUTED, bg=BG)
        self.status.pack(side="left")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=110,
                                        style="Busy.Horizontal.TProgressbar")
        self.label(self.root, "Educational research only · Not a medical device or diagnosis",
                   9, MUTED, bg=BG).pack(side="bottom", pady=(0, 2))

        body = tk.Frame(self.root, bg=BG, padx=25, pady=12)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=6)
        body.grid_columnconfigure(1, weight=4)
        body.grid_rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        image_card = self.card(left, "Image preview")
        image_card.pack(fill="both", expand=True)
        self.viewer = tk.Frame(image_card, bg=VIEW)
        self.viewer.pack(fill="both", expand=True, padx=20)
        self.preview = self.label(self.viewer, "Open a chest X-ray to preview it", 12,
                                  "#b7c6da", bg=VIEW)
        self.preview.pack(fill="both", expand=True)
        self.viewer.bind("<Configure>", lambda _: self.render())
        self.filename = self.label(image_card, "No file selected", 9, MUTED, anchor="w")
        self.filename.pack(fill="x", padx=20, pady=(9, 6))
        actions = tk.Frame(image_card, bg=WHITE)
        actions.pack(fill="x", padx=20, pady=(0, 16))
        self.open_button = self.button(actions, "Open X-ray   Ctrl+O", self.open_image, True)
        self.open_button.pack(side="left")
        self.export_button = self.button(actions, "Export report", self.export)
        self.export_button.pack(side="left", padx=8)
        self.export_button.configure(state="disabled")
        self.preview_button = self.button(actions, "Preview", self.preview_report)
        self.preview_button.pack(side="left")
        self.preview_button.configure(state="disabled")
        self.button(actions, "Clear", self.clear).pack(side="left")

        history_card = self.card(left, "Session history")
        history_card.pack(fill="x", pady=(8, 0))
        self.history = ttk.Treeview(history_card, columns=("time", "file", "result", "score"),
                                    show="headings", height=2, style="History.Treeview")
        for key, title, width in (("time", "Time", 72), ("file", "Image", 255),
                                   ("result", "Result", 125), ("score", "Probability", 95)):
            self.history.heading(key, text=title, anchor="w")
            self.history.column(key, width=width, minwidth=50, stretch=key == "file", anchor="w")
        self.history.pack(fill="x", padx=20, pady=(0, 14))

        results_card = self.card(right, "Screening result")
        results_card.pack(fill="x")
        self.badge = self.label(results_card, "  AWAITING IMAGE  ", 9, MUTED, True, bg=BG)
        self.badge.pack(anchor="w", padx=20)
        self.headline = self.label(results_card, "Ready to analyze", 21, INK, True,
                                   anchor="w", justify="left")
        self.headline.pack(fill="x", padx=20, pady=(11, 4))
        self.detail = self.label(results_card, "Choose a chest X-ray to start.", 10, MUTED,
                                 anchor="w", justify="left")
        self.detail.pack(fill="x", padx=20)
        results_card.bind("<Configure>", lambda e: (
            self.headline.configure(wraplength=max(130, e.width - 42)),
            self.detail.configure(wraplength=max(130, e.width - 42))))
        self.label(results_card, "PNEUMONIA PROBABILITY", 9, MUTED, True).pack(
            anchor="w", padx=20, pady=(13, 0))
        self.score = self.label(results_card, "—", 31, INK, True)
        self.score.pack(anchor="w", padx=20)
        self.bar = tk.Canvas(results_card, height=43, bg=WHITE, highlightthickness=0)
        self.bar.pack(fill="x", padx=20)
        self.bar.bind("<Configure>", lambda _: self.draw_bar())
        self.gate_label = self.label(results_card, "Chest X-ray check pending", 9, MUTED,
                                     anchor="w")
        self.gate_label.pack(fill="x", padx=20, pady=(1, 10))

        model_card = self.card(right, "Model and evaluation")
        model_card.pack(fill="x", pady=(8, 0))
        grid = tk.Frame(model_card, bg=WHITE)
        grid.pack(fill="x", padx=20, pady=(0, 10))
        grid.grid_columnconfigure(1, weight=1)
        self.fields = {}
        for row, name in enumerate(("Model", "Evaluation", "Test accuracy", "ROC AUC",
                                    "Decision threshold")):
            self.label(grid, name, 9, MUTED).grid(row=row, column=0, sticky="w", pady=2)
            value = self.label(grid, "—", 9, INK, True, anchor="e", justify="right")
            value.grid(row=row, column=1, sticky="e", padx=(10, 0), pady=2)
            self.fields[name] = value
        self.evaluation_button = self.button(model_card, "View confusion matrix", self.evaluation_details)
        self.evaluation_button.pack(anchor="w", padx=16, pady=(0, 5))
        self.evaluation_button.configure(state="disabled")

    def poll(self):
        if not self.engine.ready.is_set():
            self.root.after(200, self.poll)
        elif self.engine.error:
            self.state_label.configure(text="  Setup needed  ", bg=PALE_RED, fg=RED)
            self.headline.configure(text="Model unavailable")
            self.detail.configure(text=self.engine.error)
            self.status.configure(text="Check results/ and restart the app.")
            self.open_button.configure(state="disabled")
        else:
            self.state_label.configure(text="  Ready  ", bg=PALE_GREEN, fg=GREEN)
            self.status.configure(text="Open a chest X-ray to begin.")
            for key, widget in self.fields.items():
                widget.configure(text=self.engine.info.get(key, "—"))
            if self.engine.confusion_matrix is not None:
                self.evaluation_button.configure(state="normal")
            self.draw_bar()

    def set_busy(self, busy):
        self.busy = busy
        self.open_button.configure(state="disabled" if busy else "normal")
        if busy:
            self.export_button.configure(state="disabled")
            self.preview_button.configure(state="disabled")
            self.progress.pack(side="right")
            self.progress.start(12)
            self.status.configure(text="Analyzing image…")
        else:
            self.progress.stop()
            self.progress.pack_forget()

    def open_image(self):
        if self.busy or not self.engine.ready.is_set() or self.engine.error:
            return
        directory = next((folder for folder in (
            ROOT / "dataset/chest_xray/test", ROOT / "dataset/chest_xray/chest_xray/test", ROOT)
            if folder.is_dir()), ROOT)
        filename = filedialog.askopenfilename(initialdir=str(directory),
                      filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if not filename:
            return
        try:
            with Image.open(filename) as source:
                image = source.convert("RGB")
        except Exception as exc:
            messagebox.showerror("Cannot open image", str(exc))
            return
        self.image, self.path, self.analysis = image, Path(filename), None
        self.filename.configure(text=f"{self.path.name}   ·   {image.width} × {image.height} px")
        self.render()
        self.set_busy(True)
        self.badge.configure(text="  ANALYZING  ", fg=BLUE, bg=PALE_BLUE)
        self.headline.configure(text="Analyzing image…")
        self.detail.configure(text="Checking the image, then estimating pneumonia probability.")
        self.score.configure(text="—")
        self.gate_label.configure(text="Chest X-ray check in progress")
        self.draw_bar()
        threading.Thread(target=self.work, args=(image, self.path), daemon=True).start()

    def work(self, image, path):
        try:
            analysis = self.engine.analyze(image)
            self.root.after(0, self.show, analysis, path)
        except Exception as exc:
            self.root.after(0, self.fail, str(exc))

    def show(self, analysis, path):
        self.analysis = analysis
        badge, heading, color, pale = KINDS[analysis.kind]
        self.badge.configure(text=f"  {badge}  ", fg=color, bg=pale)
        self.headline.configure(text=heading)
        detail = {"NORMAL": "The model did not flag this image. A negative screen is not a clinical all-clear.",
                  "PNEUMONIA": "The model flagged this image. A qualified clinician should interpret the X-ray.",
                  "REJECTED": "The image did not pass the chest X-ray check. No pneumonia score was produced."}
        self.detail.configure(text=detail[analysis.kind])
        self.score.configure(text="—" if analysis.probability is None else f"{analysis.probability:.1%}")
        self.gate_label.configure(text=f"Chest X-ray check {'passed' if analysis.kind != 'REJECTED' else 'failed'}"
                                   f"  ·  score {analysis.chest_score:.0%}  ·  {analysis.elapsed:.1f}s")
        self.draw_bar()
        self.history.insert("", 0, values=(datetime.now().strftime("%H:%M:%S"), path.name,
                             badge.title(), "—" if analysis.probability is None
                             else f"{analysis.probability:.1%}"))
        self.set_busy(False)
        self.export_button.configure(state="normal")
        self.preview_button.configure(state="normal")
        self.status.configure(text=f"Finished: {path.name}")

    def fail(self, error):
        self.analysis = None
        self.badge.configure(text="  ERROR  ", fg=RED, bg=PALE_RED)
        self.headline.configure(text="Analysis failed")
        self.detail.configure(text="See the error message for details.")
        self.set_busy(False)
        messagebox.showerror("Analysis error", error)

    def clear(self):
        if self.busy:
            return
        self.image = self.path = self.analysis = self.photo = None
        self.preview.configure(image="", text="Open a chest X-ray to preview it")
        self.filename.configure(text="No file selected")
        self.badge.configure(text="  AWAITING IMAGE  ", fg=MUTED, bg=BG)
        self.headline.configure(text="Ready to analyze")
        self.detail.configure(text="Choose a chest X-ray to start.")
        self.score.configure(text="—")
        self.gate_label.configure(text="Chest X-ray check pending")
        self.export_button.configure(state="disabled")
        self.preview_button.configure(state="disabled")
        self.draw_bar()

    def report_text(self):
        if self.analysis is None or self.path is None:
            return ""
        info, a = self.engine.info, self.analysis
        report = ["LungLens | Research screening report", "=" * 42,
                  f"Created: {datetime.now():%Y-%m-%d %H:%M:%S}",
                  f"Image: {self.path.name}", f"Screen: {a.kind}",
                  f"Pneumonia probability: {'Unavailable (rejected image)' if a.probability is None else f'{a.probability:.1%}'}",
                  f"Chest check score: {a.chest_score:.1%}",
                  f"Model: {info['Model']}", f"Decision threshold: {info['Decision threshold']}",
                  f"Test accuracy: {info['Test accuracy']}", f"Evaluation: {info['Evaluation']}",
                  f"Metrics file: {info['Metrics file']}", "",
                  "Educational research only. Not a medical device or diagnosis."]
        return "\n".join(report) + "\n"

    def preview_report(self):
        report = self.report_text()
        if not report:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("LungLens | Report preview")
        dialog.geometry("600x480")
        dialog.transient(self.root)
        dialog.configure(bg=WHITE)
        self.label(dialog, "Report preview", 17, INK, True).pack(anchor="w", padx=20, pady=(18, 8))
        text = tk.Text(dialog, wrap="word", font=("Consolas", 10), bg=BG, fg=INK,
                       relief="flat", padx=14, pady=14)
        text.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        text.insert("1.0", report)
        text.configure(state="disabled")
        self.button(dialog, "Save report…", self.export, True).pack(anchor="e", padx=20, pady=(0, 15))

    def evaluation_details(self):
        matrix = self.engine.confusion_matrix
        if matrix is None:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("LungLens | Evaluation details")
        dialog.geometry("510x375")
        dialog.transient(self.root)
        dialog.configure(bg=WHITE)
        self.label(dialog, "Confusion matrix", 18, INK, True).pack(anchor="w", padx=24, pady=(20, 5))
        self.label(dialog, self.engine.info["Evaluation"], 10, MUTED).pack(anchor="w", padx=24)
        grid = tk.Frame(dialog, bg=WHITE)
        grid.pack(padx=24, pady=20)
        headers = (("", "Predicted NORMAL", "Predicted PNEUMONIA"),
                   ("Actual NORMAL", str(matrix[0][0]), str(matrix[0][1])),
                   ("Actual PNEUMONIA", str(matrix[1][0]), str(matrix[1][1])))
        for row, items in enumerate(headers):
            for column, item in enumerate(items):
                background = PALE_BLUE if row > 0 and row == column else BG
                self.label(grid, item, 9, INK if row else MUTED, row == 0 or column == 0,
                           bg=background, padx=10, pady=9).grid(row=row, column=column,
                                                                   sticky="nsew", padx=2, pady=2)
        self.label(dialog, "Rows are actual labels; columns are model predictions.", 10,
                   MUTED).pack(anchor="w", padx=24)
        self.label(dialog, "Test accuracy: " + self.engine.info["Test accuracy"] +
                   "   ·   ROC AUC: " + self.engine.info["ROC AUC"], 10, INK,
                   True).pack(anchor="w", padx=24, pady=(12, 0))

    def export(self):
        report = self.report_text()
        if not report:
            return
        destination = filedialog.asksaveasfilename(defaultextension=".txt",
            initialfile=f"lunglens_report_{datetime.now():%Y%m%d_%H%M%S}.txt",
            filetypes=[("Text report", "*.txt")])
        if not destination:
            return
        try:
            Path(destination).write_text(report, encoding="utf-8")
            self.status.configure(text=f"Report saved: {destination}")
        except OSError as exc:
            messagebox.showerror("Could not save report", str(exc))

    def render(self):
        if self.image is None:
            return
        preview = self.image.copy()
        preview.thumbnail((max(80, self.viewer.winfo_width() - 18),
                           max(80, self.viewer.winfo_height() - 18)), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(preview)
        self.preview.configure(image=self.photo, text="")

    def draw_bar(self):
        canvas = self.bar
        canvas.delete("all")
        width = max(1, canvas.winfo_width())
        canvas.create_rectangle(0, 7, width, 20, fill=LINE, outline="")
        if self.analysis is not None and self.analysis.probability is not None:
            score = self.analysis.probability
            color = RED if self.analysis.kind == "PNEUMONIA" else GREEN
            canvas.create_rectangle(0, 7, width * score, 20, fill=color, outline="")
        if self.engine.ready.is_set() and not self.engine.error:
            x = width * self.engine.threshold
            canvas.create_line(x, 2, x, 26, fill=INK, width=2)
            canvas.create_text(min(max(x, 60), max(60, width - 60)), 36,
                               text=f"Threshold {self.engine.threshold:.0%}",
                               fill=MUTED, font=(FONT, 8))


def main():
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except (ImportError, AttributeError, OSError):
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
