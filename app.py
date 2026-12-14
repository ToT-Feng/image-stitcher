from __future__ import annotations

import json
import math
import os
import sys
import queue
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from stitcher import ImageStitcher, StitchCancelled, StitchError
from stitcher.analysis import ImageAnalysis, open_unchanged, to_gray8
from stitcher.core import StitchResult, save_image
from stitcher.office import OfficeError, insert_stitched_image, insert_stitched_layers
from stitcher.project import ProjectData, load_project, save_project


APP_NAME = "拼图工具 v1.7"
SUPPORTED_IMAGES = [("扫描图片", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("所有文件", "*.*")]
RECOVERY_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "拼图工具"
RECOVERY_FILE = RECOVERY_DIR / "autosave.json"

DEFAULT_SCALE_STYLE = {
    "font": "Arial",
    "font_size": 16.0,
    "color": "#FFFFFF",
    "line_color": "#FFFFFF",
    "line_width": 2.0,
    "right_margin_cm": 0.45,
    "bottom_margin_cm": 0.40,
    "text_gap_cm": 0.05,
    "background_enabled": False,
    "background_color": "#000000",
    "background_transparency": 35.0,
    "bold": True,
    "line_glow": False,
    "line_glow_color": "#000000",
    "line_glow_radius": 4.0,
    "line_glow_transparency": 15.0,
    "line_glow_gradient": True,
    "text_glow": True,
    "text_glow_color": "#000000",
    "text_glow_radius": 4.0,
    "text_glow_transparency": 0.0,
    "text_glow_gradient": True,
}


class ScaleStyleDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, initial: dict) -> None:
        super().__init__(parent)
        self.title("标尺样式")
        self.transient(parent)
        self.grab_set()
        self.resizable(False, False)
        values = {**DEFAULT_SCALE_STYLE, **initial}
        self.result: dict | None = None
        self.vars = {
            "font": tk.StringVar(value=str(values["font"])),
            "font_size": tk.DoubleVar(value=float(values["font_size"])),
            "color": tk.StringVar(value=str(values["color"])),
            "line_color": tk.StringVar(value=str(values["line_color"])),
            "line_width": tk.DoubleVar(value=float(values["line_width"])),
            "right_margin_cm": tk.DoubleVar(value=float(values["right_margin_cm"])),
            "bottom_margin_cm": tk.DoubleVar(value=float(values["bottom_margin_cm"])),
            "text_gap_cm": tk.DoubleVar(value=float(values["text_gap_cm"])),
            "background_enabled": tk.BooleanVar(value=bool(values["background_enabled"])),
            "background_color": tk.StringVar(value=str(values["background_color"])),
            "background_transparency": tk.DoubleVar(value=float(values["background_transparency"])),
            "bold": tk.BooleanVar(value=bool(values["bold"])),
            "line_glow": tk.BooleanVar(value=bool(values["line_glow"])),
            "line_glow_color": tk.StringVar(value=str(values["line_glow_color"])),
            "line_glow_radius": tk.DoubleVar(value=float(values["line_glow_radius"])),
            "line_glow_transparency": tk.DoubleVar(value=float(values["line_glow_transparency"])),
            "line_glow_gradient": tk.BooleanVar(value=bool(values["line_glow_gradient"])),
            "text_glow": tk.BooleanVar(value=bool(values["text_glow"])),
            "text_glow_color": tk.StringVar(value=str(values["text_glow_color"])),
            "text_glow_radius": tk.DoubleVar(value=float(values["text_glow_radius"])),
            "text_glow_transparency": tk.DoubleVar(value=float(values["text_glow_transparency"])),
            "text_glow_gradient": tk.BooleanVar(value=bool(values["text_glow_gradient"])),
        }
        frame = ttk.Frame(self, padding=12)
        frame.pack(fill="both", expand=True)
        rows = [
            ("字体", "font", ("Arial", "Microsoft YaHei UI", "Times New Roman", "Calibri")),
            ("字号(pt)", "font_size", None),
            ("线宽(pt)", "line_width", None),
            ("右边距(cm)", "right_margin_cm", None),
            ("下边距(cm)", "bottom_margin_cm", None),
            ("文字与横线间距(cm)", "text_gap_cm", None),
        ]
        for row, (label, key, choices) in enumerate(rows):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
            if choices:
                ttk.Combobox(frame, textvariable=self.vars[key], values=choices, width=23).grid(row=row, column=1, sticky="ew", pady=4)
            else:
                ttk.Entry(frame, textvariable=self.vars[key], width=25).grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Label(frame, text="文字颜色").grid(row=6, column=0, sticky="w", pady=4)
        ttk.Button(frame, textvariable=self.vars["color"], command=lambda: self._choose("color")).grid(row=6, column=1, sticky="ew", pady=4)
        ttk.Label(frame, text="横线颜色").grid(row=7, column=0, sticky="w", pady=4)
        ttk.Button(frame, textvariable=self.vars["line_color"], command=lambda: self._choose("line_color")).grid(row=7, column=1, sticky="ew", pady=4)
        ttk.Checkbutton(frame, text="使用标尺背景框", variable=self.vars["background_enabled"]).grid(row=8, column=0, columnspan=2, sticky="w", pady=(8, 4))
        ttk.Label(frame, text="背景颜色").grid(row=9, column=0, sticky="w", pady=4)
        ttk.Button(frame, textvariable=self.vars["background_color"], command=lambda: self._choose("background_color")).grid(row=9, column=1, sticky="ew", pady=4)
        ttk.Label(frame, text="背景透明度(%)").grid(row=10, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self.vars["background_transparency"]).grid(row=10, column=1, sticky="ew", pady=4)

        glow = ttk.LabelFrame(frame, text="加粗与发光（与组图工具一致）", padding=8)
        glow.grid(row=0, column=2, columnspan=2, rowspan=11, sticky="nsew", padx=(16, 0))
        ttk.Checkbutton(glow, text="标尺文字加粗", variable=self.vars["bold"]).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Checkbutton(glow, text="横线发光", variable=self.vars["line_glow"]).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Label(glow, text="颜色").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Button(glow, textvariable=self.vars["line_glow_color"], command=lambda: self._choose("line_glow_color")).grid(row=2, column=1, sticky="ew", pady=3)
        ttk.Label(glow, text="半径(pt)").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Entry(glow, textvariable=self.vars["line_glow_radius"], width=12).grid(row=3, column=1, sticky="ew", pady=3)
        ttk.Label(glow, text="透明度(%)").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Entry(glow, textvariable=self.vars["line_glow_transparency"], width=12).grid(row=4, column=1, sticky="ew", pady=3)
        ttk.Checkbutton(glow, text="渐变柔光", variable=self.vars["line_glow_gradient"]).grid(row=5, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Checkbutton(glow, text="文字发光", variable=self.vars["text_glow"]).grid(row=6, column=0, columnspan=2, sticky="w")
        ttk.Label(glow, text="颜色").grid(row=7, column=0, sticky="w", pady=3)
        ttk.Button(glow, textvariable=self.vars["text_glow_color"], command=lambda: self._choose("text_glow_color")).grid(row=7, column=1, sticky="ew", pady=3)
        ttk.Label(glow, text="半径(pt)").grid(row=8, column=0, sticky="w", pady=3)
        ttk.Entry(glow, textvariable=self.vars["text_glow_radius"], width=12).grid(row=8, column=1, sticky="ew", pady=3)
        ttk.Label(glow, text="透明度(%)").grid(row=9, column=0, sticky="w", pady=3)
        ttk.Entry(glow, textvariable=self.vars["text_glow_transparency"], width=12).grid(row=9, column=1, sticky="ew", pady=3)
        ttk.Checkbutton(glow, text="渐变柔光", variable=self.vars["text_glow_gradient"]).grid(row=10, column=0, columnspan=2, sticky="w")
        glow.columnconfigure(1, weight=1)
        buttons = ttk.Frame(frame)
        buttons.grid(row=11, column=0, columnspan=4, sticky="ew", pady=(12, 0))
        ttk.Button(buttons, text="取消", command=self.destroy).pack(side="right", padx=3)
        ttk.Button(buttons, text="应用", command=self._accept).pack(side="right", padx=3)

    def _choose(self, key: str) -> None:
        color = colorchooser.askcolor(self.vars[key].get(), parent=self)[1]
        if color:
            self.vars[key].set(color.upper())

    def _accept(self) -> None:
        try:
            result = {key: variable.get() for key, variable in self.vars.items()}
            if result["font_size"] <= 0 or result["line_width"] <= 0 or result["line_glow_radius"] < 0 or result["text_glow_radius"] < 0:
                raise ValueError("字号和线宽必须大于 0，发光半径不能小于 0")
            result["background_transparency"] = max(0.0, min(100.0, result["background_transparency"]))
            result["line_glow_transparency"] = max(0.0, min(100.0, result["line_glow_transparency"]))
            result["text_glow_transparency"] = max(0.0, min(100.0, result["text_glow_transparency"]))
            self.result = result
            self.destroy()
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)


class CropScaleDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, path: str, analysis: ImageAnalysis) -> None:
        super().__init__(parent)
        self.title("裁剪与原标尺确认")
        self.transient(parent)
        self.grab_set()
        self.resizable(True, True)
        dialog_width = min(980, max(760, self.winfo_screenwidth() - 80))
        dialog_height = min(760, max(540, self.winfo_screenheight() - 100))
        self.geometry(f"{dialog_width}x{dialog_height}")
        self.minsize(760, 520)
        self.result: dict | None = None
        self.path = path
        self.source = open_unchanged(path)
        gray = to_gray8(self.source)
        self.preview_rgb = np.repeat(gray[:, :, None], 3, axis=2)
        self.footer_var = tk.IntVar(value=int(analysis.footer_top_px))
        self.scale_value_var = tk.DoubleVar(value=float(analysis.scale_value))
        self.scale_unit_var = tk.StringVar(value=analysis.scale_unit)
        self.scale_bar_var = tk.DoubleVar(value=float(analysis.scale_bar_px))
        self.auto_scale_line = (
            (float(analysis.scale_bar_x1_px), float(analysis.scale_bar_y_px)),
            (float(analysis.scale_bar_x2_px), float(analysis.scale_bar_y_px)),
        ) if analysis.scale_bar_x2_px > analysis.scale_bar_x1_px else None
        self.manual_scale_line = self.auto_scale_line if analysis.scale_bar_manual else None
        self.marking_scale = False
        self.mark_start: tuple[float, float] | None = None
        self.mark_button_var = tk.StringVar(value="手动标记标尺线")
        self.mark_status_var = tk.StringVar(value="青色虚线为自动识别；如不准确，可手动沿原标尺拖线。")

        ttk.Label(self, text=Path(path).name, font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", padx=10, pady=(8, 3))
        self.canvas = tk.Canvas(self, width=850, height=360, background="#202326")
        self.canvas.bind("<Configure>", lambda _e: self._render())
        self.canvas.bind("<ButtonPress-1>", self._canvas_press)
        self.canvas.bind("<B1-Motion>", self._canvas_motion)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)

        controls = ttk.Frame(self, padding=10)
        controls.pack(fill="x")
        ttk.Label(controls, text="底栏裁剪线").grid(row=0, column=0, sticky="w")
        self.slider = ttk.Scale(
            controls, from_=int(self.source.shape[0] * 0.55), to=self.source.shape[0] - 1,
            variable=self.footer_var, command=lambda _v: self._render()
        )
        self.slider.grid(row=0, column=1, columnspan=3, sticky="ew", padx=8)
        ttk.Label(controls, textvariable=self.footer_var, width=7).grid(row=0, column=4)
        ttk.Label(controls, text="标尺数值").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.scale_value_var, width=10).grid(row=1, column=1, sticky="w", padx=(8, 3), pady=(8, 0))
        ttk.Combobox(controls, textvariable=self.scale_unit_var, values=("nm", "μm", "mm"), state="readonly", width=7).grid(row=1, column=2, sticky="w", padx=3, pady=(8, 0))
        ttk.Label(controls, text="原标尺长度(px)").grid(row=1, column=3, sticky="e", padx=(16, 6), pady=(8, 0))
        ttk.Entry(controls, textvariable=self.scale_bar_var, width=10).grid(row=1, column=4, sticky="e", pady=(8, 0))
        ttk.Button(controls, textvariable=self.mark_button_var, command=self._toggle_scale_marking).grid(
            row=2, column=0, sticky="w", pady=(9, 0)
        )
        ttk.Label(controls, textvariable=self.mark_status_var, foreground="#8A2BE2").grid(
            row=2, column=1, columnspan=4, sticky="w", padx=8, pady=(9, 0)
        )
        controls.columnconfigure(3, weight=1)
        buttons = ttk.Frame(self, padding=(10, 0, 10, 10))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="取消", command=self.destroy).pack(side="right", padx=3)
        ttk.Button(buttons, text="确认并重新拼接", command=self._accept).pack(side="right", padx=3)
        # Place the expanding preview last so small screens always keep all
        # scale/crop controls and action buttons visible.
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self._photo = None
        self._display_rect = (0, 0, 1, 1)
        self.after(20, self._render)

    def _render(self) -> None:
        if not self.winfo_exists():
            return
        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 160)
        h, w = self.preview_rgb.shape[:2]
        scale = min((cw - 20) / w, (ch - 20) / h)
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(self.preview_rgb, (tw, th), interpolation=cv2.INTER_AREA)
        x, y = (cw - tw) // 2, (ch - th) // 2
        self._display_rect = (x, y, scale, th)
        self._photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self.canvas.delete("all")
        self.canvas.create_image(x, y, image=self._photo, anchor="nw")
        line_y = y + int(self.footer_var.get() * scale)
        self.canvas.create_line(x, line_y, x + tw, line_y, fill="#00e5ff", width=2, dash=(7, 4))
        self.canvas.create_text(x + 8, line_y - 8, text="保留区域 ↑", fill="#00e5ff", anchor="sw")
        self.canvas.create_rectangle(x, line_y, x + tw, y + th, fill="#ff3b5c", stipple="gray25", outline="")

        if self.auto_scale_line:
            (x1, y1), (x2, y2) = self.auto_scale_line
            self.canvas.create_line(
                x + x1 * scale, y + y1 * scale, x + x2 * scale, y + y2 * scale,
                fill="#00e5ff", width=2, dash=(7, 4)
            )
            self.canvas.create_text(
                x + (x1 + x2) / 2 * scale, y + y1 * scale - 7,
                text=f"自动 {abs(x2 - x1):.1f}px", fill="#00e5ff", anchor="s"
            )
        if self.manual_scale_line:
            (x1, y1), (x2, y2) = self.manual_scale_line
            self.canvas.create_line(
                x + x1 * scale, y + y1 * scale, x + x2 * scale, y + y2 * scale,
                fill="#ff36d1", width=3, dash=(5, 3)
            )
            for px, py in ((x1, y1), (x2, y2)):
                cx, cy = x + px * scale, y + py * scale
                self.canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5, fill="#ff36d1", outline="white")
            self.canvas.create_text(
                x + (x1 + x2) / 2 * scale, y + y1 * scale - 9,
                text=f"手动 {abs(x2 - x1):.1f}px", fill="#ff36d1", anchor="s",
                font=("Microsoft YaHei UI", 10, "bold")
            )

    def _event_to_source(self, event) -> tuple[float, float]:
        x, y, scale, _ = self._display_rect
        px = max(0.0, min(self.source.shape[1] - 1.0, (event.x - x) / max(scale, 1e-6)))
        py = max(0.0, min(self.source.shape[0] - 1.0, (event.y - y) / max(scale, 1e-6)))
        return px, py

    def _set_footer_from_event(self, event) -> None:
        _, py = self._event_to_source(event)
        value = int(round(py))
        value = max(int(self.source.shape[0] * 0.55), min(self.source.shape[0] - 1, value))
        self.footer_var.set(value)
        self._render()

    def _canvas_press(self, event) -> None:
        if self.marking_scale:
            self.mark_start = self._event_to_source(event)
            self.manual_scale_line = (self.mark_start, self.mark_start)
            self._render()
        else:
            self._set_footer_from_event(event)

    def _canvas_motion(self, event) -> None:
        if self.marking_scale and self.mark_start:
            end_x, end_y = self._event_to_source(event)
            y = (self.mark_start[1] + end_y) / 2
            self.manual_scale_line = ((self.mark_start[0], y), (end_x, y))
            self.scale_bar_var.set(round(abs(end_x - self.mark_start[0]), 2))
            self._render()
        elif not self.marking_scale:
            self._set_footer_from_event(event)

    def _canvas_release(self, event) -> None:
        if not self.marking_scale or not self.mark_start:
            return
        end_x, end_y = self._event_to_source(event)
        y = (self.mark_start[1] + end_y) / 2
        length = abs(end_x - self.mark_start[0])
        if length < 3:
            self.manual_scale_line = None
            self.mark_status_var.set("标记太短，请从标尺横线一端拖到另一端。")
        else:
            self.manual_scale_line = ((self.mark_start[0], y), (end_x, y))
            self.scale_bar_var.set(round(length, 2))
            self.mark_status_var.set(f"已采用手动标尺：{length:.2f} px（洋红色虚线）")
            self.marking_scale = False
            self.mark_button_var.set("重新手动标记")
            self.canvas.configure(cursor="")
        self.mark_start = None
        self._render()

    def _toggle_scale_marking(self) -> None:
        self.marking_scale = not self.marking_scale
        if self.marking_scale:
            self.mark_button_var.set("取消标记")
            self.mark_status_var.set("请在原图中沿标尺横线从一端拖到另一端。")
            self.canvas.configure(cursor="crosshair")
        else:
            self.mark_button_var.set("手动标记标尺线")
            self.mark_status_var.set("已退出标尺标记模式。")
            self.canvas.configure(cursor="")

    def _accept(self) -> None:
        try:
            value = float(self.scale_value_var.get())
            bar = float(self.scale_bar_var.get())
            if value < 0 or bar < 0:
                raise ValueError("标尺数值和长度不能为负数")
            self.result = {
                "footer_top_px": int(self.footer_var.get()),
                "scale_value": value,
                "scale_unit": self.scale_unit_var.get(),
                "scale_bar_px": bar,
                "scale_bar_x1_px": float(self.manual_scale_line[0][0]) if self.manual_scale_line else float(self.auto_scale_line[0][0] if self.auto_scale_line else 0.0),
                "scale_bar_x2_px": float(self.manual_scale_line[1][0]) if self.manual_scale_line else float(self.auto_scale_line[1][0] if self.auto_scale_line else 0.0),
                "scale_bar_y_px": float(self.manual_scale_line[0][1]) if self.manual_scale_line else float(self.auto_scale_line[0][1] if self.auto_scale_line else 0.0),
                "scale_bar_manual": bool(self.manual_scale_line),
            }
            self.destroy()
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)


class UnifiedCropScaleDialog(tk.Toplevel):
    """Confirm one bottom-footer height and ruler for the whole project."""

    def __init__(
        self,
        parent: tk.Misc,
        paths: list[str],
        baseline_index: int,
        initial_analysis: ImageAnalysis,
        analyzer,
        existing: dict | None = None,
    ) -> None:
        super().__init__(parent)
        self.title("统一裁剪与标尺")
        self.transient(parent)
        self.grab_set()
        self.resizable(True, True)
        width = min(1040, max(760, self.winfo_screenwidth() - 80))
        height = min(780, max(540, self.winfo_screenheight() - 100))
        self.geometry(f"{width}x{height}")
        self.minsize(760, 520)
        self.paths = list(paths)
        self.analyzer = analyzer
        self.result: dict | None = None
        self.analysis_cache: dict[int, ImageAnalysis] = {baseline_index: initial_analysis}
        self.baseline_labels = [f"{index + 1}. {Path(path).name}" for index, path in enumerate(paths)]
        self.baseline_var = tk.StringVar(value=self.baseline_labels[baseline_index])
        self.before_after_var = tk.StringVar(value="裁剪后")
        self.no_footer_var = tk.BooleanVar(value=bool((existing or {}).get("no_footer", False)))
        self.footer_var = tk.IntVar()
        self.scale_value_var = tk.DoubleVar(value=float((existing or {}).get("scale_value", initial_analysis.scale_value)))
        self.scale_unit_var = tk.StringVar(value=str((existing or {}).get("scale_unit", initial_analysis.scale_unit)))
        self.scale_bar_var = tk.DoubleVar(value=float((existing or {}).get("scale_bar_px", initial_analysis.scale_bar_px)))
        self.info_var = tk.StringVar()
        self.detect_var = tk.StringVar()
        self.mark_status_var = tk.StringVar(value="青色虚线为自动识别；如不准确，可手动沿原标尺拖线。")
        self.mark_button_var = tk.StringVar(value="手动标记标尺线")
        self.marking_scale = False
        self.mark_start: tuple[float, float] | None = None
        self.manual_crop_touched = bool((existing or {}).get("confirmed", False))
        self.detection_failed = False
        self._photo = None
        self._display_rect = (0.0, 0.0, 1.0, 1.0)
        self.baseline_index = baseline_index
        self.source = open_unchanged(paths[baseline_index])
        self.preview_rgb = self._rgb(self.source)
        self.auto_scale_line = None
        self.manual_scale_line = None

        top = ttk.Frame(self, padding=(10, 8, 10, 4))
        top.pack(fill="x")
        ttk.Label(top, text="基准图片").pack(side="left")
        baseline_combo = ttk.Combobox(
            top, textvariable=self.baseline_var, values=self.baseline_labels, state="readonly", width=42
        )
        baseline_combo.pack(side="left", padx=(6, 14), fill="x", expand=True)
        baseline_combo.bind("<<ComboboxSelected>>", self._change_baseline)
        ttk.Radiobutton(top, text="裁剪前", value="裁剪前", variable=self.before_after_var, command=self._render).pack(side="left", padx=3)
        ttk.Radiobutton(top, text="裁剪后", value="裁剪后", variable=self.before_after_var, command=self._render).pack(side="left", padx=3)

        ttk.Label(
            self,
            textvariable=self.detect_var,
            foreground="#8A2BE2",
            padding=(10, 2),
            wraplength=960,
        ).pack(fill="x")

        controls = ttk.Frame(self, padding=(10, 4, 10, 6))
        controls.pack(fill="x")
        ttk.Label(controls, text="底栏裁剪线").grid(row=0, column=0, sticky="w")
        self.slider = ttk.Scale(
            controls, variable=self.footer_var, command=self._slider_changed
        )
        self.slider.grid(row=0, column=1, columnspan=3, sticky="ew", padx=8)
        ttk.Label(controls, textvariable=self.footer_var, width=7).grid(row=0, column=4)
        ttk.Checkbutton(
            controls, text="本项目无底栏，不裁剪", variable=self.no_footer_var, command=self._toggle_no_footer
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(controls, textvariable=self.info_var, foreground="#186a3b").grid(
            row=1, column=2, columnspan=3, sticky="e", pady=(6, 0)
        )
        ttk.Label(controls, text="标尺数值").grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.scale_value_var, width=10).grid(row=2, column=1, sticky="w", padx=(8, 3), pady=(8, 0))
        ttk.Combobox(
            controls, textvariable=self.scale_unit_var, values=("nm", "μm", "mm"), state="readonly", width=7
        ).grid(row=2, column=2, sticky="w", padx=3, pady=(8, 0))
        ttk.Label(controls, text="原标尺长度(px)").grid(row=2, column=3, sticky="e", padx=(16, 6), pady=(8, 0))
        ttk.Entry(controls, textvariable=self.scale_bar_var, width=10).grid(row=2, column=4, sticky="e", pady=(8, 0))
        ttk.Button(controls, textvariable=self.mark_button_var, command=self._toggle_scale_marking).grid(
            row=3, column=0, sticky="w", pady=(8, 0)
        )
        ttk.Label(controls, textvariable=self.mark_status_var, foreground="#8A2BE2").grid(
            row=3, column=1, columnspan=4, sticky="w", padx=8, pady=(8, 0)
        )
        controls.columnconfigure(3, weight=1)

        buttons = ttk.Frame(self, padding=(10, 0, 10, 10))
        buttons.pack(fill="x")
        ttk.Label(buttons, text="方向键 ±1 px；Shift+方向键 ±10 px", foreground="#666666").pack(side="left")
        ttk.Button(buttons, text="取消", command=self.destroy).pack(side="right", padx=3)
        ttk.Button(buttons, text="确认并应用到全部图片", command=self._accept).pack(side="right", padx=3)

        self.canvas = tk.Canvas(self, background="#202326", highlightthickness=1, highlightbackground="#6a6f75")
        self.canvas.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.canvas.bind("<Configure>", lambda _event: self._render())
        self.canvas.bind("<ButtonPress-1>", self._canvas_press)
        self.canvas.bind("<B1-Motion>", self._canvas_motion)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)
        self.bind("<Up>", lambda event: self._keyboard_adjust(event, -1))
        self.bind("<Down>", lambda event: self._keyboard_adjust(event, 1))
        self._set_analysis(initial_analysis, existing)
        self.after(30, self._render)

    @staticmethod
    def _rgb(image: np.ndarray) -> np.ndarray:
        gray = to_gray8(image)
        return np.repeat(gray[:, :, None], 3, axis=2)

    def _set_analysis(self, analysis: ImageAnalysis, existing: dict | None = None) -> None:
        height = self.source.shape[0]
        self.slider.configure(from_=int(height * 0.55), to=height)
        if existing and existing.get("confirmed"):
            footer_top = height if existing.get("no_footer") else height - int(existing.get("footer_height_px", 0))
            self.detection_failed = False
            self.detect_var.set("正在修改已经确认的项目统一裁剪；确认后会替换全部图片的裁剪高度。")
        else:
            self.detection_failed = int(analysis.footer_top_px) >= height
            footer_top = int(height * 0.85) if self.detection_failed else int(analysis.footer_top_px)
            self.detect_var.set(
                "没有可靠识别到底栏顶部。请拖动裁剪线、使用滑块/方向键手动调整，或选择“本项目无底栏”。"
                if self.detection_failed else
                "已自动识别第一张基准图的底栏顶部。请检查裁剪后预览，确认后才会开始拼接。"
            )
        self.footer_var.set(max(int(height * 0.55), min(height, footer_top)))
        self.scale_value_var.set(float((existing or {}).get("scale_value", analysis.scale_value)))
        self.scale_unit_var.set(str((existing or {}).get("scale_unit", analysis.scale_unit)))
        self.scale_bar_var.set(float((existing or {}).get("scale_bar_px", analysis.scale_bar_px)))
        if existing and float(existing.get("scale_bar_x2_px", 0)) > float(existing.get("scale_bar_x1_px", 0)):
            line = (
                (float(existing["scale_bar_x1_px"]), float(existing.get("scale_bar_y_px", 0))),
                (float(existing["scale_bar_x2_px"]), float(existing.get("scale_bar_y_px", 0))),
            )
            self.auto_scale_line = line
            self.manual_scale_line = line if existing.get("scale_bar_manual") else None
        else:
            self.auto_scale_line = (
                ((float(analysis.scale_bar_x1_px), float(analysis.scale_bar_y_px)),
                 (float(analysis.scale_bar_x2_px), float(analysis.scale_bar_y_px)))
                if analysis.scale_bar_x2_px > analysis.scale_bar_x1_px else None
            )
            self.manual_scale_line = self.auto_scale_line if analysis.scale_bar_manual else None
        self._update_info()

    def _change_baseline(self, _event=None) -> None:
        index = self.baseline_labels.index(self.baseline_var.get())
        self.baseline_index = index
        self.source = open_unchanged(self.paths[index])
        self.preview_rgb = self._rgb(self.source)
        self.detect_var.set(f"正在分析基准图片：{Path(self.paths[index]).name}……")
        self.update_idletasks()
        try:
            analysis = self.analysis_cache.get(index)
            if analysis is None:
                analysis = self.analyzer.analyze(self.paths[index], run_ocr=True)
                self.analysis_cache[index] = analysis
            self.no_footer_var.set(False)
            self.manual_crop_touched = False
            self._set_analysis(analysis)
            self._render()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"无法分析基准图片：{exc}", parent=self)

    def _slider_changed(self, _value=None) -> None:
        if not hasattr(self, "source"):
            return
        self.manual_crop_touched = True
        self.no_footer_var.set(False)
        self._update_info()
        self._render()

    def _toggle_no_footer(self) -> None:
        if self.no_footer_var.get():
            self.footer_var.set(self.source.shape[0])
            self.manual_crop_touched = True
            self.detect_var.set("已选择本项目无底栏：所有图片都会保留完整高度。")
        else:
            self.footer_var.set(int(self.source.shape[0] * 0.85) if self.detection_failed else min(self.footer_var.get(), self.source.shape[0] - 1))
        self._update_info()
        self._render()

    def _keyboard_adjust(self, event, direction: int) -> str:
        if self.no_footer_var.get():
            return "break"
        step = 10 if event.state & 0x0001 else 1
        minimum = int(self.source.shape[0] * 0.55)
        self.footer_var.set(max(minimum, min(self.source.shape[0] - 1, self.footer_var.get() + direction * step)))
        self.manual_crop_touched = True
        self._update_info()
        self._render()
        return "break"

    def _update_info(self) -> None:
        height, width = self.source.shape[:2]
        footer_top = height if self.no_footer_var.get() else int(self.footer_var.get())
        removed = max(0, height - footer_top)
        self.info_var.set(f"底部裁掉 {removed} px；裁剪后 {width} × {footer_top} px")

    def _render(self) -> None:
        if not self.winfo_exists() or not hasattr(self, "canvas"):
            return
        before = self.before_after_var.get() == "裁剪前"
        footer_top = self.source.shape[0] if self.no_footer_var.get() else int(self.footer_var.get())
        shown = self.preview_rgb if before else self.preview_rgb[:max(1, footer_top)]
        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 160)
        height, width = shown.shape[:2]
        scale = min((cw - 20) / width, (ch - 20) / height)
        tw, th = max(1, int(width * scale)), max(1, int(height * scale))
        x, y = (cw - tw) // 2, (ch - th) // 2
        resized = cv2.resize(shown, (tw, th), interpolation=cv2.INTER_AREA)
        self._photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self._display_rect = (float(x), float(y), float(scale), float(th))
        self.canvas.delete("all")
        self.canvas.create_image(x, y, image=self._photo, anchor="nw")
        if before and not self.no_footer_var.get():
            line_y = y + footer_top * scale
            self.canvas.create_line(x, line_y, x + tw, line_y, fill="#00e5ff", width=3, dash=(7, 4))
            self.canvas.create_text(x + 8, line_y - 8, text="保留区域 ↑", fill="#00e5ff", anchor="sw")
            self.canvas.create_rectangle(x, line_y, x + tw, y + th, fill="#ff3b5c", stipple="gray25", outline="")
        self.canvas.create_text(x + 8, y + 8, text=self.before_after_var.get(), fill="#00e5ff", anchor="nw", font=("Microsoft YaHei UI", 11, "bold"))
        for line, color, label in (
            (self.auto_scale_line, "#00e5ff", "自动"),
            (self.manual_scale_line, "#ff36d1", "手动"),
        ):
            if not line:
                continue
            (x1, y1), (x2, y2) = line
            if y1 >= shown.shape[0]:
                continue
            self.canvas.create_line(x + x1 * scale, y + y1 * scale, x + x2 * scale, y + y2 * scale, fill=color, width=3, dash=(5, 3))
            self.canvas.create_text(x + (x1 + x2) / 2 * scale, y + y1 * scale - 7, text=f"{label} {abs(x2 - x1):.1f}px", fill=color, anchor="s")

    def _event_to_source(self, event) -> tuple[float, float]:
        x, y, scale, _height = self._display_rect
        px = max(0.0, min(self.source.shape[1] - 1.0, (event.x - x) / max(scale, 1e-8)))
        py = max(0.0, min(self.source.shape[0] - 1.0, (event.y - y) / max(scale, 1e-8)))
        return px, py

    def _canvas_press(self, event) -> None:
        if self.marking_scale:
            self.before_after_var.set("裁剪前")
            self.mark_start = self._event_to_source(event)
            self.manual_scale_line = (self.mark_start, self.mark_start)
        elif self.before_after_var.get() == "裁剪前" and not self.no_footer_var.get():
            self.footer_var.set(int(round(self._event_to_source(event)[1])))
            self.manual_crop_touched = True
            self._update_info()
        self._render()

    def _canvas_motion(self, event) -> None:
        if self.marking_scale and self.mark_start:
            end_x, end_y = self._event_to_source(event)
            line_y = (self.mark_start[1] + end_y) / 2
            self.manual_scale_line = ((self.mark_start[0], line_y), (end_x, line_y))
            self.scale_bar_var.set(round(abs(end_x - self.mark_start[0]), 2))
        elif self.before_after_var.get() == "裁剪前" and not self.no_footer_var.get():
            minimum = int(self.source.shape[0] * 0.55)
            self.footer_var.set(max(minimum, min(self.source.shape[0] - 1, int(round(self._event_to_source(event)[1])))))
            self.manual_crop_touched = True
            self._update_info()
        self._render()

    def _canvas_release(self, event) -> None:
        if not self.marking_scale or not self.mark_start:
            return
        end_x, end_y = self._event_to_source(event)
        line_y = (self.mark_start[1] + end_y) / 2
        length = abs(end_x - self.mark_start[0])
        if length < 3:
            self.manual_scale_line = None
            self.mark_status_var.set("标记太短，请从标尺横线一端拖到另一端。")
        else:
            self.manual_scale_line = ((self.mark_start[0], line_y), (end_x, line_y))
            self.scale_bar_var.set(round(length, 2))
            self.mark_status_var.set(f"已采用手动标尺：{length:.2f} px（洋红色虚线）")
            self.marking_scale = False
            self.mark_button_var.set("重新手动标记")
            self.canvas.configure(cursor="")
        self.mark_start = None
        self._render()

    def _toggle_scale_marking(self) -> None:
        self.marking_scale = not self.marking_scale
        if self.marking_scale:
            self.before_after_var.set("裁剪前")
            self.mark_button_var.set("取消标记")
            self.mark_status_var.set("请在原图中沿标尺横线从一端拖到另一端。")
            self.canvas.configure(cursor="crosshair")
        else:
            self.mark_button_var.set("手动标记标尺线")
            self.mark_status_var.set("已退出标尺标记模式。")
            self.canvas.configure(cursor="")
        self._render()

    def _accept(self) -> None:
        if self.detection_failed and not self.manual_crop_touched and not self.no_footer_var.get():
            messagebox.showwarning(APP_NAME, "未可靠识别到底栏。请先手动移动一次裁剪线，或选择“本项目无底栏”。", parent=self)
            return
        try:
            scale_value = float(self.scale_value_var.get())
            scale_bar = float(self.scale_bar_var.get())
            if scale_value < 0 or scale_bar < 0:
                raise ValueError("标尺数值和长度不能为负数")
            height = self.source.shape[0]
            footer_top = height if self.no_footer_var.get() else int(self.footer_var.get())
            chosen_line = self.manual_scale_line or self.auto_scale_line
            self.result = {
                "confirmed": True,
                "baseline_index": self.baseline_index,
                "footer_height_px": 0 if self.no_footer_var.get() else max(0, height - footer_top),
                "no_footer": bool(self.no_footer_var.get()),
                "scale_value": scale_value,
                "scale_unit": self.scale_unit_var.get(),
                "scale_bar_px": scale_bar,
                "scale_bar_x1_px": float(chosen_line[0][0]) if chosen_line else 0.0,
                "scale_bar_x2_px": float(chosen_line[1][0]) if chosen_line else 0.0,
                "scale_bar_y_px": float(chosen_line[0][1]) if chosen_line else 0.0,
                "scale_bar_manual": bool(self.manual_scale_line),
            }
            self.destroy()
        except Exception as exc:
            messagebox.showerror(APP_NAME, str(exc), parent=self)


class ManualPointsDialog(tk.Toplevel):
    COLORS = ("#00e5ff", "#ff4fd8")

    def __init__(self, parent: tk.Misc, image_a: np.ndarray, image_b: np.ndarray, label_a: str, label_b: str) -> None:
        super().__init__(parent)
        self.title("两点手动拼接")
        self.transient(parent)
        self.grab_set()
        width = min(1280, max(820, self.winfo_screenwidth() - 60))
        height = min(780, max(540, self.winfo_screenheight() - 100))
        self.geometry(f"{width}x{height}")
        self.minsize(800, 520)
        self.points_a: list[tuple[float, float]] = []
        self.points_b: list[tuple[float, float]] = []
        self.result: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None = None
        self.images = [self._rgb8(image_a), self._rgb8(image_b)]
        self.photos = [None, None]
        self.mapping = [(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
        self.zoom = [1.0, 1.0]
        self.pan = [[0.0, 0.0], [0.0, 0.0]]
        self.pan_drag: tuple[int, int, int, float, float] | None = None
        self.status_var = tk.StringVar(
            value="A 与 A1 会重合；B 与 B1 只用于确定方向，不会强制重合或缩放。滚轮缩放，右键/中键拖动。"
        )
        ttk.Label(self, textvariable=self.status_var, padding=8, foreground="#5b2fb5").pack(fill="x")
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, padx=8)
        self.canvases: list[tk.Canvas] = []
        for index, label in enumerate((f"图1（固定）：{label_a}", f"图2（仅旋转和平移）：{label_b}")):
            frame = ttk.LabelFrame(body, text=label, padding=4)
            frame.pack(side="left", fill="both", expand=True, padx=4)
            canvas = tk.Canvas(frame, background="#202326")
            # Append before packing/binding: Configure may fire immediately.
            self.canvases.append(canvas)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", lambda _e, i=index: self._render(i))
            canvas.bind("<Button-1>", lambda e, i=index: self._click(i, e))
            canvas.bind("<MouseWheel>", lambda e, i=index: self._zoom(i, e))
            canvas.bind("<ButtonPress-2>", lambda e, i=index: self._pan_start(i, e))
            canvas.bind("<B2-Motion>", lambda e, i=index: self._pan_move(i, e))
            canvas.bind("<ButtonRelease-2>", self._pan_end)
            canvas.bind("<ButtonPress-3>", lambda e, i=index: self._pan_start(i, e))
            canvas.bind("<B3-Motion>", lambda e, i=index: self._pan_move(i, e))
            canvas.bind("<ButtonRelease-3>", self._pan_end)
        buttons = ttk.Frame(self, padding=8)
        buttons.pack(side="bottom", fill="x", before=body)
        ttk.Button(buttons, text="清空", command=self._clear).pack(side="left")
        ttk.Button(buttons, text="撤销上一个点", command=self._undo_point).pack(side="left", padx=5)
        ttk.Button(buttons, text="取消", command=self.destroy).pack(side="right", padx=3)
        ttk.Button(buttons, text="按点和方向对齐", command=self._accept).pack(side="right", padx=3)
        self.after(80, lambda: (self._render(0), self._render(1)))

    @staticmethod
    def _rgb8(image: np.ndarray) -> np.ndarray:
        gray = to_gray8(image)
        return np.repeat(gray[:, :, None], 3, axis=2)

    def _render(self, index: int) -> None:
        if index >= len(self.canvases):
            return
        canvas = self.canvases[index]
        image = self.images[index]
        cw, ch = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        h, w = image.shape[:2]
        scale = min((cw - 12) / w, (ch - 12) / h) * self.zoom[index]
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))
        x = (cw - tw) / 2 + self.pan[index][0]
        y = (ch - th) / 2 + self.pan[index][1]
        self.mapping[index] = (x, y, scale)
        resized = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
        self.photos[index] = ImageTk.PhotoImage(Image.fromarray(resized))
        canvas.delete("all")
        canvas.create_image(x, y, image=self.photos[index], anchor="nw")
        points = self.points_a if index == 0 else self.points_b
        labels = ("A", "B") if index == 0 else ("A1", "B1")
        for point_index, (px, py) in enumerate(points):
            cx, cy = x + px * scale, y + py * scale
            color = self.COLORS[point_index]
            canvas.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, outline="white", width=4)
            canvas.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, outline=color, width=2)
            canvas.create_text(cx + 10, cy - 10, text=labels[point_index], fill=color, anchor="sw", font=("Arial", 11, "bold"))

    def _click(self, index: int, event) -> None:
        x, y, scale = self.mapping[index]
        image = self.images[index]
        px, py = (event.x - x) / max(scale, 1e-8), (event.y - y) / max(scale, 1e-8)
        if not (0 <= px < image.shape[1] and 0 <= py < image.shape[0]):
            return
        if index == 1 and len(self.points_a) < 2:
            messagebox.showinfo(APP_NAME, "请先在左图标记 A、B。", parent=self)
            return
        points = self.points_a if index == 0 else self.points_b
        if len(points) >= 2:
            messagebox.showinfo(APP_NAME, "这张图片已有两个点，可撤销或清空后重新标记。", parent=self)
            return
        points.append((px, py))
        self._render(index)
        if len(self.points_a) < 2:
            self.status_var.set("请继续在左图标记 B。")
        elif len(self.points_b) == 0:
            self.status_var.set("左图已完成，请在右图标记与 A 对应的 A1。")
        elif len(self.points_b) == 1:
            self.status_var.set("请在右图标记与 B 对应的 B1。")
        else:
            self.status_var.set("四个点已完成，点击“按点和方向对齐”。")

    def _zoom(self, index: int, event) -> None:
        old_x, old_y, old_scale = self.mapping[index]
        source_x = (event.x - old_x) / max(old_scale, 1e-8)
        source_y = (event.y - old_y) / max(old_scale, 1e-8)
        self.zoom[index] = max(1.0, min(12.0, self.zoom[index] * (1.15 if event.delta > 0 else 1 / 1.15)))
        canvas, image = self.canvases[index], self.images[index]
        cw, ch = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        h, w = image.shape[:2]
        new_scale = min((cw - 12) / w, (ch - 12) / h) * self.zoom[index]
        self.pan[index][0] = event.x - source_x * new_scale - (cw - w * new_scale) / 2
        self.pan[index][1] = event.y - source_y * new_scale - (ch - h * new_scale) / 2
        self._render(index)

    def _pan_start(self, index: int, event) -> None:
        self.pan_drag = (index, event.x, event.y, self.pan[index][0], self.pan[index][1])
        self.canvases[index].configure(cursor="fleur")

    def _pan_move(self, index: int, event) -> None:
        if not self.pan_drag or self.pan_drag[0] != index:
            return
        _, start_x, start_y, pan_x, pan_y = self.pan_drag
        self.pan[index] = [pan_x + event.x - start_x, pan_y + event.y - start_y]
        self._render(index)

    def _pan_end(self, _event=None) -> None:
        if self.pan_drag:
            self.canvases[self.pan_drag[0]].configure(cursor="")
        self.pan_drag = None

    def _clear(self) -> None:
        self.points_a.clear()
        self.points_b.clear()
        self.status_var.set("先在左图依次点击 A、B，再在右图点击 A1、B1。")
        self._render(0)
        self._render(1)

    def _undo_point(self) -> None:
        if self.points_b:
            self.points_b.pop()
            self._render(1)
        elif self.points_a:
            self.points_a.pop()
            self._render(0)
        self.status_var.set("已撤销上一个标记点。")

    def _accept(self) -> None:
        if len(self.points_a) != 2 or len(self.points_b) != 2:
            messagebox.showwarning(APP_NAME, "请完整标记 A、B、A1、B1 四个点。", parent=self)
            return
        self.result = (self.points_a, self.points_b)
        self.destroy()


class RefinementSettingsDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, initial: dict) -> None:
        super().__init__(parent)
        self.title("接缝完善设置")
        self.transient(parent)
        self.grab_set()
        self.resizable(False, False)
        self.result: dict | None = None
        self.vars = {
            "allow_rigid": tk.BooleanVar(value=bool(initial.get("allow_rigid", True))),
            "allow_uniform_scale": tk.BooleanVar(value=bool(initial.get("allow_uniform_scale", True))),
            "allow_nonuniform": tk.BooleanVar(value=bool(initial.get("allow_nonuniform", False))),
            "allow_perspective": tk.BooleanVar(value=bool(initial.get("allow_perspective", False))),
            "scale_limit_percent": tk.StringVar(value=f"±{int(initial.get('scale_limit_percent', 10))}%"),
            "perspective_limit_percent": tk.StringVar(value=f"{int(initial.get('perspective_limit_percent', 5))}%"),
        }
        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(
            frame,
            text="这些变形只在当前接缝附近逐渐生效，并保护下一条接缝。初始自动拼接始终不缩放。",
            wraplength=430,
            foreground="#5b2fb5",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        labels = (
            ("允许旋转和平移微调", "allow_rigid"),
            ("允许等比例缩放", "allow_uniform_scale"),
            ("允许非等比例拉伸", "allow_nonuniform"),
            ("允许透视微调", "allow_perspective"),
        )
        for row, (label, key) in enumerate(labels, 1):
            ttk.Checkbutton(frame, text=label, variable=self.vars[key]).grid(
                row=row, column=0, columnspan=2, sticky="w", pady=3
            )
        ttk.Label(frame, text="缩放/拉伸上限").grid(row=5, column=0, sticky="w", pady=(8, 3))
        ttk.Combobox(
            frame, textvariable=self.vars["scale_limit_percent"], values=("±5%", "±10%", "±20%"),
            state="readonly", width=12,
        ).grid(row=5, column=1, sticky="e", pady=(8, 3))
        ttk.Label(frame, text="透视角点移动上限").grid(row=6, column=0, sticky="w", pady=3)
        ttk.Combobox(
            frame, textvariable=self.vars["perspective_limit_percent"], values=("2%", "5%", "10%"),
            state="readonly", width=12,
        ).grid(row=6, column=1, sticky="e", pady=3)
        buttons = ttk.Frame(frame)
        buttons.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        ttk.Button(buttons, text="取消", command=self.destroy).pack(side="right", padx=3)
        ttk.Button(buttons, text="保存设置", command=self._accept).pack(side="right", padx=3)

    def _accept(self) -> None:
        self.result = {
            "allow_rigid": bool(self.vars["allow_rigid"].get()),
            "allow_uniform_scale": bool(self.vars["allow_uniform_scale"].get()),
            "allow_nonuniform": bool(self.vars["allow_nonuniform"].get()),
            "allow_perspective": bool(self.vars["allow_perspective"].get()),
            "scale_limit_percent": int(self.vars["scale_limit_percent"].get().strip("±%")),
            "perspective_limit_percent": int(self.vars["perspective_limit_percent"].get().strip("%")),
        }
        self.destroy()


class RefinementPreviewDialog(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Misc,
        before_full: np.ndarray,
        after_full: np.ndarray,
        crop_box: tuple[int, int, int, int],
        stats: list[tuple[int, dict[str, float]]],
        title: str,
    ) -> None:
        super().__init__(parent)
        self.title(title)
        self.transient(parent)
        self.grab_set()
        width = min(1060, max(760, self.winfo_screenwidth() - 80))
        height = min(760, max(520, self.winfo_screenheight() - 100))
        self.geometry(f"{width}x{height}")
        self.minsize(720, 500)
        self.result = False
        self.before_full = self._rgb8(before_full)
        self.after_full = self._rgb8(after_full)
        self.crop_box = crop_box
        self.state_var = tk.StringVar(value="完善后")
        self.view_var = tk.StringVar(value="接缝放大")
        self.photo = None

        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")
        ttk.Label(top, text="显示：").pack(side="left")
        for text in ("完善前", "完善后"):
            ttk.Radiobutton(top, text=text, value=text, variable=self.state_var, command=self._render).pack(side="left", padx=3)
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=10)
        for text in ("接缝放大", "全图"):
            ttk.Radiobutton(top, text=text, value=text, variable=self.view_var, command=self._render).pack(side="left", padx=3)
        ttk.Label(top, text="切换“完善前/后”检查细节", foreground="#5b2fb5").pack(side="right")

        self.canvas = tk.Canvas(self, background="#202326", highlightthickness=1, highlightbackground="#6a6f75")
        self.canvas.pack(fill="both", expand=True, padx=10)
        self.canvas.bind("<Configure>", lambda _event: self._render())
        stats_text = []
        for image_index, item in stats:
            stats_text.append(
                f"图{image_index + 1}: 主缩放 {item['scale_x']:.4f}/{item['scale_y']:.4f}，"
                f"旋转 {item['rotation_deg']:+.3f}°，平移 {item['translation_px']:.1f}px，"
                f"透视 {item['perspective_shift_px']:.1f}px，影响 {item['affected_percent']:.1f}%"
            )
        ttk.Label(self, text="\n".join(stats_text), wraplength=980, justify="left", padding=(10, 6)).pack(fill="x")
        buttons = ttk.Frame(self, padding=(10, 0, 10, 10))
        buttons.pack(fill="x")
        ttk.Button(buttons, text="放弃", command=self.destroy).pack(side="right", padx=3)
        ttk.Button(buttons, text="应用完善", command=self._accept).pack(side="right", padx=3)
        self.after(40, self._render)

    @staticmethod
    def _rgb8(image: np.ndarray) -> np.ndarray:
        gray = to_gray8(image)
        return np.repeat(gray[:, :, None], 3, axis=2)

    def _render(self) -> None:
        if not self.winfo_exists():
            return
        image = self.after_full if self.state_var.get() == "完善后" else self.before_full
        if self.view_var.get() == "接缝放大":
            x1, y1, x2, y2 = self.crop_box
            image = image[y1:y2, x1:x2]
        if image.size == 0:
            return
        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 160)
        height, width = image.shape[:2]
        scale = min((cw - 16) / width, (ch - 16) / height)
        tw, th = max(1, int(width * scale)), max(1, int(height * scale))
        resized = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")
        self.canvas.create_text(12, 12, text=self.state_var.get(), fill="#00e5ff", anchor="nw", font=("Microsoft YaHei UI", 11, "bold"))

    def _accept(self) -> None:
        self.result = True
        self.destroy()


class StitchApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_NAME)
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        window_width = min(1380, max(900, screen_width - 40))
        window_height = min(850, max(540, screen_height - 90))
        self.geometry(f"{window_width}x{window_height}")
        self.minsize(900, 540)
        self.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.paths: list[str] = []
        self.result: StitchResult | None = None
        self.project_file: Path | None = None
        self.pending_transforms: list[np.ndarray] | None = None
        self.pending_working_paths: list[str] | None = None
        self.analysis_overrides: dict[str, dict] = {}
        self.uniform_crop_confirmed = False
        self.uniform_footer_height_px = 0
        self.uniform_no_footer = False
        self.crop_baseline_index = 0
        self.uniform_scale_info: dict = {}
        self.crop_dialog_open = False
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.worker: threading.Thread | None = None
        self.events: queue.Queue = queue.Queue()
        self.stitcher = ImageStitcher()
        self.preview_photo = None
        self.preview_scale = 1.0
        self.quick_preview_image: np.ndarray | None = None
        self.quick_preview_mask: np.ndarray | None = None
        self.quick_preview_render_scale = 1.0
        self.quick_preview_full_size: tuple[int, int] | None = None
        self.preview_generation = 0
        self.manual_dirty = False
        self.refine_options = {
            "allow_rigid": True,
            "allow_uniform_scale": True,
            "allow_nonuniform": False,
            "allow_perspective": False,
            "scale_limit_percent": 10,
            "perspective_limit_percent": 5,
        }
        self.scale_style = dict(DEFAULT_SCALE_STYLE)
        self.drag_start: tuple[int, int] | None = None
        self.drag_transforms: list[np.ndarray] | None = None
        self.preview_origin = (0.0, 0.0)
        self.preview_coordinate_factor = 1.0
        self._build_ui()
        self.after(80, self._poll_events)
        self.after(400, self._check_recovery)

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 10, "bold"))

        toolbar = ttk.Frame(self, padding=(10, 8))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="新建项目", command=self.new_project).pack(side="left", padx=3)
        ttk.Button(toolbar, text="打开项目", command=self.open_project).pack(side="left", padx=3)
        ttk.Button(toolbar, text="保存项目", command=self.save_project).pack(side="left", padx=3)
        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(toolbar, text="选择图片", command=self.select_images, style="Accent.TButton").pack(side="left", padx=3)
        ttk.Button(toolbar, text="自动拼接", command=self.start_stitch, style="Accent.TButton").pack(side="left", padx=3)
        ttk.Button(toolbar, text="手动拼接", command=self.start_manual_workspace).pack(side="left", padx=3)
        ttk.Button(toolbar, text="取消", command=self.cancel).pack(side="left", padx=3)
        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(toolbar, text="导出图片", command=self.export_image).pack(side="left", padx=3)
        ttk.Button(toolbar, text="插入 PPT", command=self.insert_office).pack(side="left", padx=3)

        paned = ttk.Panedwindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        left = ttk.Frame(paned, width=430)
        right = ttk.Frame(paned)
        paned.add(left, weight=0)
        paned.add(right, weight=1)

        settings = ttk.LabelFrame(left, text="拼接设置", padding=8)
        settings.pack(fill="x", pady=(0, 8))
        self.mode_var = tk.StringVar(value="自动")
        self.closure_var = tk.StringVar(value="自动判断闭合")
        self.blend_var = tk.StringVar(value="标准融合")
        self.host_var = tk.StringVar(value="自动")
        self.auto_crop_var = tk.BooleanVar(value=False)
        self.show_scale_var = tk.BooleanVar(value=True)
        self.scale_limit_var = tk.StringVar(value="±10%")
        self.ppt_mode_var = tk.StringVar(value="可编辑组图")
        self.advanced_var = tk.BooleanVar(value=False)
        self.export_format_var = tk.StringVar(value="TIFF")
        def compact_combo(row, column, label, variable, values, width=11):
            ttk.Label(settings, text=label).grid(row=row, column=column, sticky="w", padx=(0, 4), pady=3)
            ttk.Combobox(settings, textvariable=variable, values=values, state="readonly", width=width).grid(
                row=row, column=column + 1, sticky="ew", padx=(0, 8), pady=3
            )

        compact_combo(0, 0, "拍摄方法", self.mode_var, ("自动", "线性", "曲线", "平面"), 10)
        compact_combo(0, 2, "融合强度", self.blend_var, ("无融合", "轻度融合", "标准融合", "强融合"), 10)
        compact_combo(1, 0, "目标软件", self.host_var, ("自动", "WPS 演示", "Microsoft PowerPoint"), 13)
        compact_combo(1, 2, "导出格式", self.export_format_var, ("TIFF", "PNG", "JPG"), 8)
        compact_combo(2, 0, "完善变形上限", self.scale_limit_var, ("±5%", "±10%", "±20%"), 10)
        compact_combo(2, 2, "PPT 方式", self.ppt_mode_var, ("可编辑组图", "整体图片"), 10)
        compact_combo(3, 0, "曲线首尾", self.closure_var, ("自动判断闭合", "开放曲线", "闭合环形"), 13)
        ttk.Checkbutton(settings, text="自动裁除空白边缘", variable=self.auto_crop_var).grid(row=4, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Checkbutton(
            settings, text="添加可编辑标尺", variable=self.show_scale_var,
            command=lambda: (self._render_preview(), self._write_recovery()),
        ).grid(row=4, column=2, columnspan=2, sticky="w", pady=3)
        ttk.Checkbutton(settings, text="显示高级调整", variable=self.advanced_var, command=self._toggle_advanced).grid(row=5, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Button(settings, text="标尺样式……", command=self.edit_scale_style).grid(row=5, column=2, columnspan=2, sticky="ew", pady=3)
        settings.columnconfigure(1, weight=1)
        settings.columnconfigure(3, weight=1)

        self.image_frame = ttk.LabelFrame(left, text="图片列表（统一裁剪默认使用第一张）", padding=6)
        self.image_frame.pack(fill="both", expand=True)
        columns = ("index", "name", "footer", "scale", "status")
        self.tree = ttk.Treeview(self.image_frame, columns=columns, show="headings", height=10, selectmode="browse")
        headings = {"index": "#", "name": "文件名", "footer": "裁剪线", "scale": "标尺", "status": "状态"}
        widths = {"index": 36, "name": 170, "footer": 65, "scale": 80, "status": 68}
        for key in columns:
            self.tree.heading(key, text=headings[key])
            self.tree.column(key, width=widths[key], anchor="center" if key != "name" else "w")
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(self.image_frame, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<Double-1>", lambda _event: self.edit_crop_scale())
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self._render_preview())

        list_buttons = ttk.Frame(left)
        list_buttons.pack(fill="x", pady=6, before=self.image_frame)
        ttk.Button(list_buttons, text="上移", command=lambda: self.move_list(-1)).pack(side="left", padx=2)
        ttk.Button(list_buttons, text="下移", command=lambda: self.move_list(1)).pack(side="left", padx=2)
        ttk.Button(list_buttons, text="移除", command=self.remove_selected).pack(side="left", padx=2)
        ttk.Button(list_buttons, text="统一裁剪与标尺", command=self.edit_crop_scale).pack(side="left", padx=2)
        ttk.Button(list_buttons, text="重新融合", command=self.reblend).pack(side="right", padx=2)

        self.advanced_frame = ttk.LabelFrame(left, text="高级手动调整", padding=6)
        controls = [
            ("←", lambda: self.nudge(-12, 0)), ("→", lambda: self.nudge(12, 0)),
            ("↑", lambda: self.nudge(0, -12)), ("↓", lambda: self.nudge(0, 12)),
            ("左转", lambda: self.rotate(-0.25)), ("右转", lambda: self.rotate(0.25)),
            ("缩小", lambda: self.scale_selected(0.995)), ("放大", lambda: self.scale_selected(1.005)),
            ("两点对齐", self.manual_points), ("撤销", self.undo), ("重做", self.redo),
            ("完善当前", self.refine_current), ("完善全部", self.refine_all), ("完善设置", self.edit_refinement_settings),
        ]
        for index, (text, command) in enumerate(controls):
            column = index % 4
            ttk.Button(self.advanced_frame, text=text, command=command, width=8).grid(
                row=index // 4, column=column, padx=2, pady=2, sticky="ew"
            )
        for column in range(4):
            self.advanced_frame.columnconfigure(column, weight=1)
        self.advanced_frame.pack_forget()

        preview_bar = ttk.Frame(right)
        preview_bar.pack(fill="x", pady=(0, 5))
        ttk.Label(preview_bar, text="拼接预览").pack(side="left")
        self.preview_info = ttk.Label(preview_bar, text="尚未生成")
        self.preview_info.pack(side="right")
        self.canvas = tk.Canvas(right, background="#202326", highlightthickness=1, highlightbackground="#6a6f75")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self._render_preview())
        self.canvas.bind("<ButtonPress-1>", self._preview_drag_start)
        self.canvas.bind("<B1-Motion>", self._preview_drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._preview_drag_end)

        status = ttk.Frame(self, padding=(10, 0, 10, 8))
        status.pack(fill="x")
        self.status_var = tk.StringVar(value="请选择扫描电镜图片")
        ttk.Label(status, textvariable=self.status_var).pack(side="left")
        self.progress = ttk.Progressbar(status, maximum=100, length=330)
        self.progress.pack(side="right")

    @staticmethod
    def _row_combo(parent, row: int, label: str, variable: tk.StringVar, values: tuple[str, ...]) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly", width=22)
        combo.grid(row=row, column=1, sticky="ew", pady=3)
        parent.columnconfigure(1, weight=1)

    def _toggle_advanced(self) -> None:
        if self.advanced_var.get():
            self.advanced_frame.pack(fill="x", pady=(0, 6), before=self.image_frame)
        else:
            self.advanced_frame.pack_forget()
        self._render_preview()

    def new_project(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.paths.clear()
        self.result = None
        self.project_file = None
        self.pending_transforms = None
        self.pending_working_paths = None
        self.analysis_overrides.clear()
        self.uniform_crop_confirmed = False
        self.uniform_footer_height_px = 0
        self.uniform_no_footer = False
        self.crop_baseline_index = 0
        self.uniform_scale_info = {}
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.show_scale_var.set(True)
        self.scale_limit_var.set("±10%")
        self.closure_var.set("自动判断闭合")
        self.refine_options = {
            "allow_rigid": True, "allow_uniform_scale": True,
            "allow_nonuniform": False, "allow_perspective": False,
            "scale_limit_percent": 10, "perspective_limit_percent": 5,
        }
        self.ppt_mode_var.set("可编辑组图")
        self._clear_quick_preview()
        self._refresh_tree()
        self._render_preview()
        self.status_var.set("新项目已建立")
        try:
            RECOVERY_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    def select_images(self) -> None:
        paths = filedialog.askopenfilenames(title="选择需要拼接的扫描图片", filetypes=SUPPORTED_IMAGES)
        if not paths:
            return
        existing = {str(Path(path).resolve()).lower() for path in self.paths}
        added = []
        for path in paths:
            key = str(Path(path).resolve()).lower()
            if key not in existing:
                added.append(str(path))
                existing.add(key)
        if not added:
            self.status_var.set("所选图片已经在当前项目中，没有重复添加。")
            return
        was_empty = not self.paths
        self.paths.extend(added)
        self.result = None
        self.pending_transforms = None
        self.pending_working_paths = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._clear_quick_preview()
        if self.uniform_crop_confirmed:
            self._apply_uniform_overrides()
        self._refresh_tree()
        self.status_var.set(f"已追加 {len(added)} 张图片，当前共 {len(self.paths)} 张")
        if was_empty or not self.uniform_crop_confirmed:
            self.after(80, lambda: self.edit_crop_scale(restart_after=False))

    def _refresh_tree(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, path in enumerate(self.paths):
            footer = scale = status = "待分析"
            if self.result and index < len(self.result.analyses):
                analysis = self.result.analyses[index]
                footer = str(analysis.footer_top_px)
                scale = f"{analysis.scale_value:g} {analysis.scale_unit}" if analysis.scale_value else "需确认"
                status = analysis.status
            self.tree.insert("", "end", iid=str(index), values=(index + 1, Path(path).name, footer, scale, status))
        if self.paths:
            self.tree.selection_set("0")

    def _selected_index(self) -> int | None:
        selected = self.tree.selection()
        return int(selected[0]) if selected else None

    def move_list(self, direction: int) -> None:
        index = self._selected_index()
        if index is None:
            return
        target = index + direction
        if not 0 <= target < len(self.paths):
            return
        self.paths[index], self.paths[target] = self.paths[target], self.paths[index]
        if self.crop_baseline_index == index:
            self.crop_baseline_index = target
        elif self.crop_baseline_index == target:
            self.crop_baseline_index = index
        self.result = None
        self._refresh_tree()
        self.tree.selection_set(str(target))

    def remove_selected(self) -> None:
        index = self._selected_index()
        if index is None:
            return
        self.paths.pop(index)
        if index < self.crop_baseline_index:
            self.crop_baseline_index -= 1
        elif index == self.crop_baseline_index:
            self.crop_baseline_index = 0
        self.crop_baseline_index = max(0, min(self.crop_baseline_index, max(0, len(self.paths) - 1)))
        self.result = None
        self._refresh_tree()

    def _uniform_crop_payload(self) -> dict:
        return {
            "confirmed": self.uniform_crop_confirmed,
            "footer_height_px": self.uniform_footer_height_px,
            "no_footer": self.uniform_no_footer,
            **self.uniform_scale_info,
        }

    def _apply_uniform_overrides(self) -> None:
        if not self.uniform_crop_confirmed:
            return
        updated: dict[str, dict] = {}
        for path in self.paths:
            height = open_unchanged(path).shape[0]
            footer_top = height if self.uniform_no_footer else max(1, height - self.uniform_footer_height_px)
            updated[str(Path(path).resolve())] = {
                "uniform_confirmed": True,
                "footer_top_px": int(footer_top),
                **self.uniform_scale_info,
            }
        self.analysis_overrides = updated

    def _validate_uniform_crop_result(self, result) -> str:
        """Verify that the confirmed project crop reached every working image."""
        if not self.uniform_crop_confirmed:
            return ""
        if len(result.analyses) != len(self.paths) or len(result.working_images) != len(self.paths):
            raise StitchError("拼接结果中的图片数量与项目不一致，已停止显示结果。")
        heights: list[int] = []
        for path, analysis, image in zip(self.paths, result.analyses, result.working_images):
            expected = (
                int(analysis.height_px)
                if self.uniform_no_footer else
                max(1, int(analysis.height_px) - self.uniform_footer_height_px)
            )
            actual_analysis = int(analysis.footer_top_px)
            actual_image = int(image.shape[0])
            if actual_analysis != expected or actual_image != expected:
                raise StitchError(
                    f"{Path(path).name} 的统一裁剪没有正确应用："
                    f"应为 {expected} px，分析记录为 {actual_analysis} px，工作图为 {actual_image} px。"
                )
            heights.append(actual_image)
        height_text = str(heights[0]) if len(set(heights)) == 1 else f"{min(heights)}–{max(heights)}"
        return f"统一裁剪已核验：{len(heights)} 张工作图，高度 {height_text} px"

    def edit_crop_scale(self, restart_after: bool = True) -> bool:
        if not self.paths:
            messagebox.showwarning(APP_NAME, "请先选择图片。")
            return False
        if self.crop_dialog_open:
            return False
        index = max(0, min(self.crop_baseline_index, len(self.paths) - 1))
        path = self.paths[index]
        had_result = self.result is not None
        self.crop_dialog_open = True
        try:
            if self.uniform_crop_confirmed:
                source = open_unchanged(path)
                height, width = source.shape[:2]
                analysis = ImageAnalysis(
                    path, width, height,
                    height if self.uniform_no_footer else max(1, height - self.uniform_footer_height_px),
                    scale_value=float(self.uniform_scale_info.get("scale_value", 0.0)),
                    scale_unit=str(self.uniform_scale_info.get("scale_unit", "μm")),
                    scale_bar_px=float(self.uniform_scale_info.get("scale_bar_px", 0.0)),
                    scale_bar_x1_px=float(self.uniform_scale_info.get("scale_bar_x1_px", 0.0)),
                    scale_bar_x2_px=float(self.uniform_scale_info.get("scale_bar_x2_px", 0.0)),
                    scale_bar_y_px=float(self.uniform_scale_info.get("scale_bar_y_px", 0.0)),
                    scale_bar_manual=bool(self.uniform_scale_info.get("scale_bar_manual", False)),
                    status="统一裁剪已确认",
                )
            else:
                self.status_var.set(f"只分析基准图片：{Path(path).name}……")
                self.update_idletasks()
                analysis = self.stitcher.analyzer.analyze(path, run_ocr=True)
            dialog = UnifiedCropScaleDialog(
                self, self.paths, index, analysis, self.stitcher.analyzer,
                self._uniform_crop_payload() if self.uniform_crop_confirmed else None,
            )
            self.wait_window(dialog)
            if not dialog.result:
                self.status_var.set("图片已保留；统一裁剪尚未确认，拼接前会再次提示。")
                return False
            result = dialog.result
            self.uniform_crop_confirmed = True
            self.uniform_footer_height_px = int(result["footer_height_px"])
            self.uniform_no_footer = bool(result["no_footer"])
            self.crop_baseline_index = int(result["baseline_index"])
            self.uniform_scale_info = {
                key: result[key]
                for key in (
                    "scale_value", "scale_unit", "scale_bar_px", "scale_bar_x1_px",
                    "scale_bar_x2_px", "scale_bar_y_px", "scale_bar_manual",
                )
            }
            self._apply_uniform_overrides()
            self.result = None
            self.pending_transforms = None
            self.pending_working_paths = None
            self.undo_stack.clear()
            self.redo_stack.clear()
            self._clear_quick_preview()
            self._refresh_tree()
            message = (
                "已确认本项目无底栏；全部图片保留完整高度。"
                if self.uniform_no_footer else
                f"统一裁剪已确认：全部图片从底部裁掉 {self.uniform_footer_height_px} px。"
            )
            self.status_var.set(message)
            self._write_recovery()
            if had_result and restart_after:
                self.start_stitch()
            return True
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"无法打开统一裁剪窗口：{exc}")
            return False
        finally:
            self.crop_dialog_open = False

    def edit_scale_style(self) -> None:
        dialog = ScaleStyleDialog(self, self.scale_style)
        self.wait_window(dialog)
        if dialog.result:
            self.scale_style = dialog.result
            self._render_preview()
            self._write_recovery()
            self.status_var.set("标尺样式已更新，预览和 PPT 将使用新样式。")

    def edit_refinement_settings(self) -> None:
        self.refine_options["scale_limit_percent"] = int(self.scale_limit_var.get().strip("±%"))
        dialog = RefinementSettingsDialog(self, self.refine_options)
        self.wait_window(dialog)
        if dialog.result:
            self.refine_options = dialog.result
            self.scale_limit_var.set(f"±{dialog.result['scale_limit_percent']}%")
            self._write_recovery()
            self.status_var.set("接缝完善设置已保存；初始自动拼接仍只旋转和平移。")

    def _closed_loop_active(self) -> bool:
        if not self.result or len(self.result.working_images) < 3:
            return False
        if any("按开放曲线处理" in item for item in self.result.warnings):
            return False
        if self.closure_var.get() == "闭合环形":
            return True
        return self.closure_var.get() == "自动判断闭合" and any("闭环" in item for item in self.result.warnings)

    def refine_current(self) -> None:
        if not self.result or len(self.result.working_images) < 2:
            messagebox.showwarning(APP_NAME, "请先生成拼接预览。")
            return
        moving = self._selected_index()
        if moving is None:
            messagebox.showwarning(APP_NAME, "请在图片列表中选择需要完善的图片。")
            return
        count = len(self.result.working_images)
        if moving == 0:
            if not self._closed_loop_active():
                messagebox.showwarning(APP_NAME, "开放拼接请选第 2 张或后面的图片；第 1 张没有上一条接缝。")
                return
            seams = [(count - 1, 0, 1 if count > 2 else None)]
            label = "首尾接缝"
        else:
            seams = [(moving - 1, moving, moving + 1 if moving + 1 < count else None)]
            label = f"图{moving}—图{moving + 1}接缝"
        self._start_refinement(seams, f"完善当前：{label}")

    def refine_all(self) -> None:
        if not self.result or len(self.result.working_images) < 2:
            messagebox.showwarning(APP_NAME, "请先生成拼接预览。")
            return
        count = len(self.result.working_images)
        seams = [(index - 1, index, index + 1 if index + 1 < count else None) for index in range(1, count)]
        if self._closed_loop_active():
            seams.append((count - 1, 0, 1 if count > 2 else None))
        self._start_refinement(seams, "完善全部接缝")

    def _start_refinement(self, seams: list[tuple[int, int, int | None]], label: str) -> None:
        if not self.result:
            return
        self.refine_options["scale_limit_percent"] = int(self.scale_limit_var.get().strip("±%"))
        options = dict(self.refine_options)
        base = self.result
        candidate = StitchResult(
            base.panorama, base.mask, base.analyses, [item.copy() for item in base.transforms],
            base.pair_matches, list(base.order), list(base.warnings), list(base.working_images),
            base.manual_fallback, base.failure_reason,
        )
        self.status_var.set(f"正在{label}……")
        self.progress["value"] = 0

        def task():
            try:
                before, before_mask, _, _, _ = self.stitcher.preview_composite(
                    candidate, candidate.transforms, self.blend_var.get(), max_dimension=1600
                )
                stats = []
                for number, (fixed, moving, next_index) in enumerate(seams, 1):
                    self.events.put(("refine_status", f"{label}：处理第 {number}/{len(seams)} 条接缝", number / (len(seams) + 1)))
                    refined, item_stats = self.stitcher.refine_pair_local(
                        candidate, fixed, moving, next_index, options
                    )
                    candidate.working_images[moving] = refined
                    stats.append((moving, item_stats))
                after, after_mask, shifted, render_scale, full_size = self.stitcher.preview_composite(
                    candidate, candidate.transforms, self.blend_var.get(), max_dimension=1600
                )
                self.events.put((
                    "refine_candidate", candidate, before, after, after_mask, shifted,
                    render_scale, full_size, seams, stats, label,
                ))
            except Exception as exc:
                self.events.put(("error", f"接缝完善失败：{exc}", traceback.format_exc()))

        self._run_worker(task)

    @staticmethod
    def _refinement_crop_box(
        result: StitchResult,
        shifted: list[np.ndarray],
        render_scale: float,
        seam: tuple[int, int, int | None],
        preview_shape: tuple[int, ...],
    ) -> tuple[int, int, int, int]:
        rectangles = []
        for index in seam[:2]:
            height, width = result.working_images[index].shape[:2]
            corners = np.float32([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]])
            transform = np.diag([render_scale, render_scale, 1.0]) @ shifted[index]
            points = cv2.perspectiveTransform(corners, transform).reshape(-1, 2)
            rectangles.append((points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()))
        x1 = max(rectangles[0][0], rectangles[1][0])
        y1 = max(rectangles[0][1], rectangles[1][1])
        x2 = min(rectangles[0][2], rectangles[1][2])
        y2 = min(rectangles[0][3], rectangles[1][3])
        preview_height, preview_width = preview_shape[:2]
        if x2 <= x1 or y2 <= y1:
            return 0, 0, preview_width, preview_height
        padding = max(24, int(max(x2 - x1, y2 - y1) * 0.18))
        return (
            max(0, int(x1) - padding), max(0, int(y1) - padding),
            min(preview_width, int(math.ceil(x2)) + padding),
            min(preview_height, int(math.ceil(y2)) + padding),
        )

    def _clear_quick_preview(self) -> None:
        self.quick_preview_image = None
        self.quick_preview_mask = None
        self.quick_preview_render_scale = 1.0
        self.quick_preview_full_size = None
        self.manual_dirty = False

    def _run_worker(self, function) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo(APP_NAME, "当前任务仍在运行。")
            return
        self.worker = threading.Thread(target=function, daemon=True)
        self.worker.start()

    def start_stitch(self) -> None:
        if not self.paths:
            messagebox.showwarning(APP_NAME, "请先选择图片。")
            return
        if not self.uniform_crop_confirmed and not self.edit_crop_scale(restart_after=False):
            return
        self._apply_uniform_overrides()
        self.progress["value"] = 0

        def task():
            try:
                result = self.stitcher.stitch(
                    self.paths,
                    mode=self.mode_var.get(),
                    blend_mode=self.blend_var.get(),
                    run_ocr=True,
                    progress=lambda stage, fraction, text: self.events.put(("progress", stage, fraction, text)),
                    analysis_overrides=self.analysis_overrides,
                    max_neighbor_scale_difference=int(self.scale_limit_var.get().strip("±%")) / 100.0,
                    closure_mode=self.closure_var.get(),
                )
                if self.pending_transforms and len(self.pending_transforms) == len(result.transforms):
                    result = self.stitcher.recompose(result, self.pending_transforms, self.blend_var.get())
                    self.pending_transforms = None
                if self.pending_working_paths and len(self.pending_working_paths) == len(result.working_images):
                    restored = [open_unchanged(path) for path in self.pending_working_paths]
                    if all(image.shape == current.shape for image, current in zip(restored, result.working_images)):
                        result.working_images = restored
                        result = self.stitcher.recompose(result, result.transforms, self.blend_var.get())
                    self.pending_working_paths = None
                self.events.put(("result", result))
            except StitchCancelled:
                self.events.put(("cancelled",))
            except Exception as exc:
                self.events.put(("error", str(exc), traceback.format_exc()))

        self._run_worker(task)

    def start_manual_workspace(self) -> None:
        if not self.paths:
            messagebox.showwarning(APP_NAME, "请先选择图片。")
            return
        if not self.uniform_crop_confirmed and not self.edit_crop_scale(restart_after=False):
            return
        self._apply_uniform_overrides()
        self.progress["value"] = 0
        self.status_var.set("正在建立手动拼接工作区……")

        def task():
            try:
                result = self.stitcher.manual_workspace(
                    self.paths,
                    run_ocr=True,
                    progress=lambda stage, fraction, text: self.events.put(("progress", stage, fraction, text)),
                    analysis_overrides=self.analysis_overrides,
                )
                self.events.put(("result", result))
            except StitchCancelled:
                self.events.put(("cancelled",))
            except Exception as exc:
                self.events.put(("error", str(exc), traceback.format_exc()))

        self._run_worker(task)

    def cancel(self) -> None:
        self.stitcher.cancel()
        self.status_var.set("正在安全取消……")

    def _poll_events(self) -> None:
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    _, stage, fraction, text = event
                    stage_ranges = {"分析": (0, 25), "匹配": (25, 65), "融合": (65, 100)}
                    start, end = stage_ranges.get(stage, (0, 100))
                    self.progress["value"] = start + (end - start) * fraction
                    self.status_var.set(text)
                elif kind == "result":
                    candidate = event[1]
                    try:
                        crop_summary = self._validate_uniform_crop_result(candidate)
                    except StitchError as exc:
                        self.result = None
                        self.progress["value"] = 0
                        self.status_var.set("拼接已停止：统一裁剪校验失败")
                        messagebox.showerror(APP_NAME, str(exc), parent=self)
                        continue
                    self.result = candidate
                    self._clear_quick_preview()
                    self.undo_stack.clear()
                    self.redo_stack.clear()
                    self.progress["value"] = 100
                    if self.result.manual_fallback:
                        self.advanced_var.set(True)
                        self._toggle_advanced()
                        direct_manual = self.result.failure_reason == "用户选择手动拼接"
                        self.status_var.set(
                            "手动拼接工作区已建立，请选择第 2 张或后面的图片并点击“两点对齐”。"
                            if direct_manual else
                            "自动拼接未成功，已转入手动拼接；请选择图片并使用“两点对齐”。"
                        )
                        if not direct_manual:
                            messagebox.showwarning(
                                APP_NAME,
                                "自动拼接未成功，但所有图片已经显示在手动工作区中。\n\n"
                                f"原因：{self.result.failure_reason}\n\n"
                                "请选择第 2 张或后面的图片，点击“两点对齐”继续。",
                                parent=self,
                            )
                    else:
                        details = [item for item in (crop_summary, *self.result.warnings) if item]
                        self.status_var.set("拼接完成" + ("；" + "；".join(details) if details else ""))
                    self._refresh_tree()
                    self._render_preview()
                    self._write_recovery()
                elif kind == "recomposed":
                    self.result = event[1]
                    self.status_var.set("预览已更新")
                    self._render_preview()
                    self._write_recovery()
                elif kind == "quick_preview":
                    _, generation, panorama, mask, shifted, render_scale, full_size = event
                    if generation == self.preview_generation and self.result:
                        self.result.transforms = shifted
                        self.quick_preview_image = panorama
                        self.quick_preview_mask = mask
                        self.quick_preview_render_scale = render_scale
                        self.quick_preview_full_size = full_size
                        self.status_var.set("手动调整预览已更新；导出时将进行原分辨率融合")
                        self._render_preview()
                        self._write_recovery()
                elif kind == "refine_status":
                    self.status_var.set(event[1])
                    self.progress["value"] = float(event[2]) * 90.0
                elif kind == "refine_candidate":
                    (
                        _, candidate, before, after, after_mask, shifted,
                        render_scale, full_size, seams, stats, label,
                    ) = event
                    crop_box = self._refinement_crop_box(candidate, shifted, render_scale, seams[0], after.shape)
                    dialog = RefinementPreviewDialog(self, before, after, crop_box, stats, label)
                    self.wait_window(dialog)
                    if dialog.result and self.result:
                        modified = sorted({moving for _fixed, moving, _next in seams})
                        self._remember_state(modified)
                        self.result.working_images = candidate.working_images
                        self.result.transforms = [item.copy() for item in shifted]
                        self.quick_preview_image = after
                        self.quick_preview_mask = after_mask
                        self.quick_preview_render_scale = render_scale
                        self.quick_preview_full_size = full_size
                        self.manual_dirty = True
                        self.status_var.set(f"{label}已应用，可用“撤销”恢复。")
                        self._render_preview()
                        self._write_recovery()
                    else:
                        self.status_var.set(f"已放弃{label}，原拼接未改变。")
                    self.progress["value"] = 100
                elif kind == "cancelled":
                    self.status_var.set("处理已取消")
                elif kind == "error":
                    self.status_var.set("处理失败")
                    messagebox.showerror(APP_NAME, event[1])
        except queue.Empty:
            pass
        self.after(80, self._poll_events)

    def _preview_rgb8(self) -> np.ndarray | None:
        if not self.result:
            return None
        image = self.quick_preview_image if self.quick_preview_image is not None else self.result.panorama
        mask = self.quick_preview_mask if self.quick_preview_mask is not None else self.result.mask
        if image.ndim == 2:
            gray = image
            if gray.dtype != np.uint8:
                low, high = np.percentile(gray[mask > 0], (0.3, 99.7)) if np.any(mask) else (0, 1)
                gray = np.clip((gray.astype(np.float32) - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
            rgb = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            rgb = image[:, :, :3]
            if rgb.dtype != np.uint8:
                low, high = np.percentile(rgb[mask > 0], (0.3, 99.7)) if np.any(mask) else (0, 1)
                rgb = np.clip((rgb.astype(np.float32) - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
        # Checkerboard makes transparent boundaries visible in preview.
        h, w = mask.shape
        yy, xx = np.indices((h, w))
        checker = np.where(((xx // 24 + yy // 24) % 2)[..., None] == 0, 55, 78).astype(np.uint8)
        alpha = (mask.astype(np.float32) / 255.0)[..., None]
        return (rgb.astype(np.float32) * alpha + checker * (1 - alpha)).astype(np.uint8)

    def _render_preview(self) -> None:
        self.canvas.delete("all")
        rgb = self._preview_rgb8()
        if rgb is None:
            self.canvas.create_text(
                max(self.canvas.winfo_width() // 2, 200), max(self.canvas.winfo_height() // 2, 150),
                text="选择图片后点击“开始自动拼接”", fill="#d6d9dc", font=("Microsoft YaHei UI", 15)
            )
            self.preview_info.configure(text="尚未生成")
            return
        canvas_width = max(self.canvas.winfo_width() - 24, 100)
        canvas_height = max(self.canvas.winfo_height() - 24, 100)
        h, w = rgb.shape[:2]
        self.preview_scale = min(canvas_width / w, canvas_height / h, 1.0)
        target = cv2.resize(rgb, (max(1, int(w * self.preview_scale)), max(1, int(h * self.preview_scale))), interpolation=cv2.INTER_AREA)
        self.preview_photo = ImageTk.PhotoImage(Image.fromarray(target))
        center_x, center_y = self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2
        self.canvas.create_image(center_x, center_y, image=self.preview_photo, anchor="center")
        self._draw_scale_preview(center_x, center_y, target.shape[1], target.shape[0])
        selected_index = self._selected_index()
        if self.result and (self.advanced_var.get() or selected_index is not None):
            origin_x = center_x - target.shape[1] / 2
            origin_y = center_y - target.shape[0] / 2
            coordinate_scale = self.quick_preview_render_scale if self.quick_preview_image is not None else 1.0
            self.preview_origin = (origin_x, origin_y)
            self.preview_coordinate_factor = max(coordinate_scale * self.preview_scale, 1e-8)
            centers: dict[int, tuple[float, float]] = {}
            colors = ("#00e5ff", "#ff4fd8", "#ffd54f", "#7cff6b", "#ff7a59", "#a78bfa")
            for index, (source, transform) in enumerate(zip(self.result.working_images, self.result.transforms)):
                ih, iw = source.shape[:2]
                corners = cv2.perspectiveTransform(
                    np.float32([[[0, 0]], [[iw, 0]], [[iw, ih]], [[0, ih]]]), transform
                ).reshape(-1, 2)
                display = [
                    (origin_x + x * coordinate_scale * self.preview_scale, origin_y + y * coordinate_scale * self.preview_scale)
                    for x, y in corners
                ]
                flat = [coordinate for point in display for coordinate in point]
                color = colors[index % len(colors)]
                is_selected = index == selected_index
                if self.advanced_var.get() or is_selected:
                    self.canvas.create_polygon(
                        *flat,
                        outline="#FFF200" if is_selected else color,
                        fill="",
                        width=4 if is_selected else 1,
                        dash=() if is_selected else (5, 3),
                    )
                cx = sum(point[0] for point in display) / 4
                cy = sum(point[1] for point in display) / 4
                centers[index] = (cx, cy)
                if self.advanced_var.get() or is_selected:
                    self.canvas.create_text(
                        cx, cy,
                        text=f"已选中：第 {index + 1} 张" if is_selected else str(index + 1),
                        fill="#FFF200" if is_selected else color,
                        font=("Microsoft YaHei UI", 13 if is_selected else 11, "bold"),
                    )
            for match in (sorted(self.result.pair_matches, key=lambda item: item.confidence, reverse=True)[:24] if self.advanced_var.get() else []):
                if match.source not in centers or match.target not in centers:
                    continue
                x1, y1 = centers[match.source]; x2, y2 = centers[match.target]
                color = "#ff5964" if match.confidence < 12 else "#68e09b"
                self.canvas.create_line(x1, y1, x2, y2, fill=color, width=1)
                self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=f"{match.confidence:.0f}", fill=color, font=("Arial", 8))
        full_w, full_h = self.quick_preview_full_size or (w, h)
        suffix = "；快速预览" if self.quick_preview_image is not None else ""
        self.preview_info.configure(text=f"{full_w} × {full_h} px；{len(self.paths)} 张；{len(self.result.pair_matches)} 组重叠{suffix}")

    def _draw_scale_preview(self, center_x: float, center_y: float, width: int, height: int) -> None:
        if not self.result or not self.show_scale_var.get() or not self.result.analyses:
            return
        reference = self.result.analyses[0]
        if reference.scale_value <= 0 or reference.scale_bar_px <= 0:
            return
        coordinate_scale = self.quick_preview_render_scale if self.quick_preview_image is not None else 1.0
        bar_length = max(18.0, reference.scale_bar_px * coordinate_scale * self.preview_scale)
        x2 = center_x + width / 2 - 16
        x1 = max(center_x - width / 2 + 16, x2 - bar_length)
        y = center_y + height / 2 - 16
        style = self.scale_style
        line_width = max(1, int(round(float(style.get("line_width", 2)))))
        if style.get("background_enabled", False):
            text_height = max(24, int(float(style.get("font_size", 16)) * 1.5))
            self.canvas.create_rectangle(
                x1 - 12, y - text_height - 12, x2 + 12, y + 9,
                fill=style.get("background_color", "#000000"), outline="", stipple="gray50",
            )
        if style.get("line_glow", False):
            radius = max(1, min(12, int(round(float(style.get("line_glow_radius", 4))))))
            self.canvas.create_line(
                x1, y, x2, y, fill=style.get("line_glow_color", "#000000"),
                width=line_width + radius * 2,
            )
        self.canvas.create_line(x1, y, x2, y, fill=style.get("line_color", "#FFFFFF"), width=line_width)
        number = str(int(reference.scale_value)) if float(reference.scale_value).is_integer() else f"{reference.scale_value:g}"
        label = f"{number} {reference.scale_unit}"
        font_size = max(8, min(28, int(round(float(style.get("font_size", 16))))))
        font = (style.get("font", "Arial"), font_size, "bold" if style.get("bold", True) else "normal")
        text_x = (x1 + x2) / 2
        text_y = y - font_size - 5
        if style.get("text_glow", True):
            glow_color = style.get("text_glow_color", "#000000")
            radius = max(1, min(5, int(round(float(style.get("text_glow_radius", 4)) / 2))))
            for dx, dy in ((-radius, 0), (radius, 0), (0, -radius), (0, radius)):
                self.canvas.create_text(text_x + dx, text_y + dy, text=label, fill=glow_color, font=font)
        self.canvas.create_text(text_x, text_y, text=label, fill=style.get("color", "#FFFFFF"), font=font)

    def _remember_transform(self) -> None:
        self._remember_state([])

    def _state_snapshot(self, image_indices: list[int] | tuple[int, ...]) -> dict:
        if not self.result:
            return {"transforms": [], "images": {}}
        return {
            "transforms": [item.copy() for item in self.result.transforms],
            "images": {index: self.result.working_images[index].copy() for index in image_indices},
        }

    def _remember_state(self, image_indices: list[int] | tuple[int, ...]) -> None:
        if not self.result:
            return
        self.undo_stack.append(self._state_snapshot(image_indices))
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _restore_state(self, state: dict) -> None:
        if not self.result:
            return
        self.result.transforms = [item.copy() for item in state.get("transforms", [])]
        for index, image in state.get("images", {}).items():
            self.result.working_images[int(index)] = image.copy()
        self._apply_manual_transforms(self.result.transforms)

    def _preview_drag_start(self, event) -> None:
        if not self.result:
            return
        panorama_point = np.array(
            [
                (event.x - self.preview_origin[0]) / self.preview_coordinate_factor,
                (event.y - self.preview_origin[1]) / self.preview_coordinate_factor,
                1.0,
            ]
        )
        hit = None
        for index in reversed(range(len(self.result.transforms))):
            local = np.linalg.inv(self.result.transforms[index]) @ panorama_point
            if abs(local[2]) < 1e-9:
                continue
            lx, ly = local[0] / local[2], local[1] / local[2]
            height, width = self.result.working_images[index].shape[:2]
            if 0 <= lx < width and 0 <= ly < height:
                hit = index
                break
        if hit is not None:
            self.tree.selection_set(str(hit))
            self.tree.see(str(hit))
        if self._selected_index() is None:
            return
        self._remember_transform()
        self.drag_start = (event.x, event.y)
        self.drag_transforms = [item.copy() for item in self.result.transforms]
        self.canvas.configure(cursor="fleur")

    def _preview_drag_move(self, event) -> None:
        if not self.result or not self.drag_start or not self.drag_transforms:
            return
        index = self._selected_index()
        if index is None:
            return
        coordinate_scale = self.quick_preview_render_scale if self.quick_preview_image is not None else 1.0
        display_factor = max(self.preview_scale * coordinate_scale, 1e-8)
        dx = (event.x - self.drag_start[0]) / display_factor
        dy = (event.y - self.drag_start[1]) / display_factor
        transforms = [item.copy() for item in self.drag_transforms]
        transforms[index] = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=float) @ transforms[index]
        self.result.transforms = transforms
        self.manual_dirty = True
        self._render_preview()

    def _preview_drag_end(self, _event) -> None:
        self.canvas.configure(cursor="")
        if not self.result or not self.drag_start:
            return
        self.drag_start = None
        self.drag_transforms = None
        self.preview_generation += 1
        generation = self.preview_generation
        self.status_var.set("正在更新快速预览……")
        self.after(20, lambda: self._start_quick_preview(generation))

    def _manual_delta(self, matrix: np.ndarray) -> None:
        if not self.result:
            return
        index = self._selected_index()
        if index is None or index >= len(self.result.transforms):
            return
        self._remember_transform()
        transforms = [item.copy() for item in self.result.transforms]
        transforms[index] = matrix @ transforms[index]
        self._apply_manual_transforms(transforms)

    def nudge(self, dx: float, dy: float) -> None:
        self._manual_delta(np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]))

    def _center_of_selected(self) -> tuple[float, float] | None:
        if not self.result:
            return None
        index = self._selected_index()
        if index is None:
            return None
        image = self.result.working_images[index]
        h, w = image.shape[:2]
        center = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), self.result.transforms[index])[0, 0]
        return float(center[0]), float(center[1])

    def rotate(self, degrees: float) -> None:
        center = self._center_of_selected()
        if center is None:
            return
        cx, cy = center
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        matrix = np.array([[c, -s, cx - c * cx + s * cy], [s, c, cy - s * cx - c * cy], [0, 0, 1]], dtype=float)
        self._manual_delta(matrix)

    def scale_selected(self, factor: float) -> None:
        center = self._center_of_selected()
        if center is None:
            return
        cx, cy = center
        matrix = np.array([[factor, 0, cx * (1 - factor)], [0, factor, cy * (1 - factor)], [0, 0, 1]], dtype=float)
        self._manual_delta(matrix)

    def manual_points(self) -> None:
        if not self.result:
            return
        moving = self._selected_index()
        if moving is None:
            return
        if moving == 0:
            messagebox.showwarning(APP_NAME, "请选择第 2 张或后面的图片；它将与列表中的上一张图片对齐。")
            return
        reference = moving - 1
        dialog = ManualPointsDialog(
            self,
            self.result.working_images[reference],
            self.result.working_images[moving],
            Path(self.paths[reference]).name,
            Path(self.paths[moving]).name,
        )
        self.wait_window(dialog)
        if not dialog.result:
            return
        points_a, points_b = dialog.result
        target = np.asarray(points_a, dtype=float)
        source = np.asarray(points_b, dtype=float)
        source_vector = source[1] - source[0]
        target_vector = target[1] - target[0]
        source_length = float(np.linalg.norm(source_vector))
        target_length = float(np.linalg.norm(target_vector))
        if source_length < 2 or target_length < 2:
            messagebox.showerror(APP_NAME, "两个点距离太近，无法稳定确定方向，请重新标记。")
            return
        source_angle = math.atan2(source_vector[1], source_vector[0])
        target_angle = math.atan2(target_vector[1], target_vector[0])
        angle = target_angle - source_angle
        cosine, sine = math.cos(angle), math.sin(angle)
        linear = np.array([[cosine, -sine], [sine, cosine]], dtype=float)
        translation = target[0] - linear @ source[0]
        local = np.array(
            [[linear[0, 0], linear[0, 1], translation[0]],
             [linear[1, 0], linear[1, 1], translation[1]],
             [0.0, 0.0, 1.0]],
            dtype=float,
        )
        self._remember_transform()
        transforms = [item.copy() for item in self.result.transforms]
        transforms[moving] = transforms[reference] @ local
        self._apply_manual_transforms(transforms)
        self.status_var.set(
            f"已让 A↔A1 重合，并使 A→B 与 A1→B1 方向一致；未缩放第 {moving + 1} 张，可撤销。"
        )

    def _recompose_async(self, transforms: list[np.ndarray] | None = None) -> None:
        self._apply_manual_transforms(transforms or ([item.copy() for item in self.result.transforms] if self.result else []))

    def _apply_manual_transforms(self, transforms: list[np.ndarray]) -> None:
        if not self.result:
            return
        self.result.transforms = [item.copy() for item in transforms]
        self.manual_dirty = True
        self.preview_generation += 1
        generation = self.preview_generation
        self.status_var.set("正在更新快速预览……")
        # The yellow selection outline moves immediately, even before the
        # downsampled blend finishes.
        self._render_preview()
        self.after(70, lambda: self._start_quick_preview(generation))

    def _start_quick_preview(self, generation: int) -> None:
        if generation != self.preview_generation or not self.result:
            return
        if self.worker and self.worker.is_alive():
            self.after(100, lambda: self._start_quick_preview(generation))
            return
        base = self.result
        transforms = [item.copy() for item in base.transforms]

        def task():
            try:
                panorama, mask, shifted, render_scale, full_size = self.stitcher.preview_composite(
                    base, transforms, self.blend_var.get(), max_dimension=1800
                )
                self.events.put(("quick_preview", generation, panorama, mask, shifted, render_scale, full_size))
            except Exception as exc:
                self.events.put(("error", str(exc), traceback.format_exc()))

        self._run_worker(task)

    def reblend(self) -> None:
        if self.result:
            self._recompose_async()

    def undo(self) -> None:
        if not self.result or not self.undo_stack:
            return
        state = self.undo_stack.pop()
        self.redo_stack.append(self._state_snapshot(list(state.get("images", {}))))
        self._restore_state(state)
        self.status_var.set("已撤销上一步操作。")

    def redo(self) -> None:
        if not self.result or not self.redo_stack:
            return
        state = self.redo_stack.pop()
        self.undo_stack.append(self._state_snapshot(list(state.get("images", {}))))
        self._restore_state(state)
        self.status_var.set("已重做上一步操作。")

    def _ensure_full_result(self) -> None:
        if not self.result or not self.manual_dirty:
            return
        self.status_var.set("正在按原分辨率生成最终结果……")
        self.progress["value"] = 70
        self.update_idletasks()
        self.result = self.stitcher.recompose(
            self.result,
            [item.copy() for item in self.result.transforms],
            self.blend_var.get(),
            progress=lambda stage, fraction, text: (
                self.progress.configure(value=70 + fraction * 30),
                self.status_var.set(text),
                self.update_idletasks(),
            ),
        )
        self._clear_quick_preview()
        self.progress["value"] = 100
        self._render_preview()

    def _project_data(self) -> ProjectData:
        result = self.result
        return ProjectData(
            name=self.project_file.parent.name if self.project_file else "未命名项目",
            image_paths=list(self.paths),
            uniform_crop_confirmed=self.uniform_crop_confirmed,
            uniform_footer_height_px=self.uniform_footer_height_px,
            uniform_no_footer=self.uniform_no_footer,
            crop_baseline_index=self.crop_baseline_index,
            uniform_scale_info=dict(self.uniform_scale_info),
            mode=self.mode_var.get(),
            closure_mode=self.closure_var.get(),
            blend_mode=self.blend_var.get(),
            auto_crop_edges=self.auto_crop_var.get(),
            export_format=self.export_format_var.get(),
            show_scale=self.show_scale_var.get(),
            scale_limit_percent=int(self.scale_limit_var.get().strip("±%")),
            refine_options={
                **self.refine_options,
                "scale_limit_percent": int(self.scale_limit_var.get().strip("±%")),
            },
            ppt_insert_mode=self.ppt_mode_var.get(),
            scale_style=dict(self.scale_style),
            analyses=[item.to_dict() for item in result.analyses] if result else [],
            transforms=[item.tolist() for item in result.transforms] if result else [],
            order=list(result.order) if result else [],
            diagnostics={
                "warnings": list(result.warnings) if result else [],
                "matches": [
                    {"source": item.source, "target": item.target, "matches": item.matches, "inliers": item.inliers, "confidence": item.confidence}
                    for item in result.pair_matches
                ] if result else [],
            },
        )

    def _write_recovery(self) -> None:
        if not self.paths:
            return
        try:
            RECOVERY_DIR.mkdir(parents=True, exist_ok=True)
            data = self._project_data()
            payload = {**data.__dict__, "saved_project": str(self.project_file or "")}
            temporary = RECOVERY_FILE.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(RECOVERY_FILE)
        except Exception:
            pass

    def _check_recovery(self) -> None:
        if self.paths or not RECOVERY_FILE.exists():
            return
        try:
            payload = json.loads(RECOVERY_FILE.read_text(encoding="utf-8"))
            paths = [str(Path(item)) for item in payload.get("image_paths", []) if Path(item).exists()]
            if not paths:
                return
            if not messagebox.askyesno(APP_NAME, f"检测到未完成的自动恢复记录（{len(paths)} 张图片），是否恢复？"):
                return
            self.paths = paths
            self.uniform_crop_confirmed = bool(payload.get("uniform_crop_confirmed", False))
            self.uniform_footer_height_px = int(payload.get("uniform_footer_height_px", 0))
            self.uniform_no_footer = bool(payload.get("uniform_no_footer", False))
            self.crop_baseline_index = int(payload.get("crop_baseline_index", 0))
            self.uniform_scale_info = dict(payload.get("uniform_scale_info", {}))
            self.mode_var.set(payload.get("mode", "自动"))
            self.closure_var.set(payload.get("closure_mode", "自动判断闭合"))
            self.blend_var.set(payload.get("blend_mode", "标准融合"))
            self.auto_crop_var.set(bool(payload.get("auto_crop_edges", False)))
            self.export_format_var.set(payload.get("export_format", "TIFF"))
            self.show_scale_var.set(bool(payload.get("show_scale", True)))
            self.scale_limit_var.set(f"±{int(payload.get('scale_limit_percent', 10))}%")
            self.refine_options = {
                **self.refine_options,
                **payload.get("refine_options", {}),
                "scale_limit_percent": int(payload.get("scale_limit_percent", 10)),
            }
            self.ppt_mode_var.set(payload.get("ppt_insert_mode", "可编辑组图"))
            self.scale_style = {**DEFAULT_SCALE_STYLE, **payload.get("scale_style", {})}
            transforms = payload.get("transforms", [])
            self.pending_transforms = [np.asarray(item, dtype=float) for item in transforms] if transforms else None
            working_paths = [str(Path(item)) for item in payload.get("working_image_paths", []) if Path(item).exists()]
            self.pending_working_paths = working_paths or None
            analyses = payload.get("analyses", [])
            self.analysis_overrides = {
                path: {
                    "footer_top_px": item.get("footer_top_px", 0),
                    "scale_value": item.get("scale_value", 0.0),
                    "scale_unit": item.get("scale_unit", "μm"),
                    "scale_bar_px": item.get("scale_bar_px", 0.0),
                    "scale_bar_x1_px": item.get("scale_bar_x1_px", 0.0),
                    "scale_bar_x2_px": item.get("scale_bar_x2_px", 0.0),
                    "scale_bar_y_px": item.get("scale_bar_y_px", 0.0),
                    "scale_bar_manual": item.get("scale_bar_manual", False),
                }
                for path, item in zip(paths, analyses)
            }
            if self.uniform_crop_confirmed:
                self._apply_uniform_overrides()
            self._refresh_tree()
            self.start_stitch()
        except Exception:
            pass

    def save_project(self) -> None:
        if not self.paths:
            messagebox.showwarning(APP_NAME, "当前项目没有图片。")
            return
        if self.project_file is None:
            parent = filedialog.askdirectory(title="选择项目保存位置")
            if not parent:
                return
            name = simpledialog.askstring(APP_NAME, "项目名称：", initialvalue="拼接项目", parent=self)
            if not name:
                return
            project_dir = Path(parent) / name
            self.project_file = project_dir / f"{name}.stitchproj.json"
        try:
            data = self._project_data()
            if self.result:
                working_dir = self.project_file.parent / "working"
                working_dir.mkdir(parents=True, exist_ok=True)
                working_paths = []
                for index, image in enumerate(self.result.working_images):
                    working_path = working_dir / f"{index + 1:03d}_working.tif"
                    save_image(working_path, image)
                    working_paths.append(str(working_path))
                data.working_image_paths = working_paths
            self.project_file = save_project(self.project_file, data, copy_images=True)
            loaded = load_project(self.project_file)
            self.paths = loaded.image_paths
            self._apply_uniform_overrides()
            self._refresh_tree()
            self.status_var.set(f"项目已保存：{self.project_file}")
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"保存项目失败：{exc}")

    def open_project(self) -> None:
        path = filedialog.askopenfilename(title="打开拼图项目", filetypes=[("拼图项目", "*.stitchproj.json"), ("JSON", "*.json")])
        if not path:
            return
        try:
            data = load_project(path)
            self.project_file = Path(path)
            self.paths = data.image_paths
            self.uniform_crop_confirmed = bool(data.uniform_crop_confirmed)
            self.uniform_footer_height_px = int(data.uniform_footer_height_px)
            self.uniform_no_footer = bool(data.uniform_no_footer)
            self.crop_baseline_index = int(data.crop_baseline_index)
            self.uniform_scale_info = dict(data.uniform_scale_info)
            self.mode_var.set(data.mode)
            self.closure_var.set(data.closure_mode)
            self.blend_var.set(data.blend_mode)
            self.auto_crop_var.set(data.auto_crop_edges)
            self.export_format_var.set(data.export_format)
            self.show_scale_var.set(data.show_scale)
            self.scale_limit_var.set(f"±{int(data.scale_limit_percent)}%")
            self.refine_options = {
                **self.refine_options,
                **data.refine_options,
                "scale_limit_percent": int(data.scale_limit_percent),
            }
            self.ppt_mode_var.set(data.ppt_insert_mode)
            self.scale_style = {**DEFAULT_SCALE_STYLE, **data.scale_style}
            self.pending_transforms = [np.asarray(item, dtype=float) for item in data.transforms] if data.transforms else None
            self.pending_working_paths = data.working_image_paths or None
            self.analysis_overrides = {
                path: {
                    "footer_top_px": item.get("footer_top_px", 0),
                    "scale_value": item.get("scale_value", 0.0),
                    "scale_unit": item.get("scale_unit", "μm"),
                    "scale_bar_px": item.get("scale_bar_px", 0.0),
                    "scale_bar_x1_px": item.get("scale_bar_x1_px", 0.0),
                    "scale_bar_x2_px": item.get("scale_bar_x2_px", 0.0),
                    "scale_bar_y_px": item.get("scale_bar_y_px", 0.0),
                    "scale_bar_manual": item.get("scale_bar_manual", False),
                }
                for path, item in zip(self.paths, data.analyses)
            }
            if self.uniform_crop_confirmed:
                self._apply_uniform_overrides()
            self.result = None
            self._refresh_tree()
            self.status_var.set("项目已打开，正在恢复拼接结果……")
            self.start_stitch()
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"打开项目失败：{exc}")

    def _cropped_result(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.result:
            raise StitchError("尚未生成拼接结果")
        image, mask = self.result.panorama, self.result.mask
        if self.auto_crop_var.get() and np.any(mask):
            x, y, w, h = cv2.boundingRect((mask > 0).astype(np.uint8))
            return image[y : y + h, x : x + w], mask[y : y + h, x : x + w]
        return image, mask

    def export_image(self) -> None:
        if not self.result:
            messagebox.showwarning(APP_NAME, "请先完成拼接。")
            return
        fmt = self.export_format_var.get()
        extension = {"TIFF": ".tif", "PNG": ".png", "JPG": ".jpg"}[fmt]
        initial = "拼接结果" + extension
        if self.project_file:
            output_dir = self.project_file.parent / "outputs"
            output_dir.mkdir(exist_ok=True)
        else:
            output_dir = Path.home() / "Desktop"
        path = filedialog.asksaveasfilename(title="导出原分辨率拼接图", initialdir=output_dir, initialfile=initial, defaultextension=extension)
        if not path:
            return
        try:
            self._ensure_full_result()
            image, mask = self._cropped_result()
            if extension == ".jpg" and np.any(mask == 0):
                if image.ndim == 2:
                    image = image.copy(); image[mask == 0] = np.iinfo(image.dtype).max
                else:
                    image = image.copy(); image[mask == 0] = np.iinfo(image.dtype).max
                mask = None
            save_image(path, image, mask)
            self.status_var.set(f"已导出：{path}")
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"导出失败：{exc}")

    def insert_office(self) -> None:
        if not self.result:
            messagebox.showwarning(APP_NAME, "请先完成拼接。")
            return
        try:
            self._ensure_full_result()
            image, mask = self._cropped_result()
            cache_dir = (self.project_file.parent if self.project_file else Path.cwd()) / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            reference = self.result.analyses[0]
            insert_arguments: dict = {
                "image_width_px": image.shape[1],
                "image_height_px": image.shape[0],
                "scale_value": reference.scale_value,
                "scale_unit": reference.scale_unit,
                "scale_bar_px": reference.scale_bar_px,
                "preferred_host": self.host_var.get(),
                "scale_style": self.scale_style,
                "show_scale": self.show_scale_var.get(),
            }
            if self.ppt_mode_var.get() == "可编辑组图":
                rendered_layers, full_size = self.stitcher.editable_layers(self.result, self.blend_var.get())
                if self.auto_crop_var.get() and np.any(self.result.mask):
                    crop_x, crop_y, crop_width, crop_height = cv2.boundingRect((self.result.mask > 0).astype(np.uint8))
                else:
                    crop_x, crop_y = 0, 0
                    crop_width, crop_height = full_size
                layer_dir = cache_dir / "ppt-editable-layers"
                layer_dir.mkdir(parents=True, exist_ok=True)
                layer_specs = []
                for layer_index, (rgba, (x, y, width, height)) in enumerate(rendered_layers, 1):
                    left, top = max(x, crop_x), max(y, crop_y)
                    right, bottom = min(x + width, crop_x + crop_width), min(y + height, crop_y + crop_height)
                    if right <= left or bottom <= top:
                        continue
                    cropped_layer = rgba[top - y : bottom - y, left - x : right - x]
                    layer_path = layer_dir / f"layer-{layer_index:03d}.png"
                    Image.fromarray(cropped_layer, mode="RGBA").save(layer_path)
                    layer_specs.append((layer_path, (left - crop_x, top - crop_y, right - left, bottom - top)))
                insert_arguments["image_width_px"] = crop_width
                insert_arguments["image_height_px"] = crop_height

                def perform_insert(create_new: bool):
                    return insert_stitched_layers(layer_specs, create_new=create_new, **insert_arguments)
            else:
                cache_path = cache_dir / "ppt-stitch-result.png"
                preview = image
                if preview.dtype != np.uint8:
                    valid = preview[mask > 0]
                    low, high = np.percentile(valid, (0.3, 99.7)) if valid.size else (0, 1)
                    preview = np.clip((preview.astype(np.float32) - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)
                save_image(cache_path, preview, mask)

                def perform_insert(create_new: bool):
                    return insert_stitched_image(cache_path, create_new=create_new, **insert_arguments)
            try:
                result = perform_insert(False)
            except OfficeError:
                if not messagebox.askyesno(APP_NAME, "未检测到已打开的 WPS/PowerPoint。是否自动新建 PPT？"):
                    return
                result = perform_insert(True)
            detail = f"，{result.get('layer_count', 1)} 个图片图层" if self.ppt_mode_var.get() == "可编辑组图" else ""
            self.status_var.set(f"已插入 {result['host_name']}，对象组：{result['group_name']}{detail}")
        except Exception as exc:
            messagebox.showerror(APP_NAME, f"插入 PPT 失败：{exc}")


def main() -> None:
    if "--sample-smoke" in sys.argv:
        index = sys.argv.index("--sample-smoke")
        folder = Path(sys.argv[index + 1])
        output = Path(sys.argv[index + 2])
        paths = sorted([*folder.glob("*.tif"), *folder.glob("*.tiff"), *folder.glob("*.png"), *folder.glob("*.jpg")])
        stitcher = ImageStitcher(preview_max_dimension=900)
        baseline = stitcher.analyzer.analyze(paths[0], run_ocr=False)
        footer_height = max(0, baseline.height_px - baseline.footer_top_px)
        overrides = {
            str(path): {
                "uniform_confirmed": True,
                "footer_top_px": open_unchanged(path).shape[0] - footer_height,
                "scale_value": baseline.scale_value,
                "scale_unit": baseline.scale_unit,
                "scale_bar_px": baseline.scale_bar_px,
            }
            for path in paths
        }
        result = stitcher.stitch(paths, mode="线性", run_ocr=False, analysis_overrides=overrides)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps({
                "ok": True, "count": len(paths), "shape": list(result.panorama.shape),
                "order": result.order, "uniform_footer_height_px": footer_height,
                "footer_tops": [item.footer_top_px for item in result.analyses],
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        return
    app = StitchApp()
    if "--smoke-test" in sys.argv:
        app.update()
        output = Path(sys.argv[sys.argv.index("--smoke-test") + 1]) if len(sys.argv) > sys.argv.index("--smoke-test") + 1 else Path.cwd() / "smoke.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"ok": True, "title": app.title()}, ensure_ascii=False), encoding="utf-8")
        app.destroy()
        return
    app.mainloop()


if __name__ == "__main__":
    main()
