from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import pythoncom
import win32com.client


MSO_FALSE = 0
MSO_TRUE = -1
MSO_TEXT_ORIENTATION_HORIZONTAL = 1
PP_LAYOUT_BLANK = 12
PP_ALIGN_CENTER = 2
MSO_SHAPE_RECTANGLE = 1
PT_PER_CM = 72.0 / 2.54


class OfficeError(RuntimeError):
    pass


def _office_rgb(hex_color: str) -> int:
    value = hex_color.strip().lstrip("#")
    red, green, blue = int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
    return red | (green << 8) | (blue << 16)


def _set_glow(shape, enabled: bool, color: str, radius: float, transparency: float, gradient: bool) -> None:
    if not enabled:
        return
    try:
        shape.Glow.Color.RGB = _office_rgb(color)
        shape.Glow.Radius = float(radius) if gradient else max(1.0, float(radius) * 0.35)
        shape.Glow.Transparency = max(0.0, min(1.0, float(transparency) / 100.0))
    except Exception:
        return


def _set_text_glow(shape, enabled: bool, color: str, radius: float, transparency: float, gradient: bool) -> None:
    if not enabled:
        return
    try:
        glow = shape.TextFrame2.TextRange.Font.Glow
        glow.Color.RGB = _office_rgb(color)
        glow.Radius = float(radius) if gradient else max(1.0, float(radius) * 0.35)
        glow.Transparency = max(0.0, min(1.0, float(transparency) / 100.0))
    except Exception:
        pass
    _set_glow(shape, enabled, color, radius, transparency, gradient)


def _window_pid(hwnd: int) -> int | None:
    try:
        process_id = ctypes.c_ulong()
        ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(process_id))
        return int(process_id.value) or None
    except Exception:
        return None


def _foreground_pid() -> int | None:
    try:
        return _window_pid(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return None


def get_presentation(preferred_host: str = "自动", create_new: bool = False):
    pythoncom.CoInitialize()
    hosts = [("KWPP.Application", "WPS 演示"), ("PowerPoint.Application", "Microsoft PowerPoint")]
    if preferred_host != "自动":
        hosts.sort(key=lambda item: item[1] != preferred_host)
    candidates = []
    for prog_id, name in hosts:
        try:
            app = win32com.client.GetActiveObject(prog_id)
            presentation = app.ActivePresentation
            if presentation is None:
                continue
            try:
                slide = app.ActiveWindow.View.Slide
            except Exception:
                slide = presentation.Slides.Item(presentation.Slides.Count)
            candidates.append((app, presentation, slide, name, _window_pid(app.ActiveWindow.HWND)))
        except Exception:
            continue
    if candidates:
        foreground = _foreground_pid()
        for candidate in candidates:
            if foreground and candidate[4] == foreground:
                return candidate[:4]
        return candidates[0][:4]
    if not create_new:
        raise OfficeError("未检测到已打开演示文稿的 WPS 或 Microsoft PowerPoint。")
    errors = []
    for prog_id, name in hosts:
        try:
            app = win32com.client.Dispatch(prog_id)
            app.Visible = True
            presentation = app.Presentations.Add()
            slide = presentation.Slides.Add(1, PP_LAYOUT_BLANK)
            return app, presentation, slide, name
        except Exception as exc:
            errors.append(str(exc))
    raise OfficeError("无法自动新建 PPT：" + "；".join(errors[-2:]))


def insert_stitched_image(
    image_path: str | Path,
    image_width_px: int,
    image_height_px: int,
    scale_value: float,
    scale_unit: str,
    scale_bar_px: float,
    preferred_host: str = "自动",
    create_new: bool = False,
    scale_style: dict[str, Any] | None = None,
    show_scale: bool = True,
) -> dict[str, Any]:
    _, presentation, slide, host_name = get_presentation(preferred_host, create_new)
    style = {
        "font": "Arial",
        "font_size": 16,
        "color": "#FFFFFF",
        "line_color": "#FFFFFF",
        "line_width": 2.0,
        "right_margin_cm": 0.45,
        "bottom_margin_cm": 0.4,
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
        **(scale_style or {}),
    }
    slide_width = float(presentation.PageSetup.SlideWidth)
    slide_height = float(presentation.PageSetup.SlideHeight)
    margin = min(slide_width, slide_height) * 0.035
    available_width = slide_width - 2 * margin
    available_height = slide_height - 2 * margin
    ratio = image_width_px / max(image_height_px, 1)
    if available_width / available_height >= ratio:
        picture_height = available_height
        picture_width = picture_height * ratio
    else:
        picture_width = available_width
        picture_height = picture_width / ratio
    left = (slide_width - picture_width) / 2
    top = (slide_height - picture_height) / 2
    picture = slide.Shapes.AddPicture(
        str(Path(image_path).resolve()), MSO_FALSE, MSO_TRUE, left, top, picture_width, picture_height
    )
    picture.Name = "StitchTool_Panorama"
    names = [picture.Name]
    if show_scale and scale_value > 0 and scale_bar_px > 0:
        bar_length = picture_width * scale_bar_px / max(image_width_px, 1)
        right_margin = float(style["right_margin_cm"]) * PT_PER_CM
        bottom_margin = float(style["bottom_margin_cm"]) * PT_PER_CM
        background_enabled = bool(style.get("background_enabled", False))
        if background_enabled:
            background_width = max(bar_length + 0.5 * PT_PER_CM, float(style["font_size"]) * 5.5)
            background_height = max(0.85 * PT_PER_CM, float(style["font_size"]) * 2.6)
            background_left = left + picture_width - right_margin - background_width
            background_top = top + picture_height - bottom_margin - background_height
            background = slide.Shapes.AddShape(
                MSO_SHAPE_RECTANGLE, background_left, background_top, background_width, background_height
            )
            background.Name = "StitchTool_ScaleBackground"
            background.Fill.Visible = MSO_TRUE
            background.Fill.ForeColor.RGB = _office_rgb(style["background_color"])
            background.Fill.Transparency = max(0.0, min(1.0, float(style["background_transparency"]) / 100.0))
            background.Line.Visible = MSO_FALSE
            names.append(background.Name)
            x1 = background_left + (background_width - bar_length) / 2
            x2 = x1 + bar_length
            y = background_top + background_height * 0.76
        else:
            x2 = left + picture_width - right_margin
            x1 = x2 - bar_length
            y = top + picture_height - bottom_margin
        line = slide.Shapes.AddLine(x1, y, x2, y)
        line.Name = "StitchTool_ScaleLine"
        line.Line.ForeColor.RGB = _office_rgb(style["line_color"])
        line.Line.Weight = float(style["line_width"])
        _set_glow(
            line, bool(style.get("line_glow", False)), style.get("line_glow_color", style["line_color"]),
            float(style.get("line_glow_radius", 4)), float(style.get("line_glow_transparency", 15)),
            bool(style.get("line_glow_gradient", True)),
        )
        names.append(line.Name)
        text_height = max(float(style["font_size"]) * 1.8, 0.45 * PT_PER_CM)
        text_width = max(bar_length + 0.4 * PT_PER_CM, float(style["font_size"]) * 5.2)
        text = slide.Shapes.AddTextbox(
            MSO_TEXT_ORIENTATION_HORIZONTAL,
            (x1 + x2 - text_width) / 2,
            y - text_height - float(style["text_gap_cm"]) * PT_PER_CM,
            text_width,
            text_height,
        )
        text.Name = "StitchTool_ScaleText"
        text.Fill.Visible = MSO_FALSE
        text.Line.Visible = MSO_FALSE
        frame = text.TextFrame
        frame.MarginLeft = frame.MarginRight = frame.MarginTop = frame.MarginBottom = 0
        number = str(int(scale_value)) if float(scale_value).is_integer() else f"{scale_value:g}"
        frame.TextRange.Text = f"{number} {scale_unit}"
        frame.TextRange.ParagraphFormat.Alignment = PP_ALIGN_CENTER
        frame.TextRange.Font.Name = style["font"]
        frame.TextRange.Font.Size = float(style["font_size"])
        frame.TextRange.Font.Bold = MSO_TRUE if style.get("bold", True) else MSO_FALSE
        frame.TextRange.Font.Color.RGB = _office_rgb(style["color"])
        _set_text_glow(
            text, bool(style.get("text_glow", True)), style.get("text_glow_color", style["color"]),
            float(style.get("text_glow_radius", 4)), float(style.get("text_glow_transparency", 0)),
            bool(style.get("text_glow_gradient", True)),
        )
        names.append(text.Name)
    group = slide.Shapes.Range(tuple(names)).Group() if len(names) > 1 else picture
    group.Name = "StitchTool_Result"
    group.Select()
    return {"host_name": host_name, "group_name": group.Name, "created_new": create_new}


def insert_stitched_layers(
    layers: list[tuple[str | Path, tuple[int, int, int, int]]],
    image_width_px: int,
    image_height_px: int,
    scale_value: float,
    scale_unit: str,
    scale_bar_px: float,
    preferred_host: str = "自动",
    create_new: bool = False,
    scale_style: dict[str, Any] | None = None,
    show_scale: bool = True,
) -> dict[str, Any]:
    """Insert independently editable, pre-warped transparent image layers."""
    if not layers:
        raise OfficeError("没有可插入的组图图层。")
    _, presentation, slide, host_name = get_presentation(preferred_host, create_new)
    style = {
        "font": "Arial", "font_size": 16, "color": "#FFFFFF", "line_color": "#FFFFFF",
        "line_width": 2.0, "right_margin_cm": 0.45, "bottom_margin_cm": 0.4,
        "text_gap_cm": 0.05, "background_enabled": False, "background_color": "#000000",
        "background_transparency": 35.0, "bold": True,
        "line_glow": False, "line_glow_color": "#000000", "line_glow_radius": 4.0,
        "line_glow_transparency": 15.0, "line_glow_gradient": True,
        "text_glow": True, "text_glow_color": "#000000", "text_glow_radius": 4.0,
        "text_glow_transparency": 0.0, "text_glow_gradient": True,
        **(scale_style or {}),
    }
    slide_width = float(presentation.PageSetup.SlideWidth)
    slide_height = float(presentation.PageSetup.SlideHeight)
    margin = min(slide_width, slide_height) * 0.035
    available_width, available_height = slide_width - 2 * margin, slide_height - 2 * margin
    ratio = image_width_px / max(image_height_px, 1)
    if available_width / available_height >= ratio:
        picture_height, picture_width = available_height, available_height * ratio
    else:
        picture_width, picture_height = available_width, available_width / ratio
    left, top = (slide_width - picture_width) / 2, (slide_height - picture_height) / 2
    x_factor, y_factor = picture_width / max(image_width_px, 1), picture_height / max(image_height_px, 1)
    names: list[str] = []
    for index, (path, (x, y, width, height)) in enumerate(layers, 1):
        picture = slide.Shapes.AddPicture(
            str(Path(path).resolve()), MSO_FALSE, MSO_TRUE,
            left + x * x_factor, top + y * y_factor, width * x_factor, height * y_factor,
        )
        picture.Name = f"StitchTool_Layer_{index:03d}"
        names.append(picture.Name)
    if show_scale and scale_value > 0 and scale_bar_px > 0:
        bar_length = picture_width * scale_bar_px / max(image_width_px, 1)
        right_margin = float(style["right_margin_cm"]) * PT_PER_CM
        bottom_margin = float(style["bottom_margin_cm"]) * PT_PER_CM
        if bool(style.get("background_enabled", False)):
            background_width = max(bar_length + 0.5 * PT_PER_CM, float(style["font_size"]) * 5.5)
            background_height = max(0.85 * PT_PER_CM, float(style["font_size"]) * 2.6)
            background_left = left + picture_width - right_margin - background_width
            background_top = top + picture_height - bottom_margin - background_height
            background = slide.Shapes.AddShape(
                MSO_SHAPE_RECTANGLE, background_left, background_top, background_width, background_height
            )
            background.Name = "StitchTool_ScaleBackground"
            background.Fill.Visible = MSO_TRUE
            background.Fill.ForeColor.RGB = _office_rgb(style["background_color"])
            background.Fill.Transparency = max(0.0, min(1.0, float(style["background_transparency"]) / 100.0))
            background.Line.Visible = MSO_FALSE
            names.append(background.Name)
            x1 = background_left + (background_width - bar_length) / 2
            x2 = x1 + bar_length
            y = background_top + background_height * 0.76
        else:
            x2 = left + picture_width - right_margin
            x1 = x2 - bar_length
            y = top + picture_height - bottom_margin
        line = slide.Shapes.AddLine(x1, y, x2, y)
        line.Name = "StitchTool_ScaleLine"
        line.Line.ForeColor.RGB = _office_rgb(style["line_color"])
        line.Line.Weight = float(style["line_width"])
        _set_glow(
            line, bool(style.get("line_glow", False)), style.get("line_glow_color", style["line_color"]),
            float(style.get("line_glow_radius", 4)), float(style.get("line_glow_transparency", 15)),
            bool(style.get("line_glow_gradient", True)),
        )
        names.append(line.Name)
        text_height = max(float(style["font_size"]) * 1.8, 0.45 * PT_PER_CM)
        text_width = max(bar_length + 0.4 * PT_PER_CM, float(style["font_size"]) * 5.2)
        text = slide.Shapes.AddTextbox(
            MSO_TEXT_ORIENTATION_HORIZONTAL, (x1 + x2 - text_width) / 2,
            y - text_height - float(style["text_gap_cm"]) * PT_PER_CM, text_width, text_height,
        )
        text.Name = "StitchTool_ScaleText"
        text.Fill.Visible = MSO_FALSE
        text.Line.Visible = MSO_FALSE
        frame = text.TextFrame
        frame.MarginLeft = frame.MarginRight = frame.MarginTop = frame.MarginBottom = 0
        number = str(int(scale_value)) if float(scale_value).is_integer() else f"{scale_value:g}"
        frame.TextRange.Text = f"{number} {scale_unit}"
        frame.TextRange.ParagraphFormat.Alignment = PP_ALIGN_CENTER
        frame.TextRange.Font.Name = style["font"]
        frame.TextRange.Font.Size = float(style["font_size"])
        frame.TextRange.Font.Bold = MSO_TRUE if style.get("bold", True) else MSO_FALSE
        frame.TextRange.Font.Color.RGB = _office_rgb(style["color"])
        _set_text_glow(
            text, bool(style.get("text_glow", True)), style.get("text_glow_color", style["color"]),
            float(style.get("text_glow_radius", 4)), float(style.get("text_glow_transparency", 0)),
            bool(style.get("text_glow_gradient", True)),
        )
        names.append(text.Name)
    group = slide.Shapes.Range(tuple(names)).Group() if len(names) > 1 else slide.Shapes.Item(names[0])
    group.Name = "StitchTool_EditableResult"
    group.Select()
    return {
        "host_name": host_name, "group_name": group.Name, "created_new": create_new,
        "layer_count": len(layers),
    }
