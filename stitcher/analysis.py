from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


UNIT_TO_NM = {"nm": 1.0, "μm": 1000.0, "um": 1000.0, "mm": 1_000_000.0}


@dataclass
class ImageAnalysis:
    path: str
    width_px: int
    height_px: int
    footer_top_px: int
    scale_value: float = 0.0
    scale_unit: str = "μm"
    scale_bar_px: float = 0.0
    scale_bar_x1_px: float = 0.0
    scale_bar_x2_px: float = 0.0
    scale_bar_y_px: float = 0.0
    scale_bar_manual: bool = False
    confidence: float = 0.0
    status: str = "需确认"

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def physical_nm_per_px(self) -> float | None:
        factor = UNIT_TO_NM.get(self.scale_unit)
        if not factor or self.scale_value <= 0 or self.scale_bar_px <= 0:
            return None
        return self.scale_value * factor / self.scale_bar_px


def open_unchanged(path: str | Path) -> np.ndarray:
    """Open the first frame while preserving grayscale and integer bit depth."""
    with Image.open(path) as source:
        source.seek(0)
        image = ImageOps.exif_transpose(source)
        array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    return np.ascontiguousarray(array)


def to_gray8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        if image.shape[2] == 1:
            gray = image[:, :, 0]
        else:
            gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    if gray.dtype == np.uint8:
        return gray
    low, high = np.percentile(gray, (0.3, 99.7))
    if high <= low:
        return np.zeros(gray.shape, dtype=np.uint8)
    normalized = np.clip((gray.astype(np.float32) - low) * 255.0 / (high - low), 0, 255)
    return normalized.astype(np.uint8)


def detect_footer_top(image: np.ndarray) -> int:
    """Detect the full-width SEM metadata/footer boundary near the bottom."""
    gray = to_gray8(image)
    height, width = gray.shape
    # Ordinary microscope/camera exports may contain no metadata footer at all.
    # In that case the bottom band has essentially the same brightness as the
    # specimen area; forcing the historical 90% fallback would discard useful
    # overlap and can make rotated sequences impossible to match.
    comparison = gray[int(height * 0.72) : int(height * 0.87)]
    bottom = gray[int(height * 0.90) :]
    if comparison.size and bottom.size:
        mean_drop = float(comparison.mean() - bottom.mean())
        if mean_drop < 12.0 or (float(bottom.mean()) > 110.0 and mean_drop < 25.0):
            return height
    start = max(2, int(height * 0.58))
    end = min(height - 3, int(height * 0.985))
    # Use a sustained full-width brightness transition before looking at raw
    # row edges. Textured specimen rows can have stronger pixel-to-pixel edges
    # than the actual footer boundary, while their mean does not stay changed.
    row_mean = gray.astype(np.float32).mean(axis=1)
    window = max(5, height // 180)
    sustained: list[tuple[float, int]] = []
    for y in range(start, end):
        above = row_mean[max(0, y - 2 * window) : max(1, y - window // 2)]
        below = row_mean[min(height, y + window // 2) : min(height, y + 2 * window)]
        if above.size and below.size:
            sustained.append((float(above.mean() - below.mean()), y))
    if sustained:
        mean_drop, boundary = max(sustained)
        footer_fraction = (height - boundary) / height
        if mean_drop >= 15.0 and 0.025 <= footer_fraction <= 0.30:
            return int(boundary)
    diff = np.abs(gray[1:].astype(np.float32) - gray[:-1].astype(np.float32))
    row_edge = diff.mean(axis=1)
    row_std = gray.astype(np.float32).std(axis=1)
    ys = np.arange(start, end)
    if ys.size == 0:
        return int(height * 0.9)
    # Metadata bands typically start with a strong horizontal transition and
    # then become darker/more uniform than specimen pixels.
    below_mean = np.array([gray[y : min(height, y + max(4, height // 30))].mean() for y in ys])
    darkness = np.clip((gray.mean() - below_mean) / 64.0, -0.5, 1.5)
    position = np.clip((height - ys) / max(height * 0.08, 1), 0.35, 1.0)
    scores = row_edge[ys - 1] * position * (1.0 + np.maximum(darkness, 0))
    boundary = int(ys[int(np.argmax(scores))])
    footer_fraction = (height - boundary) / height
    if footer_fraction < 0.025 or footer_fraction > 0.30:
        # Stable fallback for unfamiliar devices; the user can correct it.
        boundary = int(height * 0.90)
    return boundary


def _parse_scale(text: str) -> tuple[float, str] | None:
    compact = text.lower().replace(" ", "").replace("µ", "μ").replace("um", "μm")
    match = re.search(r"([0-9]+(?:[.,][0-9]+)?)\s*(nm|μm|mm)", compact)
    if not match:
        return None
    return float(match.group(1).replace(",", ".")), match.group(2)


class ImageAnalyzer:
    def __init__(self) -> None:
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR()
        return self._ocr

    def analyze(self, path: str | Path, run_ocr: bool = True) -> ImageAnalysis:
        image = open_unchanged(path)
        height, width = image.shape[:2]
        footer_top = detect_footer_top(image)
        result = ImageAnalysis(str(Path(path)), width, height, footer_top)
        if not run_ocr:
            return result
        try:
            rgb = image if image.ndim == 3 else np.repeat(to_gray8(image)[:, :, None], 3, axis=2)
            footer_start = max(0, footer_top - int(height * 0.025))
            ocr_result, _ = self._get_ocr()(rgb[footer_start:])
            candidates: list[tuple[float, float, str, tuple[float, float, float, float]]] = []
            token_tops: list[float] = []
            for box, text, confidence in ocr_result or []:
                points = np.asarray(box, dtype=np.float32)
                x1, y1 = points.min(axis=0)
                x2, y2 = points.max(axis=0)
                absolute_y = footer_start + float(y1)
                if float(confidence) >= 0.80 and absolute_y >= height * 0.80:
                    token_tops.append(absolute_y)
                parsed = _parse_scale(str(text))
                if not parsed:
                    continue
                # The scale label is normally on the first metadata row and in
                # the right half. This rejects WD/HFW values such as 58.3 mm.
                center_x = (x1 + x2) / 2
                score = float(confidence) - float(y1) / max(height, 1) * 2.0 + center_x / max(width, 1) * 0.10
                candidates.append((score, parsed[0], parsed[1], (x1, y1, x2, y2)))
            if token_tops:
                inferred_footer = int(round(min(token_tops) - height * 0.018))
                if result.footer_top_px >= height and int(height * 0.76) <= inferred_footer <= int(height * 0.96):
                    result.footer_top_px = inferred_footer
            if not candidates:
                return result
            candidates.sort(reverse=True, key=lambda item: item[0])
            score, value, unit, bbox = candidates[0]
            confidence = float(max(0.0, min(1.0, float(score))))
            gray_footer = to_gray8(image)[footer_start:]
            edges = cv2.Canny(gray_footer, 30, 120)
            lines = cv2.HoughLinesP(
                edges,
                1,
                np.pi / 360,
                threshold=max(15, width // 100),
                minLineLength=max(18, width // 35),
                maxLineGap=max(4, width // 400),
            )
            label_y = (bbox[1] + bbox[3]) / 2
            label_x = (bbox[0] + bbox[2]) / 2
            segments: list[tuple[float, float, float]] = []
            for raw in np.asarray(lines).reshape(-1, 4) if lines is not None else []:
                x1, y1, x2, y2 = map(float, raw)
                if x2 < x1:
                    x1, x2 = x2, x1
                    y1, y2 = y2, y1
                length = x2 - x1
                if length <= 0 or abs(y2 - y1) > max(3, length * 0.025):
                    continue
                cy = (y1 + y2) / 2
                if abs(cy - label_y) <= max(50, height * 0.045):
                    segments.append((x1, x2, cy))
            # Merge collinear fragments. SEM scale bars are often split by the
            # centered text or by tick marks, so the longest raw Hough segment
            # is not necessarily the true bar length.
            row_groups: list[list[tuple[float, float, float]]] = []
            for segment in sorted(segments, key=lambda item: item[2]):
                for group in row_groups:
                    group_y = sum(item[2] for item in group) / len(group)
                    if abs(segment[2] - group_y) <= 4:
                        group.append(segment)
                        break
                else:
                    row_groups.append([segment])
            chains = []
            allowed_gap = max(24.0, (bbox[2] - bbox[0]) * 1.4)
            for group in row_groups:
                ordered = sorted(group, key=lambda item: item[0])
                if not ordered:
                    continue
                start, end, rows = ordered[0][0], ordered[0][1], [ordered[0][2]]
                for x1, x2, cy in ordered[1:]:
                    if x1 - end <= allowed_gap:
                        end = max(end, x2)
                        rows.append(cy)
                    else:
                        chains.append((start, end, sum(rows) / len(rows)))
                        start, end, rows = x1, x2, [cy]
                chains.append((start, end, sum(rows) / len(rows)))
            ranked = []
            for x1, x2, cy in chains:
                length = x2 - x1
                if length < width * 0.04:
                    continue
                horizontal_distance = 0.0 if x1 <= label_x <= x2 else min(abs(label_x - x1), abs(label_x - x2))
                if horizontal_distance > width * 0.14:
                    continue
                rank_score = abs(cy - label_y) + horizontal_distance * 0.18 - length / width * 8
                ranked.append((rank_score, length, x1, x2, cy))
            if ranked:
                ranked.sort()
                _, length, bar_x1, bar_x2, bar_y = ranked[0]
                result.scale_bar_px = float(length)
                result.scale_bar_x1_px = float(bar_x1)
                result.scale_bar_x2_px = float(bar_x2)
                result.scale_bar_y_px = float(footer_start + bar_y)
                result.scale_value = value
                result.scale_unit = unit
                result.confidence = confidence
                result.status = "已识别"
        except Exception:
            # Footer cropping remains usable when OCR cannot identify a new device.
            pass
        return result
