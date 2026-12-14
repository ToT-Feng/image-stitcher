from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
from PIL import Image

from .analysis import ImageAnalysis, ImageAnalyzer, open_unchanged, to_gray8


ProgressCallback = Callable[[str, float, str], None]


class StitchError(RuntimeError):
    pass


class StitchCancelled(StitchError):
    pass


@dataclass
class PairMatch:
    source: int
    target: int
    homography_source_to_target: np.ndarray
    matches: int
    inliers: int
    confidence: float
    refine_homography_source_to_target: np.ndarray | None = field(default=None, repr=False)
    source_points: np.ndarray | None = field(default=None, repr=False)
    target_points: np.ndarray | None = field(default=None, repr=False)


@dataclass
class StitchResult:
    panorama: np.ndarray
    mask: np.ndarray
    analyses: list[ImageAnalysis]
    transforms: list[np.ndarray]
    pair_matches: list[PairMatch]
    order: list[int]
    warnings: list[str] = field(default_factory=list)
    working_images: list[np.ndarray] = field(default_factory=list, repr=False)
    manual_fallback: bool = False
    failure_reason: str = ""


def _progress(callback: ProgressCallback | None, stage: str, fraction: float, message: str) -> None:
    if callback:
        callback(stage, max(0.0, min(1.0, fraction)), message)


def _normalize_channels(images: list[np.ndarray]) -> tuple[list[np.ndarray], bool]:
    color = any(image.ndim == 3 and image.shape[2] >= 3 for image in images)
    normalized = []
    for image in images:
        if color and image.ndim == 2:
            normalized.append(np.repeat(image[:, :, None], 3, axis=2))
        elif not color and image.ndim == 3:
            normalized.append(cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY))
        else:
            normalized.append(image[:, :, :3] if image.ndim == 3 else image)
    return normalized, color


class ImageStitcher:
    """Offline SEM stitcher with inspectable transforms and deterministic output."""

    def __init__(self, preview_max_dimension: int = 1400) -> None:
        self.preview_max_dimension = int(preview_max_dimension)
        self.analyzer = ImageAnalyzer()
        self.cancel_event = threading.Event()
        self.last_scale_rejections: list[tuple[int, int, float]] = []

    def cancel(self) -> None:
        self.cancel_event.set()

    def _check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise StitchCancelled("用户已取消处理")

    @staticmethod
    def _scale_factor(analysis: ImageAnalysis, reference: ImageAnalysis) -> float:
        current = analysis.physical_nm_per_px
        base = reference.physical_nm_per_px
        if not current or not base:
            return 1.0
        return float(np.clip(current / base, 0.25, 4.0))

    def _prepare(
        self,
        paths: list[str],
        progress: ProgressCallback | None,
        run_ocr: bool,
        analysis_overrides: dict[str, dict] | None = None,
    ) -> tuple[list[ImageAnalysis], list[np.ndarray], list[np.ndarray], list[float]]:
        analyses: list[ImageAnalysis] = []
        images: list[np.ndarray] = []
        # Tk's Windows file picker commonly returns forward-slash paths while
        # pathlib renders the same path with backslashes. Comparing the raw
        # strings made confirmed crop settings silently miss their images.
        normalized_overrides = {
            str(Path(key).resolve()).casefold(): value
            for key, value in (analysis_overrides or {}).items()
        }
        uniform_crop_expected = any(
            bool(value.get("uniform_confirmed")) for value in normalized_overrides.values()
        )
        total = len(paths)
        for index, path in enumerate(paths):
            self._check_cancelled()
            _progress(progress, "分析", index / total, f"分析 {Path(path).name}")
            override = normalized_overrides.get(str(Path(path).resolve()).casefold())
            if uniform_crop_expected and not (override and override.get("uniform_confirmed")):
                raise StitchError(
                    f"统一裁剪记录没有应用到 {Path(path).name}，已停止拼接，避免把标尺栏带入结果。"
                )
            raw_image = open_unchanged(path)
            height, width = raw_image.shape[:2]
            if override and override.get("uniform_confirmed"):
                footer_top = int(override["footer_top_px"])
                if not 1 <= footer_top <= height:
                    raise StitchError(
                        f"{Path(path).name} 的统一裁剪位置 {footer_top} px 超出图片高度 {height} px。"
                    )
                analysis = ImageAnalysis(str(Path(path)), width, height, footer_top)
            else:
                analysis = self.analyzer.analyze(path, run_ocr=run_ocr)
            if override:
                for key in (
                    "footer_top_px", "scale_value", "scale_unit", "scale_bar_px",
                    "scale_bar_x1_px", "scale_bar_x2_px", "scale_bar_y_px", "scale_bar_manual",
                ):
                    if key in override:
                        setattr(analysis, key, override[key])
                analysis.status = "统一裁剪已确认" if override.get("uniform_confirmed") else "手动确认"
            image = raw_image[: analysis.footer_top_px]
            analyses.append(analysis)
            images.append(image)
        # SEM batches from one scan commonly share one scale. OCR occasionally
        # reads the neighboring HFW/WD value or misses a digit crossed by the
        # scale line. A clear batch majority is safer than applying an extreme
        # false rescale; the confirmation UI still exposes every correction.
        recognized = [(item.scale_value, item.scale_unit) for item in analyses if item.scale_value > 0 and item.scale_bar_px > 0]
        if recognized:
            counts: dict[tuple[float, str], int] = {}
            for key in recognized:
                counts[key] = counts.get(key, 0) + 1
            majority, majority_count = max(counts.items(), key=lambda item: item[1])
            if majority_count >= max(2, math.ceil(len(analyses) / 2)):
                bars = [item.scale_bar_px for item in analyses if (item.scale_value, item.scale_unit) == majority]
                median_bar = float(np.median(bars))
                for item in analyses:
                    if item.status != "手动确认" and ((item.scale_value, item.scale_unit) != majority or item.scale_bar_px <= 0):
                        item.scale_value, item.scale_unit, item.scale_bar_px = majority[0], majority[1], median_bar
                        item.confidence = min(item.confidence, 0.65) if item.confidence else 0.55
                        item.status = "批次校正"
        images, _ = _normalize_channels(images)
        normalized: list[np.ndarray] = []
        previews: list[np.ndarray] = []
        preview_scales: list[float] = []
        for image in images:
            # Initial registration must preserve the original pixel size. Scale
            # metadata is retained for the final editable ruler, but it does not
            # resize source images before the first preview.
            normalized.append(image)
            dimension = max(image.shape[:2])
            preview_scale = min(1.0, self.preview_max_dimension / max(dimension, 1))
            preview_scales.append(preview_scale)
            preview = cv2.resize(
                to_gray8(image),
                None,
                fx=preview_scale,
                fy=preview_scale,
                interpolation=cv2.INTER_AREA,
            )
            # CLAHE improves feature stability on low-contrast SEM surfaces.
            preview = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(preview)
            previews.append(preview)
        _progress(progress, "分析", 1.0, "图片分析完成")
        return analyses, normalized, previews, preview_scales

    @staticmethod
    def _features(previews: list[np.ndarray]) -> list[tuple[list, np.ndarray | None]]:
        sift = cv2.SIFT_create(nfeatures=9000, contrastThreshold=0.018, edgeThreshold=16)
        output = []
        for image in previews:
            keypoints, descriptors = sift.detectAndCompute(image, None)
            output.append((keypoints, descriptors))
        return output

    @staticmethod
    def _plausible_homography(h: np.ndarray, source_shape: tuple[int, int], target_shape: tuple[int, int]) -> bool:
        if h is None or not np.all(np.isfinite(h)) or abs(np.linalg.det(h[:2, :2])) < 1e-7:
            return False
        sh, sw = source_shape
        corners = np.float32([[[0, 0]], [[sw, 0]], [[sw, sh]], [[0, sh]]])
        warped = cv2.perspectiveTransform(corners, h).reshape(-1, 2)
        sides = [np.linalg.norm(warped[(i + 1) % 4] - warped[i]) for i in range(4)]
        if min(sides) < min(sw, sh) * 0.12 or max(sides) > max(sw, sh) * 5:
            return False
        area = abs(cv2.contourArea(warped.astype(np.float32)))
        scale = math.sqrt(area / max(sw * sh, 1))
        return 0.22 <= scale <= 4.5

    def _pairwise_matches(
        self,
        previews: list[np.ndarray],
        preview_scales: list[float],
        progress: ProgressCallback | None,
        max_scale_difference: float,
        mode: str = "自动",
    ) -> list[PairMatch]:
        self.last_scale_rejections = []
        features = self._features(previews)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        count = len(previews)
        if mode == "平面" or count <= 8:
            pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
        else:
            # Long linear/curved acquisitions are normally stored in capture
            # order. Adjacent plus one-skip matching tolerates a missed frame,
            # remains rotation invariant through SIFT/homography, and avoids
            # the quadratic slowdown that previously made 10–20 images fail.
            pairs = [(i, i + gap) for gap in (1, 2) for i in range(count - gap)]
            if mode in ("自动", "曲线"):
                pairs.extend(((0, count - 1), (0, count - 2), (1, count - 1)))
            pairs = list(dict.fromkeys(tuple(sorted(pair)) for pair in pairs))
        accepted: list[PairMatch] = []
        for pair_index, (i, j) in enumerate(pairs):
            self._check_cancelled()
            _progress(progress, "匹配", pair_index / max(len(pairs), 1), f"匹配图片 {i + 1} 与 {j + 1}")
            kp_i, desc_i = features[i]
            kp_j, desc_j = features[j]
            if desc_i is None or desc_j is None or len(desc_i) < 8 or len(desc_j) < 8:
                continue
            raw = matcher.knnMatch(desc_j, desc_i, k=2)
            good = [first for first, second in raw if first.distance < 0.76 * second.distance]
            if len(good) < 10:
                continue
            src = np.float32([kp_j[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_i[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
            h_preview, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.5, maxIters=6000, confidence=0.999)
            if h_preview is None or inlier_mask is None:
                continue
            inliers = int(inlier_mask.sum())
            ratio = inliers / max(len(good), 1)
            if inliers < 9 or ratio < 0.28:
                continue
            if not self._plausible_homography(h_preview, previews[j].shape, previews[i].shape):
                continue
            s_i = np.diag([preview_scales[i], preview_scales[i], 1.0])
            s_j = np.diag([preview_scales[j], preview_scales[j], 1.0])
            h_full = np.linalg.inv(s_i) @ h_preview @ s_j
            h_full /= h_full[2, 2]
            inlier_flags = inlier_mask.ravel().astype(bool)
            inlier_good = [item for item, keep in zip(good, inlier_flags) if keep]
            if len(inlier_good) < 3:
                continue
            source_points = np.float64(
                [[kp_j[item.queryIdx].pt[0] / preview_scales[j], kp_j[item.queryIdx].pt[1] / preview_scales[j]] for item in inlier_good]
            )
            target_points = np.float64(
                [[kp_i[item.trainIdx].pt[0] / preview_scales[i], kp_i[item.trainIdx].pt[1] / preview_scales[i]] for item in inlier_good]
            )
            distances = np.float64([item.distance for item in inlier_good])
            order = np.argsort(distances)
            source_short = min(previews[j].shape[0] / preview_scales[j], previews[j].shape[1] / preview_scales[j])
            target_short = min(previews[i].shape[0] / preview_scales[i], previews[i].shape[1] / preview_scales[i])
            midpoint_pair = None
            candidates = order[: min(80, len(order))]
            for position, first_index in enumerate(candidates):
                for second_index in candidates[position + 1 :]:
                    if (
                        np.linalg.norm(source_points[first_index] - source_points[second_index]) >= source_short * 0.10
                        and np.linalg.norm(target_points[first_index] - target_points[second_index]) >= target_short * 0.10
                    ):
                        midpoint_pair = (int(first_index), int(second_index))
                        break
                if midpoint_pair:
                    break
            if not midpoint_pair:
                continue
            first_index, second_index = midpoint_pair
            source_midpoint = (source_points[first_index] + source_points[second_index]) / 2.0
            target_midpoint = (target_points[first_index] + target_points[second_index]) / 2.0
            direction_index = None
            for candidate in order:
                if candidate in midpoint_pair:
                    continue
                if (
                    np.linalg.norm(source_points[candidate] - source_midpoint) >= source_short * 0.20
                    and np.linalg.norm(target_points[candidate] - target_midpoint) >= target_short * 0.20
                ):
                    direction_index = int(candidate)
                    break
            if direction_index is None:
                continue
            source_vector = source_points[direction_index] - source_midpoint
            target_vector = target_points[direction_index] - target_midpoint
            angle = math.atan2(target_vector[1], target_vector[0]) - math.atan2(source_vector[1], source_vector[0])
            cosine, sine = math.cos(angle), math.sin(angle)
            rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=float)
            translation = target_midpoint - rotation @ source_midpoint
            rigid = np.array(
                [[rotation[0, 0], rotation[0, 1], translation[0]],
                 [rotation[1, 0], rotation[1, 1], translation[1]],
                 [0.0, 0.0, 1.0]],
                dtype=float,
            )
            confidence = float(inliers * ratio)
            accepted.append(
                PairMatch(
                    j, i, rigid, len(good), inliers, confidence,
                    refine_homography_source_to_target=h_full,
                    source_points=source_points,
                    target_points=target_points,
                )
            )
        _progress(progress, "匹配", 1.0, f"找到 {len(accepted)} 组可靠重叠")
        return accepted

    @staticmethod
    def _global_transforms(count: int, matches: list[PairMatch]) -> tuple[list[np.ndarray], list[PairMatch]]:
        if count == 1:
            return [np.eye(3)], []
        # Kruskal maximum spanning tree retains the strongest non-cyclic links.
        parent = list(range(count))

        def find(value: int) -> int:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        tree: list[PairMatch] = []
        for match in sorted(matches, key=lambda item: item.confidence, reverse=True):
            a, b = find(match.source), find(match.target)
            if a == b:
                continue
            parent[a] = b
            tree.append(match)
            if len(tree) == count - 1:
                break
        if len(tree) != count - 1:
            connected = {0}
            changed = True
            while changed:
                changed = False
                for match in tree:
                    if match.source in connected or match.target in connected:
                        before = len(connected)
                        connected.update((match.source, match.target))
                        changed |= len(connected) != before
            missing = [str(i + 1) for i in range(count) if i not in connected]
            raise StitchError("以下图片未找到可靠重叠，请添加手动对应点或调整模式：" + "、".join(missing))

        adjacency: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(count)]
        for match in tree:
            adjacency[match.target].append((match.source, match.homography_source_to_target))
            adjacency[match.source].append((match.target, np.linalg.inv(match.homography_source_to_target)))
        transforms: list[np.ndarray | None] = [None] * count
        transforms[0] = np.eye(3)
        queue = [0]
        while queue:
            current = queue.pop(0)
            assert transforms[current] is not None
            for neighbor, neighbor_to_current in adjacency[current]:
                if transforms[neighbor] is not None:
                    continue
                transforms[neighbor] = transforms[current] @ neighbor_to_current
                transforms[neighbor] /= transforms[neighbor][2, 2]
                queue.append(neighbor)
        return [item for item in transforms if item is not None], tree

    @staticmethod
    def _optimize_rigid_pose_graph(
        transforms: list[np.ndarray], matches: list[PairMatch]
    ) -> list[np.ndarray]:
        """Distribute closed-loop rotation/translation error without scaling."""
        count = len(transforms)
        if count <= 2 or len(matches) < count:
            return transforms
        initial_angles = np.array([math.atan2(item[1, 0], item[0, 0]) for item in transforms])
        angle_rows, angle_values = [], []
        for match in matches:
            relative = math.atan2(
                match.homography_source_to_target[1, 0], match.homography_source_to_target[0, 0]
            )
            observed = initial_angles[match.source] - initial_angles[match.target]
            relative += round((observed - relative) / (2 * math.pi)) * 2 * math.pi
            weight = math.sqrt(max(match.confidence, 1.0))
            row = np.zeros(count - 1)
            if match.source:
                row[match.source - 1] += weight
            if match.target:
                row[match.target - 1] -= weight
            angle_rows.append(row)
            angle_values.append(relative * weight)
        angles = np.zeros(count)
        if angle_rows:
            angles[1:] = np.linalg.lstsq(np.vstack(angle_rows), np.asarray(angle_values), rcond=None)[0]

        translation_rows, translation_values = [], []
        unknowns = 2 * (count - 1)
        for match in matches:
            weight = math.sqrt(max(match.confidence, 1.0))
            target_rotation = np.array(
                [[math.cos(angles[match.target]), -math.sin(angles[match.target])],
                 [math.sin(angles[match.target]), math.cos(angles[match.target])]]
            )
            expected = target_rotation @ match.homography_source_to_target[:2, 2]
            for axis in range(2):
                row = np.zeros(unknowns)
                if match.source:
                    row[2 * (match.source - 1) + axis] += weight
                if match.target:
                    row[2 * (match.target - 1) + axis] -= weight
                translation_rows.append(row)
                translation_values.append(expected[axis] * weight)
        translations = np.zeros((count, 2))
        if translation_rows:
            translations[1:] = np.linalg.lstsq(
                np.vstack(translation_rows), np.asarray(translation_values), rcond=None
            )[0].reshape(-1, 2)
        optimized = []
        for angle, translation in zip(angles, translations):
            cosine, sine = math.cos(angle), math.sin(angle)
            optimized.append(
                np.array(
                    [[cosine, -sine, translation[0]], [sine, cosine, translation[1]], [0.0, 0.0, 1.0]]
                )
            )
        return optimized

    @staticmethod
    def _canvas(images: list[np.ndarray], transforms: list[np.ndarray]) -> tuple[list[np.ndarray], tuple[int, int]]:
        all_corners = []
        for image, transform in zip(images, transforms):
            height, width = image.shape[:2]
            corners = np.float32([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]])
            all_corners.append(cv2.perspectiveTransform(corners, transform).reshape(-1, 2))
        points = np.vstack(all_corners)
        minimum = np.floor(points.min(axis=0)).astype(int)
        maximum = np.ceil(points.max(axis=0)).astype(int)
        translation = np.array([[1.0, 0.0, -minimum[0]], [0.0, 1.0, -minimum[1]], [0.0, 0.0, 1.0]])
        shifted = [translation @ transform for transform in transforms]
        size = (int(maximum[0] - minimum[0]), int(maximum[1] - minimum[1]))
        if size[0] <= 0 or size[1] <= 0 or size[0] * size[1] > 900_000_000:
            raise StitchError(f"拼接画布尺寸异常：{size[0]} × {size[1]} 像素")
        return shifted, size

    def _blend(
        self,
        images: list[np.ndarray],
        transforms: list[np.ndarray],
        size: tuple[int, int],
        mode: str,
        progress: ProgressCallback | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        width, height = size
        channels = 1 if images[0].ndim == 2 else images[0].shape[2]
        accumulator = np.zeros((height, width, channels), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        output_mask = np.zeros((height, width), dtype=np.uint8)
        maximum = max(float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else 1.0 for image in images)
        blend_power = {"无融合": 0.0, "轻度融合": 0.45, "标准融合": 1.0, "强融合": 1.65}.get(mode, 1.0)
        for index, (image, transform) in enumerate(zip(images, transforms)):
            self._check_cancelled()
            _progress(progress, "融合", index / len(images), f"融合图片 {index + 1}/{len(images)}")
            warped = cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_LINEAR)
            source_mask = np.full(image.shape[:2], 255, dtype=np.uint8)
            mask = cv2.warpPerspective(source_mask, transform, (width, height), flags=cv2.INTER_NEAREST)
            valid = mask > 0
            if not np.any(valid):
                continue
            warped_float = warped.astype(np.float32)
            if warped_float.ndim == 2:
                warped_float = warped_float[:, :, None]
            # Match mean intensity in existing overlap, with conservative gain limits.
            overlap = valid & (weight_sum > 0)
            if mode != "无融合" and np.count_nonzero(overlap) > 500:
                existing = accumulator[overlap] / weight_sum[overlap, None]
                source_mean = float(warped_float[overlap].mean())
                target_mean = float(existing.mean())
                if source_mean > maximum * 0.01:
                    gain = float(np.clip(target_mean / source_mean, 0.72, 1.38))
                    strength = {"轻度融合": 0.35, "标准融合": 0.7, "强融合": 1.0}.get(mode, 0.7)
                    warped_float *= 1.0 + (gain - 1.0) * strength
            if mode == "无融合":
                weight = valid.astype(np.float32)
                accumulator[valid] = warped_float[valid]
                weight_sum[valid] = 1.0
            else:
                distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
                distance = np.maximum(distance, 1.0)
                weight = np.power(distance, blend_power).astype(np.float32)
                weight[~valid] = 0.0
                accumulator += warped_float * weight[:, :, None]
                weight_sum += weight
            output_mask[valid] = 255
        safe = np.maximum(weight_sum, 1e-8)
        result = accumulator / safe[:, :, None]
        result = np.clip(result, 0, maximum).astype(images[0].dtype)
        if channels == 1:
            result = result[:, :, 0]
        _progress(progress, "融合", 1.0, "融合完成")
        return result, output_mask

    @staticmethod
    def _order_from_transforms(images: list[np.ndarray], transforms: list[np.ndarray]) -> list[int]:
        centers = []
        for index, (image, transform) in enumerate(zip(images, transforms)):
            height, width = image.shape[:2]
            point = cv2.perspectiveTransform(np.float32([[[width / 2, height / 2]]]), transform)[0, 0]
            centers.append((index, point))
        coordinates = np.asarray([point for _, point in centers])
        if len(coordinates) <= 1:
            return [0]
        centered = coordinates - coordinates.mean(axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        projection = centered @ axes[0]
        return [centers[index][0] for index in np.argsort(projection)]

    def _manual_result(
        self,
        analyses: list[ImageAnalysis],
        images: list[np.ndarray],
        reason: str,
        progress: ProgressCallback | None = None,
    ) -> StitchResult:
        """Create an immediately visible workspace without any feature matches."""
        maximum_height = max(image.shape[0] for image in images)
        transforms: list[np.ndarray] = []
        current_x = 0.0
        for image in images:
            height, width = image.shape[:2]
            current_y = (maximum_height - height) / 2.0
            transforms.append(np.array([[1.0, 0.0, current_x], [0.0, 1.0, current_y], [0.0, 0.0, 1.0]]))
            # A small provisional overlap keeps the workspace compact while
            # ensuring every source remains visible and selectable.
            current_x += max(width * 0.72, 80.0)
        shifted, size = self._canvas(images, transforms)
        panorama, mask = self._blend(images, shifted, size, "无融合", progress)
        warning = "当前为手动拼接工作区：请选择第 2 张或后面的图片，使用“两点对齐”。"
        return StitchResult(
            panorama, mask, analyses, shifted, [], list(range(len(images))), [warning], images,
            manual_fallback=True, failure_reason=reason,
        )

    def manual_workspace(
        self,
        paths: Iterable[str | Path],
        run_ocr: bool = True,
        progress: ProgressCallback | None = None,
        analysis_overrides: dict[str, dict] | None = None,
    ) -> StitchResult:
        self.cancel_event.clear()
        path_list = [str(Path(path)) for path in paths]
        if not path_list:
            raise StitchError("请先选择图片")
        analyses, images, _, _ = self._prepare(path_list, progress, run_ocr, analysis_overrides)
        return self._manual_result(analyses, images, "用户选择手动拼接", progress)

    def stitch(
        self,
        paths: Iterable[str | Path],
        mode: str = "自动",
        blend_mode: str = "标准融合",
        run_ocr: bool = True,
        progress: ProgressCallback | None = None,
        analysis_overrides: dict[str, dict] | None = None,
        max_neighbor_scale_difference: float = 0.10,
        closure_mode: str = "自动判断闭合",
    ) -> StitchResult:
        self.cancel_event.clear()
        path_list = [str(Path(path)) for path in paths]
        if not path_list:
            raise StitchError("请先选择图片")
        analyses, images, previews, preview_scales = self._prepare(path_list, progress, run_ocr, analysis_overrides)
        if len(images) == 1:
            mask = np.full(images[0].shape[:2], 255, dtype=np.uint8)
            return StitchResult(images[0], mask, analyses, [np.eye(3)], [], [0], working_images=images)
        limit = float(np.clip(max_neighbor_scale_difference, 0.0, 1.0))
        matches = self._pairwise_matches(previews, preview_scales, progress, limit, mode)
        try:
            transforms, tree = self._global_transforms(len(images), matches)
        except StitchError as exc:
            return self._manual_result(analyses, images, str(exc), progress)
        endpoint_match = next(
            (item for item in matches if {item.source, item.target} == {0, len(images) - 1}), None
        )
        closed_requested = closure_mode == "闭合环形"
        closed_detected = closure_mode == "自动判断闭合" and endpoint_match is not None
        use_closed_loop = mode in ("自动", "曲线") and (closed_requested or closed_detected)
        closure_warning = ""
        if use_closed_loop and endpoint_match is None:
            use_closed_loop = False
            closure_warning = "已指定闭合环形，但未找到可靠的首尾重叠，当前按开放曲线处理。"
        if use_closed_loop:
            transforms = self._optimize_rigid_pose_graph(transforms, matches)
        transforms, size = self._canvas(images, transforms)
        panorama, mask = self._blend(images, transforms, size, blend_mode, progress)
        order = self._order_from_transforms(images, transforms)
        warnings = []
        if use_closed_loop:
            warnings.append("已启用首尾闭环刚性优化（仅分摊旋转和平移，不缩放）。")
        elif closure_warning:
            warnings.append(closure_warning)
        low = [match for match in tree if match.confidence < 12]
        if low:
            warnings.append(f"有 {len(low)} 处匹配置信度偏低，建议检查接缝。")
        return StitchResult(panorama, mask, analyses, transforms, matches, order, warnings, images)

    def recompose(
        self,
        result: StitchResult,
        transforms: list[np.ndarray] | None = None,
        blend_mode: str = "标准融合",
        progress: ProgressCallback | None = None,
    ) -> StitchResult:
        if not result.working_images:
            raise StitchError("项目中没有可重新融合的工作图像")
        source_transforms = [item.copy() for item in (transforms or result.transforms)]
        shifted, size = self._canvas(result.working_images, source_transforms)
        panorama, mask = self._blend(result.working_images, shifted, size, blend_mode, progress)
        return StitchResult(
            panorama,
            mask,
            result.analyses,
            shifted,
            result.pair_matches,
            self._order_from_transforms(result.working_images, shifted),
            list(result.warnings),
            result.working_images,
            result.manual_fallback,
            result.failure_reason,
        )

    def preview_composite(
        self,
        result: StitchResult,
        transforms: list[np.ndarray] | None = None,
        blend_mode: str = "标准融合",
        max_dimension: int = 1800,
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], float, tuple[int, int]]:
        """Render a responsive preview without rebuilding the full panorama."""
        if not result.working_images:
            raise StitchError("项目中没有可预览的工作图像")
        source_transforms = [item.copy() for item in (transforms or result.transforms)]
        shifted, full_size = self._canvas(result.working_images, source_transforms)
        render_scale = min(1.0, float(max_dimension) / max(full_size))
        scale_matrix = np.diag([render_scale, render_scale, 1.0])
        preview_transforms = [scale_matrix @ item for item in shifted]
        preview_size = (
            max(1, int(math.ceil(full_size[0] * render_scale))),
            max(1, int(math.ceil(full_size[1] * render_scale))),
        )
        panorama, mask = self._blend(
            result.working_images,
            preview_transforms,
            preview_size,
            blend_mode,
            progress=None,
        )
        return panorama, mask, shifted, render_scale, full_size

    def _on_demand_pair_match(self, fixed_image: np.ndarray, moving_image: np.ndarray) -> PairMatch | None:
        previews, scales = [], []
        for image in (fixed_image, moving_image):
            scale = min(1.0, self.preview_max_dimension / max(image.shape[:2]))
            scales.append(scale)
            preview = cv2.resize(to_gray8(image), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            previews.append(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(preview))
        matches = self._pairwise_matches(previews, scales, progress=None, max_scale_difference=1.0, mode="平面")
        return max(matches, key=lambda item: item.confidence) if matches else None

    @staticmethod
    def _matching_refinement(
        result: StitchResult, fixed_index: int, moving_index: int
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None:
        for match in result.pair_matches:
            if match.source == moving_index and match.target == fixed_index:
                return (
                    match.refine_homography_source_to_target
                    if match.refine_homography_source_to_target is not None
                    else match.homography_source_to_target,
                    match.source_points,
                    match.target_points,
                )
            if match.source == fixed_index and match.target == moving_index:
                matrix = (
                    match.refine_homography_source_to_target
                    if match.refine_homography_source_to_target is not None
                    else match.homography_source_to_target
                )
                return (
                    np.linalg.inv(matrix),
                    match.target_points,
                    match.source_points,
                )
        return None

    def refine_pair_local(
        self,
        result: StitchResult,
        fixed_index: int,
        moving_index: int,
        next_index: int | None,
        options: dict,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Locally improve one seam while protecting the following seam."""
        match_data = self._matching_refinement(result, fixed_index, moving_index)
        if match_data is None:
            match = self._on_demand_pair_match(
                result.working_images[fixed_index], result.working_images[moving_index]
            )
            if match is None:
                raise StitchError("当前两张图片没有足够可靠的特征，无法自动完善该接缝。")
            relative = (
                match.refine_homography_source_to_target
                if match.refine_homography_source_to_target is not None
                else match.homography_source_to_target
            )
        else:
            relative = match_data[0]
        fixed_transform = result.transforms[fixed_index]
        moving_transform = result.transforms[moving_index]
        correction = np.linalg.inv(moving_transform) @ fixed_transform @ relative
        correction /= correction[2, 2]

        limit = max(0.0, min(1.0, float(options.get("scale_limit_percent", 10)) / 100.0))
        affine = correction[:2, :2]
        u, singular, vt = np.linalg.svd(affine)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        if options.get("allow_nonuniform", False):
            adjusted_singular = np.clip(singular, 1.0 - limit, 1.0 + limit)
        elif options.get("allow_uniform_scale", True):
            uniform = float(np.clip(math.sqrt(max(abs(np.linalg.det(affine)), 1e-12)), 1.0 - limit, 1.0 + limit))
            adjusted_singular = np.array([uniform, uniform])
        else:
            adjusted_singular = np.ones(2)
        if options.get("allow_rigid", True):
            adjusted_affine = u @ np.diag(adjusted_singular) @ vt
            translation = correction[:2, 2].copy()
        else:
            adjusted_affine = vt.T @ np.diag(adjusted_singular) @ vt
            translation = np.zeros(2)
        adjusted = np.eye(3)
        adjusted[:2, :2] = adjusted_affine
        adjusted[:2, 2] = translation
        if options.get("allow_perspective", False):
            adjusted[2, :2] = correction[2, :2]
            height, width = result.working_images[moving_index].shape[:2]
            corners = np.float32([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]])
            without_perspective = adjusted.copy()
            without_perspective[2, :2] = 0.0
            base_corners = cv2.perspectiveTransform(corners, without_perspective).reshape(-1, 2)
            perspective_corners = cv2.perspectiveTransform(corners, adjusted).reshape(-1, 2)
            perspective_displacement = float(np.linalg.norm(perspective_corners - base_corners, axis=1).max())
            allowed = min(width, height) * float(options.get("perspective_limit_percent", 5)) / 100.0
            if perspective_displacement > max(allowed, 1e-6):
                adjusted[2, :2] *= allowed / perspective_displacement

        image = result.working_images[moving_index]
        height, width = image.shape[:2]
        moving_inverse = np.linalg.inv(moving_transform)
        fixed_to_moving = moving_inverse @ fixed_transform
        fixed_mask = np.full(result.working_images[fixed_index].shape[:2], 255, dtype=np.uint8)
        previous_overlap = cv2.warpPerspective(fixed_mask, fixed_to_moving, (width, height), flags=cv2.INTER_NEAREST) > 0
        distance_previous = cv2.distanceTransform((~previous_overlap).astype(np.uint8), cv2.DIST_L2, 5)
        radius = max(24.0, min(width, height) * 0.38)
        previous_influence = np.clip(1.0 - distance_previous / radius, 0.0, 1.0) ** 2
        if next_index is not None and next_index != fixed_index:
            next_to_moving = moving_inverse @ result.transforms[next_index]
            next_mask = np.full(result.working_images[next_index].shape[:2], 255, dtype=np.uint8)
            next_overlap = cv2.warpPerspective(next_mask, next_to_moving, (width, height), flags=cv2.INTER_NEAREST) > 0
            distance_next = cv2.distanceTransform((~next_overlap).astype(np.uint8), cv2.DIST_L2, 5)
            next_protection = np.clip(1.0 - distance_next / radius, 0.0, 1.0) ** 2
            influence = previous_influence * (1.0 - next_protection)
        else:
            influence = previous_influence
        if not np.any(influence > 0.01):
            raise StitchError("没有检测到当前图片与上一张图片的有效重叠区域。")

        inverse_correction = np.linalg.inv(adjusted)
        yy, xx = np.indices((height, width), dtype=np.float32)
        homogeneous = np.stack((xx.ravel(), yy.ravel(), np.ones(width * height, dtype=np.float32)))
        corrected = inverse_correction.astype(np.float32) @ homogeneous
        denominator = corrected[2]
        denominator = np.where(
            np.abs(denominator) < 1e-8,
            np.where(denominator < 0, -1e-8, 1e-8),
            denominator,
        )
        corrected_x = (corrected[0] / denominator).reshape(height, width)
        corrected_y = (corrected[1] / denominator).reshape(height, width)
        map_x = (xx + influence.astype(np.float32) * (corrected_x - xx)).astype(np.float32)
        map_y = (yy + influence.astype(np.float32) * (corrected_y - yy)).astype(np.float32)
        refined = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        final_singular = np.linalg.svd(adjusted[:2, :2], compute_uv=False)
        base_no_perspective = adjusted.copy()
        base_no_perspective[2, :2] = 0.0
        corners = np.float32([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]])
        perspective_shift = float(
            np.linalg.norm(
                cv2.perspectiveTransform(corners, adjusted).reshape(-1, 2)
                - cv2.perspectiveTransform(corners, base_no_perspective).reshape(-1, 2),
                axis=1,
            ).max()
        )
        stats = {
            "scale_x": float(final_singular[0]),
            "scale_y": float(final_singular[1]),
            "rotation_deg": float(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))),
            "translation_px": float(np.linalg.norm(translation)),
            "perspective_shift_px": perspective_shift,
            "affected_percent": float(np.count_nonzero(influence > 0.05) / influence.size * 100.0),
        }
        return refined, stats

    def editable_layers(
        self,
        result: StitchResult,
        blend_mode: str = "标准融合",
    ) -> tuple[list[tuple[np.ndarray, tuple[int, int, int, int]]], tuple[int, int]]:
        """Render cropped RGBA layers whose stacked appearance matches the blend.

        Geometry and brightness correction are baked into each layer, while every
        source remains an independent, movable picture after insertion into PPT.
        """
        if not result.working_images:
            raise StitchError("项目中没有可生成组图的工作图像")
        transforms, size = self._canvas(result.working_images, result.transforms)
        width, height = size
        channels = 1 if result.working_images[0].ndim == 2 else result.working_images[0].shape[2]
        accumulator = np.zeros((height, width, channels), dtype=np.float32)
        weight_sum = np.zeros((height, width), dtype=np.float32)
        maximum = max(
            float(np.iinfo(image.dtype).max) if np.issubdtype(image.dtype, np.integer) else 1.0
            for image in result.working_images
        )
        blend_power = {"无融合": 0.0, "轻度融合": 0.45, "标准融合": 1.0, "强融合": 1.65}.get(
            blend_mode, 1.0
        )
        if result.panorama.dtype == np.uint8:
            display_low, display_high = 0.0, 255.0
        else:
            valid_values = result.panorama[result.mask > 0]
            display_low, display_high = (
                np.percentile(valid_values, (0.3, 99.7)) if valid_values.size else (0.0, maximum)
            )
        display_span = max(float(display_high) - float(display_low), 1.0)
        layers: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        for image, transform in zip(result.working_images, transforms):
            warped = cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_LINEAR)
            source_mask = np.full(image.shape[:2], 255, dtype=np.uint8)
            mask = cv2.warpPerspective(source_mask, transform, (width, height), flags=cv2.INTER_NEAREST)
            valid = mask > 0
            warped_float = warped.astype(np.float32)
            if warped_float.ndim == 2:
                warped_float = warped_float[:, :, None]
            overlap = valid & (weight_sum > 0)
            if blend_mode != "无融合" and np.count_nonzero(overlap) > 500:
                existing = accumulator[overlap] / weight_sum[overlap, None]
                source_mean = float(warped_float[overlap].mean())
                target_mean = float(existing.mean())
                if source_mean > maximum * 0.01:
                    gain = float(np.clip(target_mean / source_mean, 0.72, 1.38))
                    strength = {"轻度融合": 0.35, "标准融合": 0.7, "强融合": 1.0}.get(
                        blend_mode, 0.7
                    )
                    warped_float *= 1.0 + (gain - 1.0) * strength
            if blend_mode == "无融合":
                weight = valid.astype(np.float32)
                alpha = weight
                accumulator[valid] = warped_float[valid]
                weight_sum[valid] = 1.0
            else:
                distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
                distance = np.maximum(distance, 1.0)
                weight = np.power(distance, blend_power).astype(np.float32)
                weight[~valid] = 0.0
                new_sum = weight_sum + weight
                alpha = np.divide(weight, new_sum, out=np.zeros_like(weight), where=new_sum > 0)
                accumulator += warped_float * weight[:, :, None]
                weight_sum = new_sum
            display = np.clip((warped_float - display_low) * 255.0 / display_span, 0, 255).astype(np.uint8)
            if display.shape[2] == 1:
                display = np.repeat(display, 3, axis=2)
            rgba = np.dstack((display[:, :, :3], np.clip(alpha * 255, 0, 255).astype(np.uint8)))
            if np.any(valid):
                x, y, crop_width, crop_height = cv2.boundingRect(valid.astype(np.uint8))
                layers.append((rgba[y : y + crop_height, x : x + crop_width], (x, y, crop_width, crop_height)))
        return layers, size


def save_image(path: str | Path, image: np.ndarray, mask: np.ndarray | None = None) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = destination.suffix.lower()
    output = image
    if suffix == ".png" and mask is not None and image.dtype == np.uint8:
        if image.ndim == 2:
            output = np.dstack((image, mask))
            pil = Image.fromarray(output, mode="LA")
        else:
            output = np.dstack((image[:, :, :3], mask))
            pil = Image.fromarray(output, mode="RGBA")
        pil.save(destination)
        return
    Image.fromarray(output).save(destination)
