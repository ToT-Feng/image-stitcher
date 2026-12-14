from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_VERSION = 4


@dataclass
class ProjectData:
    name: str = "未命名项目"
    image_paths: list[str] = field(default_factory=list)
    working_image_paths: list[str] = field(default_factory=list)
    uniform_crop_confirmed: bool = False
    uniform_footer_height_px: int = 0
    uniform_no_footer: bool = False
    crop_baseline_index: int = 0
    uniform_scale_info: dict[str, Any] = field(default_factory=dict)
    mode: str = "自动"
    closure_mode: str = "自动判断闭合"
    blend_mode: str = "标准融合"
    auto_crop_edges: bool = False
    export_format: str = "TIFF"
    show_scale: bool = True
    scale_limit_percent: int = 10
    refine_options: dict[str, Any] = field(default_factory=dict)
    ppt_insert_mode: str = "可编辑组图"
    scale_style: dict[str, Any] = field(default_factory=dict)
    analyses: list[dict[str, Any]] = field(default_factory=list)
    transforms: list[list[list[float]]] = field(default_factory=list)
    order: list[int] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def save_project(project_file: str | Path, data: ProjectData, copy_images: bool = True) -> Path:
    target = Path(project_file)
    if target.suffix.lower() != ".json":
        target = target.with_suffix(".stitchproj.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    images_dir = target.parent / "images"
    images_dir.mkdir(exist_ok=True)
    relative_paths: list[str] = []
    for index, raw_path in enumerate(data.image_paths):
        source = Path(raw_path)
        if not source.exists():
            raise FileNotFoundError(source)
        if copy_images:
            destination = images_dir / f"{index + 1:03d}_{source.name}"
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
        else:
            destination = source
        try:
            relative_paths.append(destination.relative_to(target.parent).as_posix())
        except ValueError:
            relative_paths.append(str(destination))
    payload = {
        "format": "拼图工具项目",
        "version": PROJECT_VERSION,
        **data.__dict__,
        "image_paths": relative_paths,
        "working_image_paths": [
            Path(item).resolve().relative_to(target.parent.resolve()).as_posix()
            if Path(item).resolve().is_relative_to(target.parent.resolve()) else str(Path(item).resolve())
            for item in data.working_image_paths
        ],
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def load_project(project_file: str | Path) -> ProjectData:
    source = Path(project_file)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("format") != "拼图工具项目":
        raise ValueError("这不是有效的拼图工具项目文件")
    image_paths = []
    for item in payload.get("image_paths", []):
        candidate = Path(item)
        if not candidate.is_absolute():
            candidate = source.parent / candidate
        image_paths.append(str(candidate.resolve()))
    working_image_paths = []
    for item in payload.get("working_image_paths", []):
        candidate = Path(item)
        if not candidate.is_absolute():
            candidate = source.parent / candidate
        working_image_paths.append(str(candidate.resolve()))
    allowed = set(ProjectData.__dataclass_fields__)
    values = {key: value for key, value in payload.items() if key in allowed}
    values["image_paths"] = image_paths
    values["working_image_paths"] = working_image_paths
    return ProjectData(**values)
