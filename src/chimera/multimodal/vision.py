from __future__ import annotations

from pathlib import Path
from typing import Protocol

from chimera.multimodal.models import VisionResult
from chimera.multimodal.sidecar import default_sidecar_path, load_vision_sidecar


class VisionEngine(Protocol):
    name: str

    def run(self, path: Path, *, image_width: int, image_height: int) -> VisionResult: ...


class SidecarVisionEngine:
    name = "sidecar"

    def __init__(self, sidecar: Path | None = None) -> None:
        self.sidecar = sidecar

    def run(self, path: Path, *, image_width: int, image_height: int) -> VisionResult:
        sidecar = self.sidecar or default_sidecar_path(path, "vision")
        return load_vision_sidecar(
            sidecar,
            image_width=image_width,
            image_height=image_height,
        )
