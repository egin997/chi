from __future__ import annotations

import csv
import io
import shutil
import subprocess
from pathlib import Path
from typing import Protocol

from chimera.core.models import OCRRegion
from chimera.multimodal.models import OCRResult
from chimera.multimodal.sidecar import default_sidecar_path, load_ocr_sidecar
from chimera.vault.deduplication import sha256_text, stable_id


class OCREngine(Protocol):
    name: str

    def run(self, path: Path, *, image_width: int, image_height: int) -> OCRResult: ...


class SidecarOCREngine:
    name = "sidecar"

    def __init__(self, sidecar: Path | None = None) -> None:
        self.sidecar = sidecar

    def run(self, path: Path, *, image_width: int, image_height: int) -> OCRResult:
        sidecar = self.sidecar or default_sidecar_path(path, "ocr")
        return load_ocr_sidecar(
            sidecar,
            image_width=image_width,
            image_height=image_height,
        )


class TesseractOCREngine:
    name = "tesseract"

    def __init__(
        self,
        *,
        language: str = "eng",
        executable: str = "tesseract",
        psm: int | None = None,
    ) -> None:
        resolved = shutil.which(executable)
        if resolved is None:
            raise RuntimeError(
                "Tesseract executable was not found. Install Tesseract or use --engine sidecar."
            )
        self.executable = resolved
        self.language = language
        self.psm = psm
        self._version_cache: str | None | bool = False

    def _version(self) -> str | None:
        if self._version_cache is not False:
            return self._version_cache
        process = subprocess.run(
            [self.executable, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if process.returncode != 0 or not process.stdout.strip():
            self._version_cache = None
        else:
            self._version_cache = process.stdout.splitlines()[0].strip()
        return self._version_cache

    def run(self, path: Path, *, image_width: int, image_height: int) -> OCRResult:
        command = [self.executable, str(path), "stdout", "-l", self.language]
        if self.psm is not None:
            command.extend(["--psm", str(self.psm)])
        command.append("tsv")
        process = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if process.returncode != 0:
            error = process.stderr.strip() or f"exit code {process.returncode}"
            raise RuntimeError(f"Tesseract OCR failed for {path}: {error}")
        rows = list(csv.DictReader(io.StringIO(process.stdout), delimiter="\t"))
        grouped: dict[tuple[int, int, int, int], list[dict[str, str]]] = {}
        for row in rows:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            try:
                level = int(row.get("level") or 0)
            except ValueError:
                continue
            if level != 5:
                continue
            try:
                key = (
                    int(row.get("page_num") or 1),
                    int(row.get("block_num") or 0),
                    int(row.get("par_num") or 0),
                    int(row.get("line_num") or 0),
                )
            except ValueError:
                continue
            grouped.setdefault(key, []).append(row)

        regions: list[OCRRegion] = []
        for ordinal, (key, words) in enumerate(sorted(grouped.items())):
            parsed: list[tuple[int, int, int, int, float | None, str]] = []
            for word in words:
                try:
                    left = int(word.get("left") or 0)
                    top = int(word.get("top") or 0)
                    width = int(word.get("width") or 0)
                    height = int(word.get("height") or 0)
                except ValueError:
                    continue
                if width <= 0 or height <= 0:
                    continue
                try:
                    raw_conf = float(word.get("conf") or -1)
                    confidence = raw_conf / 100 if raw_conf >= 0 else None
                except ValueError:
                    confidence = None
                parsed.append((left, top, width, height, confidence, word["text"].strip()))
            if not parsed:
                continue
            x1 = min(item[0] for item in parsed)
            y1 = min(item[1] for item in parsed)
            x2 = max(item[0] + item[2] for item in parsed)
            y2 = max(item[1] + item[3] for item in parsed)
            text = " ".join(item[5] for item in parsed)
            confidences = [item[4] for item in parsed if item[4] is not None]
            confidence = sum(confidences) / len(confidences) if confidences else None
            fingerprint = sha256_text(f"{ordinal}:{key}:{x1}:{y1}:{x2}:{y2}:{text}")
            regions.append(
                OCRRegion(
                    id=stable_id("region", fingerprint),
                    ordinal=ordinal,
                    text=text,
                    bbox={
                        "x": float(x1),
                        "y": float(y1),
                        "width": float(x2 - x1),
                        "height": float(y2 - y1),
                        "unit": "pixel",
                    },
                    confidence=confidence,
                    language=self.language,
                    page_number=key[0],
                    metadata={
                        "block_number": key[1],
                        "paragraph_number": key[2],
                        "line_number": key[3],
                    },
                )
            )
        text = "\n".join(region.text for region in regions).strip()
        if not text:
            raise ValueError(f"Tesseract returned no text for {path}")
        version = self._version()
        engine = {"name": "tesseract"}
        if version:
            engine["version"] = version
        return OCRResult(
            text=text,
            regions=tuple(regions),
            language=self.language,
            engine=engine,
            metadata={
                "psm": self.psm,
                "image_width": image_width,
                "image_height": image_height,
            },
        )
