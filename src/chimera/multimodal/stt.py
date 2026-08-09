from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from chimera.core.models import TranscriptSegment
from chimera.multimodal.models import TranscriptResult
from chimera.multimodal.sidecar import default_sidecar_path, load_stt_sidecar
from chimera.vault.deduplication import sha256_text, stable_id


class STTEngine(Protocol):
    name: str

    def run(self, path: Path, *, duration_ms: int | None) -> TranscriptResult: ...


class SidecarSTTEngine:
    name = "sidecar"

    def __init__(self, sidecar: Path | None = None) -> None:
        self.sidecar = sidecar

    def run(self, path: Path, *, duration_ms: int | None) -> TranscriptResult:
        sidecar = self.sidecar or default_sidecar_path(path, "stt")
        return load_stt_sidecar(sidecar, duration_ms=duration_ms)


class FasterWhisperSTTEngine:
    name = "faster-whisper"

    def __init__(
        self,
        *,
        model: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
        language: str | None = None,
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install the 'stt' optional dependency "
                "or use --engine sidecar."
            ) from exc
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def run(self, path: Path, *, duration_ms: int | None) -> TranscriptResult:
        generated, info = self._model.transcribe(
            str(path),
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            word_timestamps=True,
        )
        segments: list[TranscriptSegment] = []
        for ordinal, segment in enumerate(generated):
            text = str(segment.text).strip()
            if not text:
                continue
            start_ms = max(0, round(float(segment.start) * 1000))
            end_ms = max(start_ms + 1, round(float(segment.end) * 1000))
            if duration_ms is not None:
                end_ms = min(end_ms, duration_ms)
                if end_ms <= start_ms:
                    continue
            words: list[dict[str, Any]] = []
            for word in getattr(segment, "words", None) or []:
                words.append(
                    {
                        "start_ms": max(0, round(float(word.start) * 1000)),
                        "end_ms": max(0, round(float(word.end) * 1000)),
                        "word": str(word.word),
                        "probability": float(word.probability),
                    }
                )
            fingerprint = sha256_text(f"{ordinal}:{start_ms}:{end_ms}:{text}")
            metadata: dict[str, Any] = {
                "average_log_probability": getattr(segment, "avg_logprob", None),
                "no_speech_probability": getattr(segment, "no_speech_prob", None),
            }
            if words:
                metadata["words"] = words
            segments.append(
                TranscriptSegment(
                    id=stable_id("segment", fingerprint),
                    ordinal=len(segments),
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    language=str(getattr(info, "language", self.language) or "") or None,
                    metadata=metadata,
                )
            )
        text = " ".join(segment.text for segment in segments).strip()
        if not text:
            raise ValueError(f"faster-whisper returned no speech for {path}")
        language = str(getattr(info, "language", self.language) or "") or None
        return TranscriptResult(
            text=text,
            segments=tuple(segments),
            language=language,
            engine={
                "name": "faster-whisper",
                "model": self.model_name,
                "device": self.device,
                "compute_type": self.compute_type,
            },
            metadata={
                "language_probability": getattr(info, "language_probability", None),
                "duration_ms": duration_ms,
                "beam_size": self.beam_size,
                "vad_filter": self.vad_filter,
            },
        )
