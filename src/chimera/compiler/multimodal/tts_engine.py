from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml

from chimera.multimodal.models import TTSResult
from chimera.parsers.audio import audio_media_type, probe_audio
from chimera.parsers.text import normalize_text
from chimera.vault.deduplication import sha256_bytes, sha256_text


class TTSEngine(Protocol):
    name: str

    @property
    def fingerprint(self) -> str: ...

    @property
    def descriptor(self) -> dict[str, Any]: ...

    def synthesize(self, text: str) -> TTSResult: ...


@dataclass(frozen=True, slots=True)
class _SidecarItem:
    text: str
    audio_path: Path
    audio: bytes
    voice: dict[str, Any]
    license: dict[str, Any]
    metadata: dict[str, Any]
    checksum: str


class SidecarTTSEngine:
    name = "sidecar"

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path.resolve()
        self._manifest_checksum = sha256_bytes(self.manifest_path.read_bytes())
        self._items = self._load(self.manifest_path)
        canonical = [
            {
                "text_checksum": key,
                "audio_checksum": item.checksum,
                "voice": item.voice,
                "license": item.license,
                "metadata": item.metadata,
            }
            for key, item in sorted(self._items.items())
        ]
        self._fingerprint = sha256_text(
            json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )

    @staticmethod
    def _load(path: Path) -> dict[str, _SidecarItem]:
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(f"TTS sidecar manifest not found: {path}") from None
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid TTS sidecar manifest {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("TTS sidecar manifest root must be an object")
        if payload.get("schema_version", "chimera.tts.sidecar.v1") != "chimera.tts.sidecar.v1":
            raise ValueError("Unsupported TTS sidecar schema_version")
        raw_items = payload.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("TTS sidecar manifest must contain at least one item")
        items: dict[str, _SidecarItem] = {}
        for index, raw in enumerate(raw_items):
            if not isinstance(raw, dict):
                raise ValueError(f"items[{index}] must be an object")
            text = raw.get("text")
            audio = raw.get("audio")
            if not isinstance(text, str) or not normalize_text(text):
                raise ValueError(f"items[{index}].text must be non-empty")
            if not isinstance(audio, str) or not audio.strip():
                raise ValueError(f"items[{index}].audio must be a path string")
            voice = raw.get("voice", {})
            license_info = raw.get("license", {})
            metadata = raw.get("metadata", {})
            if not all(isinstance(value, dict) for value in (voice, license_info, metadata)):
                raise ValueError(f"items[{index}] voice, license, and metadata must be objects")
            audio_path = Path(audio)
            if not audio_path.is_absolute():
                audio_path = path.parent / audio_path
            try:
                data = audio_path.read_bytes()
            except FileNotFoundError:
                raise FileNotFoundError(f"TTS sidecar audio not found: {audio_path}") from None
            # Validate supported extension and basic media readability during engine construction.
            audio_media_type(audio_path)
            media_metadata = probe_audio(audio_path)
            if not media_metadata:
                raise ValueError(f"Unable to probe TTS sidecar audio: {audio_path}")
            key = sha256_text(normalize_text(text))
            item = _SidecarItem(
                text=normalize_text(text),
                audio_path=audio_path.resolve(),
                audio=data,
                voice=dict(voice),
                license=dict(license_info),
                metadata={**dict(metadata), **media_metadata},
                checksum=sha256_bytes(data),
            )
            previous = items.get(key)
            if previous is not None and previous.checksum != item.checksum:
                raise ValueError(
                    "TTS sidecar contains multiple different audio files for identical text"
                )
            items[key] = item
        return items

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "schema_version": "chimera.tts.sidecar.v1",
            "manifest_checksum": self._manifest_checksum,
            "item_count": len(self._items),
        }

    def synthesize(self, text: str) -> TTSResult:
        key = sha256_text(normalize_text(text))
        item = self._items.get(key)
        if item is None:
            raise ValueError(f"TTS sidecar has no audio for text checksum {key}")
        return TTSResult(
            audio=item.audio,
            suffix=item.audio_path.suffix.lower(),
            media_type=audio_media_type(item.audio_path),
            voice=item.voice,
            engine=self.descriptor,
            license=item.license,
            metadata=item.metadata,
        )


class PiperTTSEngine:
    name = "piper"

    def __init__(
        self,
        *,
        model_path: Path,
        executable: str = "piper",
        voice_id: str | None = None,
        speaker_id: int | None = None,
        options: dict[str, Any] | None = None,
        output_license: dict[str, Any] | None = None,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Piper model not found: {model_path}")
        executable_path = Path(executable)
        if executable_path.parent != Path(".") or executable_path.is_absolute():
            resolved = executable_path.resolve() if executable_path.is_file() else None
        else:
            found = shutil.which(executable)
            resolved = Path(found) if found else None
        if resolved is None:
            raise RuntimeError("Piper executable was not found")
        self.executable = resolved
        self.model_path = model_path.resolve()
        self.voice_id = voice_id
        self.speaker_id = speaker_id
        self.options = dict(options or {})
        self.output_license = dict(output_license or {})
        self._version = self._read_version()
        self._model_checksum = sha256_bytes(self.model_path.read_bytes())
        self._executable_checksum = sha256_bytes(self.executable.read_bytes())
        payload = {
            "name": self.name,
            "version": self._version,
            "model_checksum": self._model_checksum,
            "executable_checksum": self._executable_checksum,
            "voice_id": voice_id,
            "speaker_id": speaker_id,
            "options": self.options,
        }
        self._fingerprint = sha256_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )

    def _command_prefix(self) -> list[str]:
        # Windows does not execute POSIX shebang fixtures directly. Invoking a
        # shebang-marked Python adapter with the active interpreter preserves the
        # shell-free argument contract while real Piper executables remain direct.
        if sys.platform == "win32" and self.executable.read_bytes().startswith(b"#!"):
            return [sys.executable, str(self.executable)]
        return [str(self.executable)]

    def _read_version(self) -> str | None:
        process = subprocess.run(
            [*self._command_prefix(), "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        output = (process.stdout or process.stderr).strip()
        return output.splitlines()[0] if output else None

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self._version,
            "model_checksum": self._model_checksum,
            "executable_checksum": self._executable_checksum,
            "voice_id": self.voice_id,
            "speaker_id": self.speaker_id,
            "options": self.options,
        }

    def synthesize(self, text: str) -> TTSResult:
        if sha256_bytes(self.model_path.read_bytes()) != self._model_checksum:
            raise RuntimeError("Piper model changed after engine initialization")
        if sha256_bytes(self.executable.read_bytes()) != self._executable_checksum:
            raise RuntimeError("Piper executable changed after engine initialization")
        with tempfile.TemporaryDirectory(prefix="chimera-tts-") as temporary:
            output = Path(temporary) / "output.wav"
            command = [
                *self._command_prefix(),
                "--model",
                str(self.model_path),
                "--output_file",
                str(output),
            ]
            if self.speaker_id is not None:
                command.extend(["--speaker", str(self.speaker_id)])
            for key, value in sorted(self.options.items()):
                option = "--" + str(key).replace("_", "-")
                if isinstance(value, bool):
                    if value:
                        command.append(option)
                elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
                    command.extend([option, str(value)])
                else:
                    raise ValueError(f"Unsupported Piper option value for {key!r}")
            process = subprocess.run(
                command,
                input=normalize_text(text) + "\n",
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if process.returncode != 0:
                error = process.stderr.strip() or f"exit code {process.returncode}"
                raise RuntimeError(f"Piper synthesis failed: {error}")
            if not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError("Piper did not produce a non-empty WAV file")
            metadata = probe_audio(output)
            if not metadata:
                raise ValueError("Unable to probe Piper WAV output")
            return TTSResult(
                audio=output.read_bytes(),
                suffix=".wav",
                media_type="audio/wav",
                voice={"id": self.voice_id, "speaker_id": self.speaker_id},
                engine=self.descriptor,
                license=self.output_license,
                metadata=metadata,
            )
