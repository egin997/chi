from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chimera.vault.deduplication import sha256_bytes
from chimera.vault.repository import KnowledgeVault


class DatasetRegistry:
    """Read/verify the existing Vault dataset registry without creating a second authority."""

    def __init__(self, vault: KnowledgeVault) -> None:
        self.vault = vault

    def list(self) -> list[dict[str, Any]]:
        return self.vault.list_datasets()

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        return self.vault.get_dataset(dataset_id)

    def _safe_file(self, relative: str) -> Path | None:
        root = self.vault.config.root.resolve()
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root):
            return None
        return candidate

    def _verify_file(
        self, relative: str | None, expected: str | None, label: str, errors: list[str]
    ) -> None:
        if not relative:
            errors.append(f"{label} path missing")
            return
        path = self._safe_file(relative)
        if path is None:
            errors.append(f"{label} path escapes vault root")
            return
        if not path.is_file():
            errors.append(f"{label} missing")
            return
        if expected and sha256_bytes(path.read_bytes()) != expected:
            errors.append(f"{label} checksum mismatch")

    def verify(self, dataset_id: str) -> dict[str, Any]:
        dataset = self.get(dataset_id)
        if dataset is None:
            return {"dataset_id": dataset_id, "status": "missing", "errors": ["dataset not found"]}
        errors: list[str] = []
        manifest_path = self._safe_file(str(dataset["manifest_path"]))
        if manifest_path is None:
            errors.append("manifest path escapes vault root")
            manifest: dict[str, Any] = {}
        elif not manifest_path.is_file():
            errors.append("manifest missing")
            manifest = {}
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("dataset_id") != dataset_id:
                errors.append("manifest dataset_id mismatch")
            if manifest.get("fingerprint") != dataset["fingerprint"]:
                errors.append("manifest fingerprint mismatch")

        if manifest:
            files = manifest.get("files", {})
            canonical = files.get("canonical_samples", {})
            self._verify_file(
                canonical.get("path"), canonical.get("sha256"), "canonical samples", errors
            )
            export = files.get("export", {})
            self._verify_file(export.get("path"), export.get("sha256"), "export", errors)
            for split_name, info in sorted(files.get("splits", {}).items()):
                self._verify_file(
                    info.get("path"), info.get("sha256"), f"split {split_name}", errors
                )
        else:
            export_path = self._safe_file(str(dataset["export_path"]))
            if export_path is None:
                errors.append("export path escapes vault root")
            elif not export_path.is_file():
                errors.append("export missing")

        return {
            "dataset_id": dataset_id,
            "status": "pass" if not errors else "fail",
            "errors": errors,
            "fingerprint": dataset["fingerprint"],
            "source_snapshot": dataset["source_snapshot"],
        }
