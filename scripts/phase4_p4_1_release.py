from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import venv
import zipfile
from pathlib import Path
from typing import Any

SOURCE_DATE_EPOCH = "1786233600"  # 2026-08-09T00:00:00Z
ZIP_TIME = (2026, 8, 9, 0, 0, 0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    process = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"command failed ({process.returncode}): {' '.join(command)}\n"
            f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
        )
    return process


def _source_paths(root: Path) -> list[Path]:
    process = _run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
    )
    paths = [Path(item) for item in process.stdout.split("\0") if item]
    excluded_parts = {".git", ".venv", ".pytest_cache", "__pycache__", "build", "dist"}
    selected = [
        path
        for path in paths
        if path.parts[0] != "evidence"
        and not excluded_parts.intersection(path.parts)
        and (root / path).is_file()
    ]
    return sorted(selected, key=lambda item: item.as_posix())


def _manifest(root: Path, paths: list[Path], version: str) -> dict[str, Any]:
    files = [
        {
            "path": path.as_posix(),
            "size": (root / path).stat().st_size,
            "sha256": _sha256(root / path),
        }
        for path in paths
    ]
    fingerprint = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "contract": "chimera.p4_1_source_manifest.v1",
        "version": version,
        "milestone": "P4.1 — Evaluation Vault + held-out isolation",
        "source_fingerprint": fingerprint,
        "file_count": len(files),
        "files": files,
    }


def _write_zip(
    root: Path,
    paths: list[Path],
    manifest: dict[str, Any],
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative in paths:
            info = zipfile.ZipInfo(relative.as_posix(), ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (root / relative).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        info = zipfile.ZipInfo("SOURCE_MANIFEST.json", ZIP_TIME)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        archive.writestr(info, manifest_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def _extract(source_zip: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source_zip) as archive:
        root = destination.resolve()
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError("source archive contains a path escape")
        archive.extractall(destination)


def _artifact_hashes(directory: Path) -> dict[str, str]:
    return {
        path.name: _sha256(path)
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix in {".whl", ".gz"}
    }


def _normalize_sdist(path: Path) -> None:
    entries: list[tuple[tarfile.TarInfo, bytes | None]] = []
    with tarfile.open(path, "r:gz") as source:
        for member in source.getmembers():
            data = source.extractfile(member).read() if member.isfile() else None
            entries.append((member, data))
    temporary = path.with_suffix(".tar.gz.tmp")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=int(SOURCE_DATE_EPOCH), compresslevel=9
        ) as compressed:
            with tarfile.open(fileobj=compressed, mode="w", format=tarfile.GNU_FORMAT) as archive:
                for original, data in sorted(entries, key=lambda item: item[0].name):
                    member = tarfile.TarInfo(original.name)
                    member.type = original.type
                    member.linkname = original.linkname
                    member.mode = 0o755 if original.isdir() else 0o644
                    member.uid = 0
                    member.gid = 0
                    member.uname = ""
                    member.gname = ""
                    member.mtime = int(SOURCE_DATE_EPOCH)
                    member.size = len(data) if data is not None else 0
                    archive.addfile(member, io.BytesIO(data) if data is not None else None)
    os.replace(temporary, path)


def _build(clean_root: Path, output: Path, python: Path) -> dict[str, str]:
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH
    env["PYTHONHASHSEED"] = "0"
    _run(
        [str(python), "-m", "build", "--sdist", "--wheel", "--outdir", str(output)],
        cwd=clean_root,
        env=env,
    )
    for sdist in output.glob("*.tar.gz"):
        _normalize_sdist(sdist)
    return _artifact_hashes(output)


def _clean_install(wheel: Path, root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    environment = root / "wheel-venv"
    venv.EnvBuilder(with_pip=True, clear=True).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    _run([str(python), "-m", "pip", "install", str(wheel)], cwd=root)
    process = _run(
        [str(python), "-c", "import chimera; from chimera.evaluation_vault import EvaluationVault; print(chimera.__version__)"],
        cwd=root,
    )
    return {"import_passed": True, "reported_version": process.stdout.strip()}


def release(source_root: Path, work_root: Path, output_root: Path, python: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    work_root = work_root.resolve()
    output_root = output_root.resolve()
    if (
        work_root == source_root
        or source_root.is_relative_to(work_root)
        or work_root.is_relative_to(source_root)
    ):
        raise ValueError("release work root and source repository must not contain each other")
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)
    output_root.mkdir(parents=True, exist_ok=True)

    version = _run(
        [str(python), "-c", "import sys; sys.path.insert(0, 'src'); import chimera; print(chimera.__version__)"],
        cwd=source_root,
    ).stdout.strip()
    paths = _source_paths(source_root)
    manifest = _manifest(source_root, paths, version)
    zip_left = work_root / f"chimera-{version}-p4.1-source-left.zip"
    zip_right = work_root / f"chimera-{version}-p4.1-source-right.zip"
    _write_zip(source_root, paths, manifest, zip_left)
    _write_zip(source_root, paths, manifest, zip_right)
    if zip_left.read_bytes() != zip_right.read_bytes():
        raise RuntimeError("deterministic source ZIP rebuild mismatch")

    clean_left = work_root / "clean-left"
    clean_right = work_root / "clean-right"
    _extract(zip_left, clean_left)
    _extract(zip_right, clean_right)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(clean_left / "src")
    compile_process = _run(
        [str(python), "-m", "compileall", "-q", "src", "tests"],
        cwd=clean_left,
        env=env,
    )
    unit_process = _run(
        [str(python), "-m", "pytest", "-q", "tests/test_evaluation_vault_p4_1.py"],
        cwd=clean_left,
        env=env,
    )
    acceptance_path = output_root / "p4_1_acceptance.json"
    _run(
        [
            str(python),
            "scripts/phase4_p4_1_acceptance.py",
            "--work-root",
            str(work_root / "clean-acceptance-work"),
            "--output",
            str(acceptance_path),
        ],
        cwd=clean_left,
        env=env,
    )
    acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
    if not acceptance.get("all_acceptance_criteria_passed"):
        raise RuntimeError("clean-room P4.1 acceptance failed")

    left_hashes = _build(clean_left, work_root / "dist-left", python)
    right_hashes = _build(clean_right, work_root / "dist-right", python)
    if left_hashes != right_hashes:
        raise RuntimeError("sdist/wheel rebuild mismatch")
    for artifact in (work_root / "dist-left").iterdir():
        if artifact.is_file():
            shutil.copy2(artifact, output_root / artifact.name)
    source_output = output_root / f"chimera-{version}-p4.1-source.zip"
    shutil.copy2(zip_left, source_output)
    wheel = next(output_root.glob("*.whl"))
    clean_install = _clean_install(wheel, work_root / "clean-install")

    artifacts = {
        path.name: {"sha256": _sha256(path), "size": path.stat().st_size}
        for path in sorted(output_root.iterdir())
        if path.is_file() and path.name != "release_verification.json"
    }
    return {
        "contract": "chimera.p4_1_release_verification.v1",
        "version": version,
        "source": {
            "file_count": manifest["file_count"],
            "fingerprint": manifest["source_fingerprint"],
            "zip_reproducible": True,
        },
        "clean_room": {
            "compileall": compile_process.returncode == 0,
            "p4_1_unit_tests": unit_process.stdout.strip(),
            "p4_1_acceptance": acceptance["milestone_status"],
        },
        "package_reproducibility": {
            "byte_identical": True,
            "hashes": left_hashes,
        },
        "clean_wheel_install": clean_install,
        "artifacts": artifacts,
        "all_release_checks_passed": (
            clean_install["reported_version"] == version
            and acceptance["all_acceptance_criteria_passed"]
            and left_hashes == right_hashes
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    result = release(args.source_root, args.work_root, args.output_root, args.python.resolve())
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    if not result["all_release_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
