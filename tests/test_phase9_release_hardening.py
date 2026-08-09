from __future__ import annotations

from pathlib import Path

from chimera.collector.github import GitRepositoryCollector, GitRepositoryOptions
from chimera.collector.pdf import PDFCollector, PDFCollectorOptions
from chimera.core.config import StorageConfig
from chimera.intelligence import EmbeddingAdmissionService, load_semantic_profile
from chimera.vault.repository import KnowledgeVault


def _vault(tmp_path: Path) -> KnowledgeVault:
    return KnowledgeVault(StorageConfig(tmp_path / "storage"))


def test_git_collector_reports_missing_executable_cleanly(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    collector = GitRepositoryCollector(
        _vault(tmp_path), GitRepositoryOptions(git_executable="definitely-missing-chimera-git")
    )
    try:
        collector.collect(str(repository))
    except RuntimeError as exc:
        assert "Git executable not found" in str(exc)
    else:  # pragma: no cover - a binary with this exact name should not exist
        raise AssertionError("missing executable must fail")


def test_pdf_collector_skips_file_above_explicit_size_limit(tmp_path: Path) -> None:
    pdf = tmp_path / "oversized.pdf"
    pdf.write_bytes(b"%PDF-1.4\n" + b"x" * 64)
    report = PDFCollector(
        _vault(tmp_path), PDFCollectorOptions(max_file_bytes=16)
    ).collect(pdf)
    assert report.discovered == 1
    assert report.skipped == 1
    assert report.failed == 0


def test_bundled_model_admission_example_passes(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    target = load_semantic_profile(root / "profiles/model_backed_example.yaml")
    baseline = load_semantic_profile(root / "profiles/semantic_dedup_baseline.yaml")
    report = EmbeddingAdmissionService(_vault(tmp_path)).admit(
        target, baseline, root / "benchmarks/model_backed_smoke.jsonl"
    )
    assert report.passed is True
    assert report.f1_delta >= 0.5
