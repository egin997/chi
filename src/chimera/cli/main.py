from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from chimera.collector.api import APICollector, APICollectorOptions
from chimera.collector.github import GitRepositoryCollector, GitRepositoryOptions
from chimera.collector.media import OCRCollector, STTCollector, VideoCollector, VisionCollector
from chimera.collector.pdf import PDFCollector, PDFCollectorOptions
from chimera.collector.rss import RSSCollector, RSSCollectorOptions
from chimera.collector.wikipedia import WikipediaDumpCollector, WikipediaDumpOptions
from chimera.collector.web import WebCollector, WebCollectorOptions
from chimera.compiler import TextDatasetCompiler
from chimera.compiler.multimodal import (
    TTSDatasetCompiler,
    VideoDatasetCompiler,
    VisionDatasetCompiler,
    load_tts_recipe,
    load_video_recipe,
    load_vision_recipe,
)
from chimera.compiler.recipes import load_recipe
from chimera.compiler.recipes.models import SUPPORTED_FORMATS
from chimera.core.config import StorageConfig
from chimera.evaluation_vault import EvalItem, EvaluationVault
from chimera.intelligence import (
    EmbeddingAdmissionService,
    SemanticDedupService,
    SemanticIndexService,
    load_semantic_profile,
)
from chimera.multimodal.ocr import SidecarOCREngine, TesseractOCREngine
from chimera.operations import DoctorService, JobService
from chimera.publisher import PublicationPipeline, load_publication_recipe, provider_from_environment
from chimera.multimodal.stt import FasterWhisperSTTEngine, SidecarSTTEngine
from chimera.multimodal.vision import SidecarVisionEngine
from chimera.multimodal.video import SidecarVideoEngine
from chimera.relations import GraphService, RelationService
from chimera.vault.repository import KnowledgeVault
from chimera import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chimera", description="Chimera v2 CLI")
    commands = parser.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="Acquire source data")
    collect_commands = collect.add_subparsers(dest="collector", required=True)

    files = collect_commands.add_parser("files", help="Collect TXT and Markdown files")
    files.add_argument("path", type=Path)
    files.add_argument("--storage", type=Path, default=Path("storage"))
    files.add_argument("--no-recursive", action="store_true")

    rss = collect_commands.add_parser("rss", help="Collect RSS or Atom feed entries")
    rss.add_argument("url")
    rss.add_argument("--storage", type=Path, default=Path("storage"))
    rss.add_argument("--max-entries", type=int, default=1000)
    rss.add_argument("--rate-limit", type=float, default=1.0)
    rss.add_argument("--retries", type=int, default=2)
    rss.add_argument("--timeout", type=float, default=20.0)
    rss.add_argument("--max-bytes", type=int, default=10 * 1024 * 1024)

    api = collect_commands.add_parser("api", help="Collect records from a JSON API")
    api.add_argument("url")
    api.add_argument("--storage", type=Path, default=Path("storage"))
    api.add_argument("--records-path", default="")
    api.add_argument("--content-field", default="content")
    api.add_argument("--title-field", default="title")
    api.add_argument("--id-field", default="id")
    api.add_argument("--next-field", default="")
    api.add_argument("--max-pages", type=int, default=100)
    api.add_argument("--max-records", type=int, default=10000)
    api.add_argument("--rate-limit", type=float, default=1.0)
    api.add_argument("--retries", type=int, default=2)
    api.add_argument("--timeout", type=float, default=20.0)
    api.add_argument("--max-bytes", type=int, default=20 * 1024 * 1024)
    api.add_argument("--header", action="append", default=[], metavar="NAME:VALUE")
    api.add_argument("--license-spdx")

    github = collect_commands.add_parser("github", help="Collect a local or remote Git repository")
    github.add_argument("repository")
    github.add_argument("--storage", type=Path, default=Path("storage"))
    github.add_argument("--git", default="git", dest="git_executable")
    github.add_argument("--ref")
    github.add_argument("--include", action="append", default=[])
    github.add_argument("--exclude", action="append", default=[])
    github.add_argument("--max-files", type=int, default=10000)
    github.add_argument("--max-file-bytes", type=int, default=2 * 1024 * 1024)

    wikipedia = collect_commands.add_parser("wikipedia", help="Collect a local MediaWiki XML dump")
    wikipedia.add_argument("dump", type=Path)
    wikipedia.add_argument("--storage", type=Path, default=Path("storage"))
    wikipedia.add_argument("--namespace", type=int, default=0)
    wikipedia.add_argument("--max-pages", type=int)
    wikipedia.add_argument("--start-after-title")
    wikipedia.add_argument("--include-redirects", action="store_true")
    wikipedia.add_argument("--language")
    wikipedia.add_argument("--license-spdx", default="CC-BY-SA-4.0")

    pdf = collect_commands.add_parser("pdf", help="Extract text from local PDF files")
    pdf.add_argument("path", type=Path)
    pdf.add_argument("--storage", type=Path, default=Path("storage"))
    pdf.add_argument("--no-recursive", action="store_true")
    pdf.add_argument("--password")
    pdf.add_argument("--max-pages", type=int)
    pdf.add_argument("--max-file-bytes", type=int, default=100 * 1024 * 1024)
    pdf.add_argument("--language")
    pdf.add_argument("--license-spdx")

    web = collect_commands.add_parser("web", help="Collect static HTML")
    source = web.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", help="Collect one URL")
    source.add_argument("--domain", help="Crawl one domain")
    source.add_argument("--sitemap", help="Collect URLs listed by a sitemap")
    source.add_argument("--resume", metavar="RUN_ID", help="Resume a paused crawl")
    web.add_argument("--storage", type=Path, default=Path("storage"))
    web.add_argument("--include", action="append", default=[], help="Include path glob")
    web.add_argument("--exclude", action="append", default=[], help="Exclude path glob")
    web.add_argument("--max-pages", type=int, default=1000)
    web.add_argument("--max-depth", type=int, default=20)
    web.add_argument(
        "--rate-limit", type=float, default=1.0, metavar="REQUESTS_PER_SECOND"
    )
    web.add_argument("--retries", type=int, default=2)
    web.add_argument("--timeout", type=float, default=20.0)
    web.add_argument("--max-bytes", type=int, default=10 * 1024 * 1024)
    web.add_argument(
        "--user-agent", default="ChimeraBot/1.0 (+local-knowledge-collector)"
    )
    web.add_argument("--ignore-robots", action="store_true")
    web.add_argument("--include-subdomains", action="store_true")
    web.add_argument("--no-sitemap-discovery", action="store_true")
    web.add_argument("--max-sitemaps", type=int, default=100)

    ocr = collect_commands.add_parser("ocr", help="Ingest images and OCR annotations")
    ocr.add_argument("path", type=Path)
    ocr.add_argument("--storage", type=Path, default=Path("storage"))
    ocr.add_argument("--no-recursive", action="store_true")
    ocr.add_argument("--engine", choices=("sidecar", "tesseract"), default="sidecar")
    ocr.add_argument("--sidecar", type=Path, help="Explicit sidecar for a single image")
    ocr.add_argument("--language", default="eng", help="Tesseract language code")
    ocr.add_argument("--psm", type=int, help="Optional Tesseract page segmentation mode")

    stt = collect_commands.add_parser("stt", help="Ingest audio and timestamped transcripts")
    stt.add_argument("path", type=Path)
    stt.add_argument("--storage", type=Path, default=Path("storage"))
    stt.add_argument("--no-recursive", action="store_true")
    stt.add_argument("--engine", choices=("sidecar", "faster-whisper"), default="sidecar")
    stt.add_argument("--sidecar", type=Path, help="Explicit sidecar for a single audio file")
    stt.add_argument("--model", default="small", help="faster-whisper model name or path")
    stt.add_argument("--device", default="auto")
    stt.add_argument("--compute-type", default="int8")
    stt.add_argument("--language", help="Optional forced transcription language")
    stt.add_argument("--beam-size", type=int, default=5)
    stt.add_argument("--no-vad", action="store_true")

    vision = collect_commands.add_parser(
        "vision", help="Ingest images with structured vision annotations"
    )
    vision.add_argument("path", type=Path)
    vision.add_argument("--storage", type=Path, default=Path("storage"))
    vision.add_argument("--no-recursive", action="store_true")
    vision.add_argument("--sidecar", type=Path, help="Explicit sidecar for a single image")

    video = collect_commands.add_parser(
        "video", help="Ingest video, frames, transcripts, and temporal annotations"
    )
    video.add_argument("path", type=Path)
    video.add_argument("--storage", type=Path, default=Path("storage"))
    video.add_argument("--no-recursive", action="store_true")
    video.add_argument("--sidecar", type=Path, help="Explicit sidecar for a single video")
    video.add_argument("--ffmpeg", default="ffmpeg")
    video.add_argument("--ffprobe", default="ffprobe")
    video.add_argument("--frame-interval-ms", type=int, default=1000)
    video.add_argument("--max-frames", type=int, default=1000)
    video.add_argument("--alignment-tolerance-ms", type=int, default=750)

    compile_command = commands.add_parser("compile", help="Compile vault data into datasets")
    compile_commands = compile_command.add_subparsers(
        dest="compiler", required=True
    )
    text = compile_commands.add_parser("text", help="Compile a text dataset recipe")
    text.add_argument("recipe", type=Path)
    text.add_argument("--storage", type=Path, default=Path("storage"))
    text.add_argument(
        "--format",
        choices=sorted(SUPPORTED_FORMATS),
        help="Override recipe.output.format for this compilation",
    )
    tts = compile_commands.add_parser("tts", help="Generate and compile a TTS dataset")
    tts.add_argument("recipe", type=Path)
    tts.add_argument("--storage", type=Path, default=Path("storage"))
    vision_compile = compile_commands.add_parser(
        "vision", help="Compile structured vision annotations"
    )
    vision_compile.add_argument("recipe", type=Path)
    vision_compile.add_argument("--storage", type=Path, default=Path("storage"))
    video_compile = compile_commands.add_parser(
        "video", help="Compile temporal video annotations"
    )
    video_compile.add_argument("recipe", type=Path)
    video_compile.add_argument("--storage", type=Path, default=Path("storage"))

    vault = commands.add_parser("vault", help="Inspect the knowledge vault")
    vault_commands = vault.add_subparsers(dest="vault_command", required=True)
    list_command = vault_commands.add_parser("list", help="List canonical documents")
    list_command.add_argument("--storage", type=Path, default=Path("storage"))
    show_command = vault_commands.add_parser("show", help="Show one document and provenance")
    show_command.add_argument("document_id")
    show_command.add_argument("--storage", type=Path, default=Path("storage"))

    dataset = commands.add_parser("dataset", help="Inspect compiled datasets")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    dataset_list = dataset_commands.add_parser("list", help="List datasets")
    dataset_list.add_argument("--storage", type=Path, default=Path("storage"))
    dataset_show = dataset_commands.add_parser("show", help="Show a dataset and sample audit")
    dataset_show.add_argument("dataset_id")
    dataset_show.add_argument("--storage", type=Path, default=Path("storage"))

    index_command = commands.add_parser("index", help="Build and verify replaceable indexes")
    index_commands = index_command.add_subparsers(dest="index_command", required=True)
    index_build = index_commands.add_parser("build", help="Build the derived vector index")
    index_build.add_argument("profile", type=Path)
    index_build.add_argument("--storage", type=Path, default=Path("storage"))
    index_build.add_argument("--force", action="store_true")
    index_verify = index_commands.add_parser("verify", help="Verify index integrity and freshness")
    index_verify.add_argument("profile", type=Path)
    index_verify.add_argument("--storage", type=Path, default=Path("storage"))

    dedup = commands.add_parser("dedup", help="Benchmark and review near-duplicate candidates")
    dedup_commands = dedup.add_subparsers(dest="dedup_command", required=True)
    dedup_benchmark = dedup_commands.add_parser("benchmark", help="Evaluate a dedup profile")
    dedup_benchmark.add_argument("profile", type=Path)
    dedup_benchmark.add_argument("corpus", type=Path)
    dedup_benchmark.add_argument("--storage", type=Path, default=Path("storage"))
    dedup_scan = dedup_commands.add_parser("scan", help="Generate reviewable duplicate candidates")
    dedup_scan.add_argument("profile", type=Path)
    dedup_scan.add_argument("--storage", type=Path, default=Path("storage"))
    dedup_scan.add_argument("--benchmark", type=Path, help="Require this benchmark corpus to pass")
    dedup_scan.add_argument("--rebuild-index", action="store_true")
    dedup_runs = dedup_commands.add_parser("runs", help="List dedup scan runs")
    dedup_runs.add_argument("--storage", type=Path, default=Path("storage"))
    dedup_runs.add_argument("--limit", type=int, default=100)
    dedup_list = dedup_commands.add_parser("list", help="List candidates from a scan")
    dedup_list.add_argument("--storage", type=Path, default=Path("storage"))
    dedup_list.add_argument("--run-id")
    dedup_list.add_argument(
        "--decision", choices=("pending", "duplicate", "not_duplicate")
    )
    dedup_list.add_argument("--limit", type=int, default=100)
    dedup_show = dedup_commands.add_parser("show", help="Show candidate evidence and review history")
    dedup_show.add_argument("pair_id")
    dedup_show.add_argument("--storage", type=Path, default=Path("storage"))
    dedup_review = dedup_commands.add_parser("review", help="Record a human adjudication")
    dedup_review.add_argument("pair_id")
    dedup_review.add_argument(
        "--decision", required=True, choices=("pending", "duplicate", "not_duplicate")
    )
    dedup_review.add_argument("--canonical", dest="canonical_document_id")
    dedup_review.add_argument("--reviewer", required=True)
    dedup_review.add_argument("--note", default="")
    dedup_review.add_argument("--storage", type=Path, default=Path("storage"))

    relation = commands.add_parser("relation", help="Build and inspect versioned relation assertions")
    relation_commands = relation.add_subparsers(dest="relation_command", required=True)
    relation_rebuild = relation_commands.add_parser("rebuild", help="Rebuild relation evidence from vault producers")
    relation_rebuild.add_argument(
        "--producer", choices=("all", "reviewed_duplicates", "vault_lineage"), default="all"
    )
    relation_rebuild.add_argument("--storage", type=Path, default=Path("storage"))
    relation_runs = relation_commands.add_parser("runs", help="List relation producer runs")
    relation_runs.add_argument("--limit", type=int, default=100)
    relation_runs.add_argument("--storage", type=Path, default=Path("storage"))
    relation_list = relation_commands.add_parser("list", help="List relation assertions")
    relation_list.add_argument("--predicate")
    relation_list.add_argument("--include-inactive", action="store_true")
    relation_list.add_argument("--limit", type=int, default=100)
    relation_list.add_argument("--storage", type=Path, default=Path("storage"))
    relation_show = relation_commands.add_parser("show", help="Show relation evidence and history")
    relation_show.add_argument("relation_id")
    relation_show.add_argument("--storage", type=Path, default=Path("storage"))

    graph = commands.add_parser("graph", help="Admit, build, and verify derived graph projections")
    graph_commands = graph.add_subparsers(dest="graph_command", required=True)
    graph_admit = graph_commands.add_parser("admit", help="Evaluate the knowledge-graph admission gate")
    graph_admit.add_argument("--storage", type=Path, default=Path("storage"))
    graph_build = graph_commands.add_parser("build", help="Build a derived graph after admission")
    graph_build.add_argument("--storage", type=Path, default=Path("storage"))
    graph_verify = graph_commands.add_parser("verify", help="Verify a graph projection")
    graph_verify.add_argument("graph_id")
    graph_verify.add_argument("--storage", type=Path, default=Path("storage"))

    embedding = commands.add_parser("embedding", help="Admit model-backed embedding profiles")
    embedding_commands = embedding.add_subparsers(dest="embedding_command", required=True)
    embedding_admit = embedding_commands.add_parser(
        "admit", help="Benchmark a local model against an explicit baseline"
    )
    embedding_admit.add_argument("target_profile", type=Path)
    embedding_admit.add_argument("corpus", type=Path)
    embedding_admit.add_argument("--baseline", required=True, type=Path)
    embedding_admit.add_argument("--storage", type=Path, default=Path("storage"))
    embedding_list = embedding_commands.add_parser("list", help="List embedding admissions")
    embedding_list.add_argument("--limit", type=int, default=100)
    embedding_list.add_argument("--storage", type=Path, default=Path("storage"))

    job = commands.add_parser("job", help="Run resumable local operations")
    job_commands = job.add_subparsers(dest="job_command", required=True)
    job_start = job_commands.add_parser("start", help="Create and run one local job")
    job_start.add_argument(
        "kind", choices=("embedding-admit", "index-build", "relation-rebuild", "graph-build", "doctor")
    )
    job_start.add_argument("--profile", type=Path)
    job_start.add_argument("--target-profile", type=Path)
    job_start.add_argument("--baseline-profile", type=Path)
    job_start.add_argument("--corpus", type=Path)
    job_start.add_argument("--producer", choices=("all", "reviewed_duplicates", "vault_lineage"), default="all")
    job_start.add_argument("--force", action="store_true")
    job_start.add_argument("--storage", type=Path, default=Path("storage"))
    job_list = job_commands.add_parser("list", help="List local jobs")
    job_list.add_argument("--status", choices=("pending", "running", "completed", "failed"))
    job_list.add_argument("--limit", type=int, default=100)
    job_list.add_argument("--storage", type=Path, default=Path("storage"))
    job_show = job_commands.add_parser("show", help="Show one local job")
    job_show.add_argument("job_id")
    job_show.add_argument("--storage", type=Path, default=Path("storage"))
    job_resume = job_commands.add_parser("resume", help="Resume a pending or failed job")
    job_resume.add_argument("job_id")
    job_resume.add_argument("--storage", type=Path, default=Path("storage"))

    publish = commands.add_parser("publish", help="Compile a publication from the Knowledge Vault")
    publish.add_argument("recipe", type=Path)
    publish.add_argument("--storage", type=Path, default=Path("storage"))

    doctor = commands.add_parser("doctor", help="Audit vault and derived-state integrity")
    doctor.add_argument("--storage", type=Path, default=Path("storage"))

    evaluation = commands.add_parser(
        "evaluation", help="Manage authoritative held-out evaluation items"
    )
    evaluation_commands = evaluation.add_subparsers(
        dest="evaluation_command", required=True
    )
    evaluation_import = evaluation_commands.add_parser(
        "import", help="Register strict evaluation-item JSONL"
    )
    evaluation_import.add_argument("corpus", type=Path)
    evaluation_import.add_argument("--storage", type=Path, default=Path("storage"))
    evaluation_list = evaluation_commands.add_parser("list", help="List evaluation items")
    evaluation_list.add_argument("--storage", type=Path, default=Path("storage"))
    evaluation_snapshot = evaluation_commands.add_parser(
        "snapshot", help="Freeze current evaluation membership"
    )
    evaluation_snapshot.add_argument("--storage", type=Path, default=Path("storage"))
    evaluation_export = evaluation_commands.add_parser(
        "export", help="Export a deterministic frozen evaluation snapshot"
    )
    evaluation_export.add_argument("snapshot_id")
    evaluation_export.add_argument("--output", type=Path)
    evaluation_export.add_argument("--storage", type=Path, default=Path("storage"))
    evaluation_verify_snapshot = evaluation_commands.add_parser(
        "verify-snapshot", help="Verify frozen snapshot identity and item integrity"
    )
    evaluation_verify_snapshot.add_argument("snapshot_id")
    evaluation_verify_snapshot.add_argument("--storage", type=Path, default=Path("storage"))
    evaluation_verify_release = evaluation_commands.add_parser(
        "verify-release", help="Verify evaluation release files and snapshot binding"
    )
    evaluation_verify_release.add_argument("manifest", type=Path)
    evaluation_verify_release.add_argument("--storage", type=Path, default=Path("storage"))
    evaluation_integrity = evaluation_commands.add_parser(
        "integrity", help="Verify all evaluation items and snapshots"
    )
    evaluation_integrity.add_argument("--storage", type=Path, default=Path("storage"))

    commands.add_parser("version", help="Print the Chimera version")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "version":
        print(json.dumps({"version": __version__}, indent=2))
        return
    storage = StorageConfig(args.storage.resolve())
    if args.command == "evaluation":
        evaluation_vault = EvaluationVault(storage)
        if args.evaluation_command == "import":
            items: list[EvalItem] = []
            try:
                for line_number, line in enumerate(
                    args.corpus.read_text(encoding="utf-8").splitlines(), 1
                ):
                    if line.strip():
                        items.append(EvalItem.from_dict(json.loads(line)))
                records = evaluation_vault.register_many(items)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                raise SystemExit(f"Evaluation corpus import failed: {exc}") from exc
            print(json.dumps({"registered": len(records), "items": records}, indent=2, ensure_ascii=False))
            return
        if args.evaluation_command == "list":
            print(json.dumps(evaluation_vault.list_items(), indent=2, ensure_ascii=False))
            return
        if args.evaluation_command == "snapshot":
            print(json.dumps(evaluation_vault.create_snapshot(), indent=2, ensure_ascii=False))
            return
        if args.evaluation_command == "export":
            output = args.output.resolve() if args.output is not None else None
            print(
                json.dumps(
                    evaluation_vault.export_snapshot(args.snapshot_id, output_root=output),
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return
        if args.evaluation_command == "verify-snapshot":
            report = evaluation_vault.verify_snapshot(args.snapshot_id)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            raise SystemExit(0 if report["status"] == "pass" else 2)
        if args.evaluation_command == "verify-release":
            report = evaluation_vault.verify_release(args.manifest)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            raise SystemExit(0 if report["status"] == "pass" else 2)
        if args.evaluation_command == "integrity":
            report = evaluation_vault.verify_integrity()
            print(json.dumps(report, indent=2, ensure_ascii=False))
            raise SystemExit(0 if report["status"] == "pass" else 2)
        raise SystemExit("Unsupported evaluation command")
    vault = KnowledgeVault(storage)

    if args.command == "publish":
        try:
            recipe = load_publication_recipe(args.recipe)
            provider = provider_from_environment(
                recipe.provider, max_retries=recipe.generation_max_retries
            )
            run = PublicationPipeline(storage, provider).publish(args.recipe)
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(str(exc)) from exc
        from dataclasses import asdict
        print(json.dumps(asdict(run), indent=2, ensure_ascii=False))
        return

    if args.command == "collect" and args.collector == "files":
        report = vault.ingest_path(args.path, recursive=not args.no_recursive)
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "rss":
        if args.max_entries <= 0:
            raise SystemExit("--max-entries must be greater than zero")
        try:
            report = RSSCollector(
                vault,
                RSSCollectorOptions(
                    requests_per_second=args.rate_limit,
                    retries=args.retries,
                    timeout=args.timeout,
                    max_bytes=args.max_bytes,
                    max_entries=args.max_entries,
                ),
            ).collect(args.url)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "api":
        if args.max_pages <= 0 or args.max_records <= 0:
            raise SystemExit("--max-pages and --max-records must be greater than zero")
        headers: list[tuple[str, str]] = []
        for raw_header in args.header:
            if ":" not in raw_header:
                raise SystemExit("--header must use NAME:VALUE")
            name, value = raw_header.split(":", 1)
            if not name.strip():
                raise SystemExit("--header name cannot be empty")
            headers.append((name.strip(), value.strip()))
        try:
            report = APICollector(
                vault,
                APICollectorOptions(
                    records_path=args.records_path,
                    content_field=args.content_field,
                    title_field=args.title_field,
                    id_field=args.id_field,
                    next_field=args.next_field,
                    max_pages=args.max_pages,
                    max_records=args.max_records,
                    requests_per_second=args.rate_limit,
                    retries=args.retries,
                    timeout=args.timeout,
                    max_bytes=args.max_bytes,
                    headers=tuple(headers),
                    license_spdx=args.license_spdx,
                ),
            ).collect(args.url)
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "github":
        if args.max_files <= 0 or args.max_file_bytes <= 0:
            raise SystemExit("--max-files and --max-file-bytes must be greater than zero")
        try:
            report = GitRepositoryCollector(
                vault,
                GitRepositoryOptions(
                    git_executable=args.git_executable,
                    include=tuple(args.include),
                    exclude=tuple(args.exclude),
                    max_files=args.max_files,
                    max_file_bytes=args.max_file_bytes,
                    ref=args.ref,
                ),
            ).collect(args.repository)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "wikipedia":
        if args.max_pages is not None and args.max_pages <= 0:
            raise SystemExit("--max-pages must be greater than zero")
        try:
            report = WikipediaDumpCollector(
                vault,
                WikipediaDumpOptions(
                    namespace=args.namespace,
                    max_pages=args.max_pages,
                    start_after_title=args.start_after_title,
                    skip_redirects=not args.include_redirects,
                    language=args.language,
                    license_spdx=args.license_spdx,
                ),
            ).collect(args.dump)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "pdf":
        if args.max_pages is not None and args.max_pages <= 0:
            raise SystemExit("--max-pages must be greater than zero")
        if args.max_file_bytes <= 0:
            raise SystemExit("--max-file-bytes must be greater than zero")
        try:
            report = PDFCollector(
                vault,
                PDFCollectorOptions(
                    recursive=not args.no_recursive,
                    password=args.password,
                    max_pages=args.max_pages,
                    max_file_bytes=args.max_file_bytes,
                    language=args.language,
                    license_spdx=args.license_spdx,
                ),
            ).collect(args.path)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "ocr":
        if args.sidecar and not args.path.expanduser().is_file():
            raise SystemExit("--sidecar can only be used when path is one image file")
        try:
            engine = (
                SidecarOCREngine(args.sidecar)
                if args.engine == "sidecar"
                else TesseractOCREngine(language=args.language, psm=args.psm)
            )
            report = OCRCollector(vault, engine).collect(
                args.path, recursive=not args.no_recursive
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "stt":
        if args.sidecar and not args.path.expanduser().is_file():
            raise SystemExit("--sidecar can only be used when path is one audio file")
        if args.beam_size <= 0:
            raise SystemExit("--beam-size must be greater than zero")
        try:
            engine = (
                SidecarSTTEngine(args.sidecar)
                if args.engine == "sidecar"
                else FasterWhisperSTTEngine(
                    model=args.model,
                    device=args.device,
                    compute_type=args.compute_type,
                    language=args.language,
                    beam_size=args.beam_size,
                    vad_filter=not args.no_vad,
                )
            )
            report = STTCollector(vault, engine).collect(
                args.path, recursive=not args.no_recursive
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "vision":
        if args.sidecar and not args.path.expanduser().is_file():
            raise SystemExit("--sidecar can only be used when path is one image file")
        try:
            report = VisionCollector(vault, SidecarVisionEngine(args.sidecar)).collect(
                args.path, recursive=not args.no_recursive
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "video":
        if args.sidecar and not args.path.expanduser().is_file():
            raise SystemExit("--sidecar can only be used when path is one video file")
        if args.frame_interval_ms <= 0:
            raise SystemExit("--frame-interval-ms must be greater than zero")
        if args.max_frames <= 0:
            raise SystemExit("--max-frames must be greater than zero")
        if args.alignment_tolerance_ms < 0:
            raise SystemExit("--alignment-tolerance-ms cannot be negative")
        try:
            report = VideoCollector(
                vault,
                SidecarVideoEngine(args.sidecar),
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
                frame_interval_ms=args.frame_interval_ms,
                max_frames=args.max_frames,
                alignment_tolerance_ms=args.alignment_tolerance_ms,
            ).collect(args.path, recursive=not args.no_recursive)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed else 0)

    if args.command == "collect" and args.collector == "web":
        if args.max_pages <= 0:
            raise SystemExit("--max-pages must be greater than zero")
        options = WebCollectorOptions(
            includes=tuple(args.include),
            excludes=tuple(args.exclude),
            max_pages=args.max_pages,
            max_depth=args.max_depth,
            requests_per_second=args.rate_limit,
            retries=args.retries,
            timeout=args.timeout,
            max_bytes=args.max_bytes,
            user_agent=args.user_agent,
            respect_robots=not args.ignore_robots,
            include_subdomains=args.include_subdomains,
            discover_sitemaps=not args.no_sitemap_discovery,
            max_sitemaps=args.max_sitemaps,
        )
        collector = WebCollector(vault, options)
        if args.resume:
            report = collector.resume(args.resume)
        elif args.url:
            report = collector.collect_single(args.url)
        elif args.domain:
            report = collector.collect_domain(args.domain)
        else:
            report = collector.collect_sitemap(args.sitemap)
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(1 if report.failed or report.status == "completed_with_errors" else 0)

    if args.command == "compile" and args.compiler == "text":
        try:
            recipe = load_recipe(args.recipe)
            if args.format:
                recipe = replace(recipe, output=replace(recipe.output, format=args.format))
            report = TextDatasetCompiler(vault).compile(recipe)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.sample_count else 2)

    if args.command == "compile" and args.compiler == "tts":
        try:
            report = TTSDatasetCompiler(vault).compile(load_tts_recipe(args.recipe))
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.sample_count else 2)

    if args.command == "compile" and args.compiler == "vision":
        try:
            report = VisionDatasetCompiler(vault).compile(load_vision_recipe(args.recipe))
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.sample_count else 2)

    if args.command == "compile" and args.compiler == "video":
        try:
            report = VideoDatasetCompiler(vault).compile(load_video_recipe(args.recipe))
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.sample_count else 2)

    if args.command == "vault" and args.vault_command == "list":
        documents = vault.list_documents()
        compact = [
            {
                "id": item["id"],
                "title": item["title"],
                "media_type": item["media_type"],
                "source_count": item["source_count"],
            }
            for item in documents
        ]
        print(json.dumps(compact, indent=2, ensure_ascii=False))
        return

    if args.command == "vault" and args.vault_command == "show":
        document = vault.get_document(args.document_id)
        if document is None:
            raise SystemExit(f"Document not found: {args.document_id}")
        print(json.dumps(document, indent=2, ensure_ascii=False))
        return

    if args.command == "dataset" and args.dataset_command == "list":
        datasets = vault.list_datasets()
        compact = [
            {
                "id": item["id"],
                "name": item["name"],
                "task": item["task"],
                "version": item["version"],
                "sample_count": item["sample_count"],
                "quality_score": item["quality_score"],
                "output_format": item["output_format"],
            }
            for item in datasets
        ]
        print(json.dumps(compact, indent=2, ensure_ascii=False))
        return

    if args.command == "dataset" and args.dataset_command == "show":
        dataset_payload = vault.get_dataset(args.dataset_id)
        if dataset_payload is None:
            raise SystemExit(f"Dataset not found: {args.dataset_id}")
        print(json.dumps(dataset_payload, indent=2, ensure_ascii=False))
        return

    if args.command == "embedding" and args.embedding_command == "admit":
        try:
            report = EmbeddingAdmissionService(vault).admit(
                load_semantic_profile(args.target_profile),
                load_semantic_profile(args.baseline),
                args.corpus,
            )
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.passed else 3)

    if args.command == "embedding" and args.embedding_command == "list":
        try:
            payload = EmbeddingAdmissionService(vault).list(limit=args.limit)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "doctor":
        report = DoctorService(vault).run()
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.healthy else 5)

    if args.command == "job":
        service = JobService(vault)
        if args.job_command == "list":
            try:
                payload = service.list(status=args.status, limit=args.limit)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return
        if args.job_command == "show":
            payload = service.get(args.job_id)
            if payload is None:
                raise SystemExit(f"Job not found: {args.job_id}")
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return
        if args.job_command == "resume":
            try:
                payload = service.resume(args.job_id)
            except (OSError, RuntimeError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return
        kind = args.kind.replace("-", "_")
        if kind == "embedding_admit":
            if not args.target_profile or not args.baseline_profile or not args.corpus:
                raise SystemExit("embedding-admit requires --target-profile, --baseline-profile, and --corpus")
            job_payload = {
                "target_profile": str(args.target_profile.resolve()),
                "baseline_profile": str(args.baseline_profile.resolve()),
                "corpus": str(args.corpus.resolve()),
            }
        elif kind == "index_build":
            if not args.profile:
                raise SystemExit("index-build requires --profile")
            job_payload = {"profile": str(args.profile.resolve()), "force": args.force}
        elif kind == "relation_rebuild":
            job_payload = {"producer": args.producer}
        else:
            job_payload = {}
        created = service.create(kind, job_payload)
        try:
            payload = service.run(str(created["id"]))
        except (OSError, RuntimeError, ValueError) as exc:
            failed = service.get(str(created["id"]))
            print(json.dumps(failed, indent=2, ensure_ascii=False))
            raise SystemExit(str(exc)) from exc
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "index":
        try:
            profile = load_semantic_profile(args.profile)
            service = SemanticIndexService(vault)
            if args.index_command == "build":
                payload = service.build(profile, force=args.force).to_dict()
                print(json.dumps(payload, indent=2, ensure_ascii=False))
                return
            verification = service.verify(profile)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(verification.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if verification.valid and verification.current else 2)

    if args.command == "dedup" and args.dedup_command == "benchmark":
        try:
            report = SemanticDedupService(vault).benchmark(
                load_semantic_profile(args.profile), args.corpus
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.passed else 3)

    if args.command == "dedup" and args.dedup_command == "scan":
        try:
            profile = load_semantic_profile(args.profile)
            benchmark_payload = None
            if args.benchmark:
                benchmark = SemanticDedupService(vault).benchmark(profile, args.benchmark)
                benchmark_payload = benchmark.to_dict()
                if not benchmark.passed:
                    print(json.dumps({"benchmark": benchmark_payload}, indent=2, ensure_ascii=False))
                    raise SystemExit(3)
            scan = SemanticDedupService(vault).scan(
                profile, rebuild_index=args.rebuild_index
            )
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(str(exc)) from exc
        output = {"scan": scan.to_dict()}
        if benchmark_payload is not None:
            output["benchmark"] = benchmark_payload
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return

    if args.command == "dedup" and args.dedup_command == "runs":
        try:
            payload = SemanticDedupService(vault).list_runs(limit=args.limit)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "dedup" and args.dedup_command == "list":
        try:
            payload = SemanticDedupService(vault).list_candidates(
                run_id=args.run_id, decision=args.decision, limit=args.limit
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "dedup" and args.dedup_command == "show":
        payload = SemanticDedupService(vault).get_candidate(args.pair_id)
        if payload is None:
            raise SystemExit(f"Dedup pair not found: {args.pair_id}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "dedup" and args.dedup_command == "review":
        try:
            payload = SemanticDedupService(vault).review(
                args.pair_id,
                decision=args.decision,
                canonical_document_id=args.canonical_document_id,
                reviewer=args.reviewer,
                note=args.note,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "relation" and args.relation_command == "rebuild":
        try:
            service = RelationService(vault)
            reports = service.rebuild_all() if args.producer == "all" else [service.rebuild(args.producer)]
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps([item.to_dict() for item in reports], indent=2, ensure_ascii=False))
        return

    if args.command == "relation" and args.relation_command == "runs":
        try:
            payload = RelationService(vault).list_runs(limit=args.limit)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "relation" and args.relation_command == "list":
        try:
            payload = RelationService(vault).list_relations(
                predicate=args.predicate,
                active_only=not args.include_inactive,
                limit=args.limit,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "relation" and args.relation_command == "show":
        payload = RelationService(vault).get_relation(args.relation_id)
        if payload is None:
            raise SystemExit(f"Relation not found: {args.relation_id}")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if args.command == "graph" and args.graph_command == "admit":
        report = GraphService(vault).admit()
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.admitted else 4)

    if args.command == "graph" and args.graph_command == "build":
        try:
            report = GraphService(vault).build()
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return

    if args.command == "graph" and args.graph_command == "verify":
        report = GraphService(vault).verify(args.graph_id)
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        raise SystemExit(0 if report.valid and report.current else 2)

    raise SystemExit("Unsupported command")


if __name__ == "__main__":
    main()
