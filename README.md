# Chimera v2

> **Collect once → Store once → Compile into anything**

Chimera v2 1.0 is the locked local-first core for acquiring multimodal sources, preserving them in a reproducible knowledge vault, and compiling audited datasets through strict recipes. Version 1.1.0a1 begins the separate **Chimera Publisher** product track without changing the 1.0 source-of-truth contracts.

Version 1.4.0a1 activates Phase 4 with the P4.1 Evaluation Vault checkpoint. Held-out evaluation items now have a separate immutable authority and are blocked from Knowledge Library ingestion and Dataset Factory training persistence/materialization.

## What 1.0 includes

### Acquisition

- TXT and Markdown folders;
- PDF text extraction;
- single URL, whole-domain crawl, and sitemap;
- RSS/Atom feeds;
- paginated JSON APIs;
- local or remote Git repositories;
- streaming Wikipedia/MediaWiki XML dumps;
- OCR images, STT audio, structured vision annotations, and timestamped video annotations.

### Vault and compilation

- SQLite metadata, state, provenance, lineage, reviews, relations, and schema migrations;
- immutable content-addressed raw, normalized, asset, and derived storage;
- exact/normalized ingestion deduplication without provenance loss;
- text QA, summary, and SFT datasets;
- OCR/STT, vision, TTS, and temporal video datasets;
- strict recipes, validation, sample audit, JSONL exports, and manifests.

### Intelligence and operations

- benchmarked near-duplicate detection with human review;
- two lexical embedding baselines and two exact replaceable index backends;
- explicit local model-backed token vectors with checksum and baseline admission gates;
- versioned relations and deterministic graph projection;
- persistent resumable local jobs;
- read-only `chimera doctor` integrity audit.

## Installation

Python 3.12 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,pdf]"
```

Optional STT runtime:

```bash
pip install -e ".[stt]"
```

Tesseract, Piper, FFmpeg, FFprobe, and Git are external executables. Chimera never downloads or silently selects their models or binaries.

## Collection examples

```bash
chimera collect files ./knowledge --storage ./storage
chimera collect pdf ./documents --language id --max-file-bytes 104857600 --storage ./storage

chimera collect web --domain https://example.com \
  --include "/articles/*" --exclude "/login/*" \
  --max-pages 10000 --rate-limit 1 --storage ./storage

chimera collect rss https://example.com/feed.xml --storage ./storage

chimera collect api https://api.example.com/v1/articles \
  --records-path data.items --content-field body --title-field title \
  --id-field id --next-field data.next --storage ./storage

chimera collect github https://github.com/example/project.git \
  --include "*.py" --include "*.md" --storage ./storage

chimera collect wikipedia ./enwiki-pages.xml.bz2 \
  --language en --max-pages 100000 --storage ./storage
```

Media ingestion:

```bash
chimera collect ocr ./images --engine sidecar --storage ./storage
chimera collect stt ./audio --engine sidecar --storage ./storage
chimera collect vision ./images --storage ./storage
chimera collect video ./videos --frame-interval-ms 1000 --storage ./storage
```

## Compile datasets

```bash
chimera compile text recipes/indonesian_qa.yaml --storage ./storage
chimera compile vision recipes/image_captioning.yaml --storage ./storage
chimera compile tts recipes/indonesian_tts.yaml --storage ./storage
chimera compile video recipes/video_actions.yaml --storage ./storage
```

Inspect results:

```bash
chimera vault list --storage ./storage
chimera vault show <document-id> --storage ./storage
chimera dataset list --storage ./storage
chimera dataset show <dataset-id> --storage ./storage
```

## Evaluation Vault (P4.1)

Evaluation corpora are strict JSONL records with explicit `held_out=true`, task/language/modality metadata, provenance, license status, and evaluation-only governance.

```bash
chimera evaluation import benchmarks/evaluation_p4_1_acceptance.jsonl --storage ./storage
chimera evaluation list --storage ./storage
chimera evaluation snapshot --storage ./storage
chimera evaluation export <snapshot-id> --storage ./storage
chimera evaluation verify-snapshot <snapshot-id> --storage ./storage
chimera evaluation verify-release <manifest.json> --storage ./storage
chimera evaluation integrity --storage ./storage
```

Evaluation Vault does not replace the Dataset Factory registry. It is authoritative only for held-out evaluation membership and releases. Existing or corrupt evaluation guard state is handled fail-closed at training boundaries.

## Chimera Publisher 1.0

Publisher is a separate consumer of the Knowledge Vault. It does not put e-book logic inside collectors or dataset compilers.

```text
Collector → Knowledge Vault ─┬→ Dataset Compiler
                             └→ Publication Compiler
```

Current Publisher capabilities:

- strict `PublicationRecipe` and canonical `PublicationDocument`;
- deterministic `FakeProvider` for golden tests;
- request-bound `RecordedProvider` for reproducible model-authored release audits;
- configurable OpenAI-compatible production provider adapter for authenticated remote or no-auth local endpoints;
- local structured-JSON validation and retry on malformed/schema-invalid model output;
- domain/topic/quality filtering and deterministic evidence retrieval with broadened-query recovery;
- explicit license gate: unknown local files are **not** inferred as internal unless the recipe opts in; attribution/share-alike/non-commercial obligations propagate into publication outputs;
- per-claim evidence alignment, numeric-claim verification, negation-aware sentence support, claim/content consistency checks, and factual content-to-claim coverage;
- deterministic editorial checks for fabricated personal authority, guarantee language, raw headings, duplication, and repeated boilerplate;
- publication-level quality threshold (`quality.minimum_score`, default 85) that can block a build even when no single hard rule fires;
- Markdown, HTML, DOCX, PDF, and EPUB renderers;
- cover, thumbnail, listing copy, product metadata, public provenance, `PRODUCT.zip`, and separate private `AUDIT.zip`;
- stable run identity derived from recipe, vault snapshot, provider fingerprint, Chimera version, and Publisher contract.

Run the deterministic demo after collecting local documents:

```bash
chimera collect files ./knowledge --storage ./storage
chimera publish recipes/demo-ebook.yaml --storage ./storage
```

The bundled demo explicitly opts to treat unknown local files as internal-use material. That opt-in is for controlled local material only; filesystem location by itself is not proof of ownership or redistribution rights.

For an authenticated remote model endpoint, set a recipe to `generation.provider: openai-compatible` and configure credentials through environment variables (never the recipe or CLI arguments):

```bash
export CHIMERA_LLM_BASE_URL=https://your-compatible-endpoint.example/v1
export CHIMERA_LLM_AUTH_MODE=bearer
export CHIMERA_LLM_API_KEY=...
export CHIMERA_LLM_MODEL=...
chimera publish recipes/your-book.yaml --storage ./storage
```

For a local OpenAI-compatible endpoint that does not require bearer authentication:

```bash
export CHIMERA_LLM_BASE_URL=http://127.0.0.1:11434/v1
export CHIMERA_LLM_AUTH_MODE=none
export CHIMERA_LLM_MODEL=your-local-model
chimera publish recipes/your-book.yaml --storage ./storage
```

`RecordedProvider` is deliberately request-bound: each replay response is tied to the exact schema, request, and evidence fingerprint. It exists for reproducible release/audit runs and is not represented as an external-provider benchmark.

Optional environment controls are `CHIMERA_LLM_TIMEOUT_SECONDS`, `CHIMERA_LLM_MAX_RETRIES`, and `CHIMERA_LLM_JSON_MODE`. Secrets are excluded from provider descriptors, fingerprints, public manifests, and normal error text.

`PRODUCT.zip` contains reader/commercial artifacts plus sanitized public provenance. Full source locators and canonical audit JSON stay in the separate `AUDIT.zip`, preventing local `file://` paths from leaking into a distributable product bundle.

## Near-duplicate review

Benchmark and build a baseline index:

```bash
chimera dedup benchmark profiles/semantic_dedup_baseline.yaml \
  benchmarks/semantic_dedup_smoke.jsonl --storage ./storage

chimera index build profiles/semantic_dedup_baseline.yaml --storage ./storage
chimera dedup scan profiles/semantic_dedup_baseline.yaml \
  --benchmark benchmarks/semantic_dedup_smoke.jsonl --storage ./storage
```

Review a candidate:

```bash
chimera dedup review <pair-id> \
  --decision duplicate --canonical <document-id> \
  --reviewer "reviewer-name" --storage ./storage
```

No dedup command automatically merges or deletes documents.

## Model-backed embedding admission

The bundled example uses an explicit, local `chimera.token_vectors.v1` artifact. It is intentionally small and exists to exercise the admission contract; it is not a general-purpose language model.

```bash
chimera embedding admit \
  profiles/model_backed_example.yaml \
  benchmarks/model_backed_smoke.jsonl \
  --baseline profiles/semantic_dedup_baseline.yaml \
  --storage ./storage

chimera index build profiles/model_backed_example.yaml --storage ./storage
```

The model file lives at `examples/token-vector-model.json`. Every vector must match the declared dimensions. The artifact bytes are fingerprinted, the filesystem path is excluded from stable identity, and changing the model invalidates the profile and prior admission.

## Relations and graph projection

```bash
chimera relation rebuild --producer all --storage ./storage
chimera graph admit --storage ./storage
chimera graph build --storage ./storage
chimera graph verify <graph-id> --storage ./storage
```

Graph files are disposable projections. Vault entities and relation evidence remain authoritative.

## Resumable operations and integrity audit

```bash
chimera job start index-build \
  --profile profiles/semantic_dedup_baseline.yaml --storage ./storage

chimera job list --storage ./storage
chimera job resume <job-id> --storage ./storage

chimera doctor --storage ./storage
```

Jobs resume at an idempotent operation boundary. `doctor` verifies schema, SQLite/FKs, object checksums, datasets, indexes, and graphs.

## Quality boundary

Chimera verifies reproducibility, structural validity, integrity, uniqueness where applicable, and provenance traceability. It does not certify semantic truth, fairness, safety, perceptual media quality, or legal compatibility. License filters are mechanical policy controls, not legal advice.

## Explicit post-1.0 products

ANN serving, distributed workers, a graph query server, RAG, UI, agents, and training runtime are intentionally excluded from the 1.0 compiler. They require separate workloads and admission benchmarks; adding them now would recreate the scope failure that v2 was designed to avoid.

## Verification

```bash
pytest
python -m compileall -q src tests
chimera version
```

The locked 1.0 core retains its independent release acceptance flow. Publisher tests are additive and must pass alongside the existing collector, compiler, multimodal, deduplication, relation, graph, job, and doctor regression suites. Release notes report the exact collected/passed count for each alpha.
