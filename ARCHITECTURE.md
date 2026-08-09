# Architecture

## Product boundary

Chimera v2 1.0 is the locked **local-first multimodal acquisition system, reproducible knowledge vault, and recipe-based dataset compiler**. Chimera Publisher is a separate consumer introduced in 1.1.0a1.

```text
Files / PDF / Web / RSS / API / Git / Wikipedia / Image / Audio / Video
                                  │
                                  ▼
                         MULTI-SOURCE COLLECTOR
                                  │
                         raw bytes + metadata
                                  │
                                  ▼
                           KNOWLEDGE VAULT
                  Raw → Normalized → Chunked → Indexed
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
          RECIPE DATASET COMPILERS      PUBLICATION COMPILER
        Text / Vision / Audio / Video    PublicationDocument
                    │                           │
                    ▼                           ▼
       JSONL + Dataset Manifest      Markdown / later renderers
                    │                           │
                    └─────────────┬─────────────┘
                                  ▼
          Benchmark → Reviewable Dedup → Relations → Graph Projection
```

The 1.0 boundary ends at verified local artifacts. UI, RAG, model training, ANN services, graph servers, and distributed workers are downstream products.

## Authority model

```text
storage/
├── raw/          immutable original document/API/feed bytes
├── normalized/   normalized canonical document text
├── assets/       immutable original image/audio/video bytes
├── derived/      annotations, frames, generated media, benchmark and graph artifacts
├── exports/      dataset JSONL and manifests
├── indexes/      disposable vector indexes and manifests
└── vault.db      authoritative metadata, state, provenance, lineage, review, and relations
```

SQLite is authoritative for identity and structured state. Content-addressed files are authoritative for bytes. Vector indexes and graph files are derived projections and may be deleted and rebuilt.

## Universal contracts

- `Source`: stable acquisition identity and mutable current locator/metadata.
- `Document`: canonical normalized textual knowledge identified by normalized checksum.
- `Asset`: canonical byte identity identified by checksum.
- `AssetRepresentation`: raw or derived physical representation of an asset.
- `Chunk`: exact source range under an immutable chunk profile.
- `DatasetSample`: task-neutral sample linked to document/chunk/asset/annotation evidence.
- `EvalItem`: immutable, governed, explicitly held-out evaluation record with task/language/modality metadata. It belongs only to Evaluation Vault and is never a training sample authority.
- `RelationAssertion`: stable semantic edge.
- `RelationEvidence`: producer-specific, versioned evidence supporting an assertion.

Source identity is stable across observations. For example, a Git file uses repository + relative path rather than commit as its source identity; commit remains observation provenance. A Wikipedia page uses site + page identity rather than dump checksum; dump and revision remain observation evidence.

## Collection contracts

Collectors acquire bytes; parsers interpret them. They are separate components.

- Web crawler: persistent queue, retry, rate limit, robots policy, scope, canonical URL, resume, conditional requests, and change tracking.
- RSS/API: bounded HTTP responses, stable record identity, and no persistence of request secrets.
- Git: explicit `git` subprocess arguments, no shell execution, bounded file count/size, commit provenance, and UTF-8 text-only ingestion.
- Wikipedia: streaming XML parsing and streaming dump checksum; compressed dumps are not loaded fully into memory.
- PDF: explicit optional `pypdf` adapter; original PDF remains immutable.
- OCR/STT/Vision/Video: original media plus immutable structured observation evidence.

## Publisher boundary

Publisher reads a stable vault snapshot and produces a canonical `PublicationDocument`. Renderers never consume raw provider output directly. P3 adds license-aware evidence selection, domain/quality filtering, deterministic relevance ranking with one broadened recovery attempt, locally validated structured generation, per-claim evidence/numeric verification, deterministic editorial gates, and derived Markdown/HTML/DOCX/PDF/EPUB plus product packaging. `PRODUCT.zip` exposes only sanitized public provenance; exact locators and canonical audit payloads are isolated in a separate private `AUDIT.zip`.

```text
PublicationRecipe
    → selected vault snapshot
    → deterministic chunks
    → OutlinePlan
    → evidence per section
    → structured section draft
    → PublicationDocument
    → renderer + manifest
```

Golden tests keep `FakeProvider` offline and deterministic. Release audits can use request-bound `RecordedProvider` fixtures, while the same protocol is exercised over real HTTP through `OpenAICompatibleProvider`. The adapter validates JSON locally, retries bounded schema failures, supports bearer-auth remote endpoints and no-auth local endpoints, and excludes secrets/private endpoint metadata from public artifacts. Vendor-specific endpoint behavior remains an operator deployment admission, not a source-release claim.

Stable publication identity includes the canonical recipe fingerprint, vault snapshot, provider fingerprint, Chimera version, and Publisher prompt contract. Machine-local paths and wall-clock timestamps are excluded. `publication.json` is canonical; all reader formats are derived artifacts.

## Epistemic behavior: uncertainty plus recovery

Chimera does not train a model to answer every unsupported question with a flat refusal. Missing or conflicting knowledge is an epistemic state that selects a recovery action. The intended policy is:

```text
verified evidence -> answer
partial evidence  -> answer supported portion + identify gap
missing evidence  -> retrieve/search when a permitted tool exists
ambiguous request -> ask only for information required to proceed
conflict          -> explain competing evidence, dates, and confidence
no recovery path  -> state the limitation + useful next step
```

Persona may change the wording of this behavior but must not change the evidence state, factual claims, or tool-permission decision. Future Dataset Factory releases should encode `epistemic_state`, `recovery_action`, and evidence references separately from persona style.

## Deduplication and model admission

Exact and normalized hashes occur at ingestion. Near-duplicate detection is a separate review workflow:

```text
Vault snapshot → Embedding provider → Replaceable exact index
              → Candidate scoring → Human decision
```

Built-in lexical providers are deterministic baselines. `local_token_vectors_v1` loads an explicit local `chimera.token_vectors.v1` model artifact, verifies its SHA-256 checksum, mean-pools token vectors, and never downloads a model.

A model-backed index is rejected by default until `chimera embedding admit` proves that the target profile:

1. passes its own precision/recall/F1 gates; and
2. meets the configured F1 delta against an explicit lexical baseline on the same corpus.

Model paths do not enter provider or profile identity; model bytes do.

## Dataset reproducibility

Dataset identity includes recipe fingerprint, compiler version, source snapshot, selected observations, output profile, and generator identity. Machine-local executable paths and transient timestamps are excluded from stable identity. Tool/model checksums remain included.

`quality_score` measures structural validity, integrity, uniqueness where applicable, and traceability. It is not certification of semantic correctness, fairness, safety, perceptual quality, or legal compatibility.

## Evaluation Vault and held-out boundary

Evaluation Vault is a dedicated SQLite authority under `storage/evaluation/`. It owns evaluation item identity, immutable membership snapshots, and deterministic JSONL releases. It deliberately has no `datasets` or `dataset_samples` tables; Dataset Factory continues to use the original Vault registry as its only training authority.

An eval item must declare `held_out=true`, task, language, modality, provenance, license status, and governance restricting use to evaluation with `training_allowed=false`. Its identity fingerprints the complete governed record. Snapshot identity fingerprints sorted item identities; release identity fingerprints the frozen snapshot and canonical export contract. Timestamps and filesystem roots are excluded.

Knowledge ingestion and every central dataset materialization/persistence boundary consult a protected exact-content index plus explicit held-out markers. If an Evaluation Vault database exists but cannot be validated, the training boundary fails closed. P4.1 makes no near/semantic matching quality claim; that broader contamination firewall is P4.2.

## Asset and annotation history

One byte checksum maps to one `Asset`; raw/derived roles belong to `AssetRepresentation`. A byte-identical video frame may have several lineages at different timestamps. TTS metadata belongs to each derivation lineage rather than the shared byte representation.

Vision, OCR, STT, and video observations preserve historical rows. Current compilation reads active observations; old datasets retain foreign keys to the exact historical evidence used.

## Relations and graph

Two concrete producers justify the relation abstraction:

1. accepted human duplicate decisions produce `document → duplicate_of → canonical document`;
2. vault provenance produces `document → derived_from_source → source` and `document → has_asset → asset`.

The graph admission gate requires two non-empty successful producers, existing endpoints, active evidence, no conflicting functional predicates, and no `duplicate_of` cycles. Graph JSONL plus manifest is deterministic and registered with independent SQLite checksums.

## Operational state

`operation_jobs` provides persistent operation-level resume for embedding admission, index build, relation rebuild, graph build, and integrity audit. Domain services remain idempotent and deterministic, so resuming a failed process safely re-enters the operation.

`chimera doctor` is read-only. It checks vault schema version, SQLite integrity, foreign keys, document and asset checksums, dataset files/manifests, index artifacts, graph registries, and stale running operations.

## Claim and editorial verification

Section-level evidence is not treated as proof for every claim. Each declared claim is aligned to the strongest retrieved chunk; numeric claims additionally require their numeric values to occur in supporting evidence. Claims must also be reflected in the generated section. Deterministic editorial checks block fabricated personal authority, unsupported guarantee language, raw Markdown headings, and exact duplicate sections. These gates verify traceability/consistency, not upstream truth.

Unknown local files remain `unknown` by default. A recipe may explicitly set `policy.license.assume_local_unknown_internal: true` for controlled internal material; filesystem location alone never implies ownership.

## Safety and non-goals

Chimera 1.0 does not automatically merge or delete knowledge, download models, execute shell strings, bypass web policy by default, infer license compatibility, or claim production-scale serving. It is a verified local compiler foundation, not a hosted platform.
