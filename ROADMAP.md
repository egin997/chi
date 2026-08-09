# Roadmap

## Strategic roadmap

- [x] **Phase 1 — Publisher 1.0**: publication product release with evidence, quality, licensing, renderers, public/private packaging, and provider admission.
- [x] **Phase 2 — Knowledge Library 2.0**: multilingual knowledge, lineage, temporal/conflict handling, provenance, governance, integrity, and coverage.
  - [x] 1.2.0rc1 text-scale hardening: >1k document/assertion/chunk acceptance, source-version lineage, multilingual lexical + model-backed retrieval, exact/near/semantic dedup verification, deterministic snapshots, governance/privacy/integrity audit, corruption repair, and snapshot adapters.
  - [x] 1.2.0rc2 multimodal/quality hardening: >1.1k document/chunk acceptance, OCR/STT/vision/video assets and derived lineage, labeled retrieval metrics, semantic dedup quality gates, structured metadata filters, temporal timezone/supersession hardening, asset corruption/recovery, scalable near-dedup candidates, and schema lifecycle regression protection.
  - [x] Final 1.2.0 promotion: exact-candidate regression, deterministic packaging, clean-room reconstruction, and canonical release evidence.
- [x] **Phase 3 — Dataset Factory 2.0**: knowledge/cognitive/persona/language/tool-use/multimodal dataset compilation and release quality. **COMPLETE in 1.3.0; canonical clean-room release evidence required.**
  - [x] **P3.1 — Snapshot-bound dataset release foundation**: Knowledge Library parent lineage, lineage-group deterministic splits, exact source/document split leakage prevention, governance propagation, Vault-backed registry verification, tamper detection, and fixed-clock cross-root reproducibility.
  - [x] **P3.2 — Multilingual + persona compilation**: language-aware generation, persona/content separation, persona fidelity labels, and cross-language balance/coverage acceptance.
  - [x] **P3.3 — Cognitive + uncertainty/recovery datasets**: evidence-derived epistemic states, compact auditable decision labels, ambiguity/conflict/outdated handling, bounded/compositional recovery actions, persona-decision invariance, and anti-hallucination acceptance.
  - [x] **P3.4 — Tool-use trajectories**: capability-derived tool selection, schemas/calls/results, permission/error/retry/fallback trajectories, tool-grounded validation, persona-decision invariance, redaction, and leakage-safe execution traces.
  - [x] **P3.5 — Multimodal training datasets**: snapshot-bound OCR/STT/vision/video samples, frozen sidecar/annotation binding, raw/derived asset lineage, media-governance propagation, shared-asset split grouping, and modality-aware leak checks.
  - [x] **P3.6 — Dataset quality/release hardening**: exact/near/provider-backed semantic contamination firewall, cross-task grouping, structural quality scoring, global mixture/coverage reports, 1,476-sample realistic acceptance, deterministic bundle verification, and final release hardening.
- [ ] **Phase 4 — Evaluation Infrastructure**: **ACTIVE in 1.4.0a1.** Evaluation Vault, contamination firewall, and Eval Factory.
  - [x] **P4.1 — Evaluation Vault + held-out isolation**: immutable eval identity; provenance/license/governance propagation; task/language/modality metadata; explicit `held_out=true`; deterministic snapshots/releases; separate evaluation-only authority; Knowledge Library and Dataset Factory fail-closed guards; deliberate contamination, corrupt-guard, tamper, post-snapshot mutation, and cross-root acceptance.
  - [ ] **P4.2 — Contamination firewall and Eval Factory foundation**: near/semantic held-out matching, evaluation execution contracts, scoring adapters, and result lineage without exposing eval membership to training authorities.
- [ ] **Phase 5 — Training Optimization**: measured data-mixture optimization.
- [ ] **Phase 6 — Cognitive Runtime**: memory, RAG, thinking control, uncertainty recovery, and behavior policies.
- [ ] **Phase 7 — Plugin Runtime**: native tools, MCP compatibility, and permissions.
- [ ] **Phase 8 — Data Flywheel**: eval-driven weakness and knowledge-gap discovery.

**Current roadmap position: Phase 1 complete; Phase 2 complete in 1.2.0; Phase 3 — Dataset Factory 2.0 complete in 1.3.0 with canonical release evidence; Phase 4 — Evaluation Infrastructure ACTIVE, P4.1 accepted in 1.4.0a1, P4.2 next.**

## Historical implementation phases — Chimera v2 1.0 core

### Phase 0 — Legacy isolation
- [x] Build v2 as a separate codebase.
- [ ] Repository-owner action: rotate any old API keys and tag the old repository `legacy-v1`.

### Phase 1 — Core and Vault
- [x] Universal `Source`, `Document`, `Asset`, `Chunk`, and `DatasetSample` contracts.
- [x] Immutable raw/normalized storage, SQLite metadata, provenance, restart-safe state, and ingestion deduplication.

### Phase 2 — Multi-source collection
- [x] TXT/Markdown folders and PDF extraction.
- [x] Single URL, domain crawl, sitemap, robots policy, retry, rate limit, resume, and page-version tracking.
- [x] RSS/Atom entries and paginated JSON API records.
- [x] Local or remote Git repositories with commit provenance and source-change tracking.
- [x] Streaming MediaWiki XML, `.gz`, and `.bz2` dump ingestion.

### Phase 3 — Text datasets
- [x] Strict recipes, exact-offset chunks, stable snapshots, QA/summary/SFT generation, validation, JSONL exports, and manifests.

### Phase 4 — OCR and STT
- [x] Original media assets, OCR regions, transcript segments, timestamps, speakers, confidence, language, and immutable annotation evidence.

### Phase 5 — TTS, vision, and video datasets
- [x] Static vision tasks and TTS derived-audio lineage.
- [x] Video probing, immutable frames, transcript/frame alignment, temporal QA, and event/action datasets.
- [x] License filters, integrity validation, multimodal sample links, exports, and historical-observation preservation.

### Phase 6 — Intelligence and relations
- [x] Benchmark reports, two lexical baselines, and two replaceable exact index backends.
- [x] Explicit local model-backed token-vector adapter with artifact checksum and baseline regression admission.
- [x] Reviewable near-duplicate candidates and permanent human adjudication history.
- [x] Versioned relation evidence, conflict/cycle admission, and deterministic graph projection.

### Phase 7 — Operational reliability
- [x] Persistent, idempotent, resumable local operation jobs.
- [x] `chimera doctor` checks schema, SQLite/FKs, object checksums, assets, datasets, indexes, and graphs.
- [x] Package versioning, CI workflow, wheel build, acceptance smoke, and release archives.

## Post-1.0 product tracks — intentionally not required for MVP completion

These are separate products and must pass their own admission benchmarks before implementation:

- [ ] ANN backend after corpus-size and latency benchmarks prove exact scan is inadequate.
- [ ] Distributed workers after local jobs expose measured throughput bottlenecks.
- [ ] Graph database/query service after concrete query workloads exist.
- [ ] RAG application after retrieval evaluation and citation contracts are defined.
- [ ] Training Factory after dataset compatibility, resource budgeting, and experiment tracking are specified.
- [ ] UI after CLI workflows and user roles are stable.

No item above changes the 1.0 source-of-truth rule: vault metadata and immutable objects remain authoritative; indexes, graphs, and application views remain rebuildable projections.


## Active product track — Chimera Publisher

### P1 — Contracts and golden publication — completed in 1.1.0a1
- [x] Canonical publication contracts, provider isolation, vault snapshot, evidence links, Markdown golden test.

### P2 — Productization infrastructure — completed in 1.1.0a2
- [x] Domain/topic/quality retrieval, license gate, HTML/DOCX/PDF/EPUB, cover/listing assets, quality report, PRODUCT.zip.

### P3 — Production generation + verification — completed in 1.1.0a3
- [x] OpenAI-compatible provider adapter, structured JSON validation/retry, claim-level evidence/numeric checks, deterministic editorial blockers, publication score gate, and product/audit privacy split.

### P4 — Publisher 1.0 release hardening — completed in 1.1.0
- [x] Factual content-to-claim coverage gate closes omitted-claim bypasses.
- [x] Negation-aware claim verification compares against the best supporting evidence sentence.
- [x] Retrieval gives exact/partial section-title evidence a deterministic relevance boost before broader recovery.
- [x] Request-bound `RecordedProvider` preserves model-authored acceptance generations without pretending replay is a live model.
- [x] OpenAI-compatible provider supports bearer-auth remote endpoints and no-auth local endpoints.
- [x] Real HTTP protocol admission passed through the production adapter with all structured requests bound to acceptance evidence.
- [x] License semantics propagate attribution/share-alike/non-commercial obligations and can block incompatible commercial outputs.
- [x] Public/private manifests are separated; PRODUCT.zip cannot enumerate private audit artifacts or provider endpoint metadata.
- [x] EPUB publication timestamp comes from explicit recipe metadata rather than a placeholder.

### Publisher 1.0 release gate
- [x] One non-demo publication generated from an explicit internal-licensed vault snapshot.
- [x] All factual/numeric claim gates pass with zero unsupported claims.
- [x] DOCX/PDF visual QA and EPUB structural validation pass.
- [x] PRODUCT.zip contains no machine-local path, secret, private audit record, or disallowed source.
- [x] Separate AUDIT.zip preserves reproducibility and full private provenance.

### Deployment admissions (operator/provider specific; not source-release blockers)
- [ ] Smoke-test each chosen external vendor/model endpoint with operator-provided credentials before commercial deployment.
- [ ] Add a model-backed editorial judge only if benchmarked evidence shows deterministic gates miss material defects; keep it advisory until proven.

### AI behavior track — uncertainty + recovery
- [x] Dataset Factory P3.3 defines `epistemic_state`: known, partial, unknown, ambiguous, conflicting, outdated.
- [x] Dataset Factory P3.3 defines deterministic bounded recovery actions for evidence states and compositional partial cases.
- [x] Dataset Factory P3.3 generates paired persona variants while preserving epistemic decision/content identity.
- [x] Dataset Factory P3.4 defines bounded auditable tool-call/result/error/retry/permission/fallback trajectories without hidden chain-of-thought.
- [ ] Phase 4+ evaluation must score recovery usefulness and tool-policy quality separately from hallucination/abstention rate on held-out eval data.
