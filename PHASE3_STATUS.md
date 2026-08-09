# Phase 3 — Dataset Factory 2.0

Status: **COMPLETE — P3.1 through P3.6 implemented in Chimera 1.3.0. Canonical release verification artifacts are required evidence for this status.**

## P3.1 implemented

- DatasetFactory facade reuses the existing TextDatasetCompiler and Vault registry.
- Compilation is bounded to immutable Knowledge Library snapshot membership.
- Later Vault documents cannot silently enter a snapshot-bound build.
- Historical source versions are loaded from snapshot membership rather than current source_state only.
- Samples carry Knowledge Library fingerprint, governance, source IDs/languages/licenses, lineage group, and split.
- Shared-source connected components stay on one deterministic split.
- Split integrity detects source/document/lineage leakage.
- Optional governance filtering preserves or excludes manual-review knowledge explicitly.
- Train/validation/test exports have independent checksums.
- DatasetRegistry verifies manifests, canonical samples, exports, split exports, and path confinement.
- Existing dataset IDs are immutable with respect to fingerprint changes.
- Fixed-clock builds reproduce dataset exports/manifests across filesystem roots.

## P3.2 implemented

- Source-language compilation normalizes BCP47 tags through the same shared core normalizer used by Knowledge Library.
- Built-in localized prompt defaults currently cover Indonesian, English, French, and Spanish without pretending to perform translation.
- Persona variants preserve one factual core fingerprint while carrying distinct style fingerprints and fidelity labels.
- Deterministic persona envelopes may alter framing/style but cannot replace the grounded factual core.
- Persona variants inherit identical Knowledge Library fingerprint, governance, license, source IDs, lineage group, and split.
- Language/persona coverage reports include per-language counts, per-persona counts, matrix completeness, balance ratios, content invariance, and style distinguishability.
- Realistic P3.2 acceptance covers 120 documents / 360 samples across 4 languages and 3 personas with cross-root byte reproducibility.
- Acceptance explicitly does not claim human-rated persona quality or production translation/model quality.

## P3.3 implemented

- `cognitive_sft` uses the explicit `epistemic_policy_v1` generation contract rather than masquerading as extractive generation.
- Epistemic probes are evaluated against immutable Knowledge Library assertions, temporal validity, conflict adjudication, and supersession semantics; recipe authors do not supply the answer-state label.
- Supported primary states are `known`, `partial`, `unknown`, `ambiguous`, `conflicting`, and `outdated`.
- Recovery actions are deterministic and bounded: answer, retrieve, clarify, explain-conflict-then-answer, partial-answer-then-retrieve, plus compositional partial recovery when available evidence is itself conflicting/ambiguous.
- Persona variants preserve one epistemic decision fingerprint and one content fingerprint while changing only style surface.
- P3.3 stores compact reason codes, selected assertion IDs, winners, missing/outdated predicates, and decision fingerprints; it does not store or claim hidden chain-of-thought.
- Half-open temporal boundaries and Knowledge Library explicit-supersession semantics are reused rather than reimplemented with different ordering.
- Realistic acceptance covers 120 probes / 360 samples across 6 epistemic states, 4 languages, and 3 personas with split integrity and cross-root reproducibility.

## P3.4 implemented

- `tool_sft` uses the explicit `tool_policy_v1` generation contract and remains bound to an immutable Knowledge Library snapshot.
- Tool selection is derived from missing/outdated predicates plus declared tool capabilities; recipe fixtures provide available tools and deterministic environment outcomes, not the desired decision label.
- Structured trajectories record only schemas, call arguments, permission decisions, results/errors, retries, fallbacks, and final grounded response metadata; hidden chain-of-thought/scratchpad fields are forbidden.
- Permission checks happen before tool calls; missing permission yields a bounded fallback without executing the fixture attempt.
- Timeout/error/malformed results support bounded deterministic retry; successful results must match subject/predicate schema and carry evidence IDs.
- Tool result payloads are allowlisted by schema. Extra fields are dropped from traces and canonical recipe manifests; sensitive result fields such as tokens/passwords/secrets cannot be configured as persistent output fields.
- Persona variants preserve one tool-trajectory decision fingerprint while changing only style surface.
- Generic-message exports include structured `tools` and `trajectory` payloads while keeping legacy tasks unchanged.
- Realistic P3.4 acceptance covers 120 probes / 360 samples across six trajectory classes, four languages, and three personas with split integrity and byte-identical cross-root reproduction.

## P3.5 implemented

- Strategic `MultimodalDatasetFactory` reuses the existing Vault dataset registry instead of creating a second multimodal authority.
- OCR/STT/vision/video training samples are bound to immutable Knowledge Library snapshot membership.
- Frozen raw-asset IDs, annotation sidecar checksum/path, annotation counts, and derived asset lineage are verified before compilation; later annotation observations fail closed instead of silently entering an old snapshot build.
- Content-addressed derived assets are followed by parent-asset lineage closure so one shared derived frame can legitimately serve multiple documents without losing lineage.
- Raw and derived asset representations are checksum/size verified with Vault-root path confinement. Legacy multimodal asset verification now uses the same path-confinement rule.
- Media license semantics reuse Publisher licensing and are propagated separately from document governance; unknown OCR/STT media stays manual-review rather than being assigned invented rights.
- Modality-aware split grouping connects documents sharing source or asset lineage. Integrity checks cover document, source, lineage-group, asset, and annotation leakage.
- Train/validation/test exports remain independently checksummed and DatasetRegistry-verifiable.
- YAML recipe schema `chimera.recipe.multimodal_training.v1` is strict and rejects unknown fields.
- Realistic P3.5 acceptance covers 56 frozen media documents / 96 samples across OCR, STT, vision, and video, plus later-media exclusion, tamper detection, old-snapshot sidecar rejection, and byte-identical cross-root reproduction.

## P3.6 implemented

- Final dataset release hardening composes verified P3.1–P3.5 source datasets as a deterministic bundle projection; the underlying Vault dataset registries remain authoritative.
- Global contamination components include source/document/asset/lineage/content identity plus deterministic near-duplicate and provider-backed semantic similarity.
- Global train/validation/test reassignment keeps each contamination component on one split while preserving every source sample's `original_split` for audit.
- Cross-task exact/near/semantic contamination fixtures are detected before reassignment and contained after reassignment.
- Semantic leakage uses an explicit provider contract. The final acceptance provider is a deterministic contract fixture, not a production embedding-quality claim; production providers still require admission.
- Quality scoring measures structural validity, lineage/governance metadata, task-contract completeness, and leakage safety; it explicitly does not claim human-rated answer usefulness or naturalness.
- Mixture coverage reports task, language, persona, modality, epistemic state, tool action, and governance distributions.
- Realistic final acceptance composes 1,476 valid samples from five verified milestone datasets, covers text/cognitive/tool/OCR/STT/vision/video families, and preserves manual-review governance.
- Final bundle verification detects checksum tampering and deterministic rebuild restores the canonical release.
- Cross-root acceptance reproduces release ID/fingerprint, quality/mixture/contamination reports, canonical samples, and split exports byte-for-byte.

## Final Phase 3 release gate

The canonical 1.3.0 release is accepted only together with evidence showing 194/194 regression tests, compileall, P3.6 acceptance, clean-room source reconstruction, deterministic source ZIP/wheel rebuild, clean wheel install, checksum verification, and durable artifact persistence.
