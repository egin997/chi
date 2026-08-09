# Phase 2 — Knowledge Library 2.0

Status: **COMPLETE in 1.2.0 — subject to the canonical release evidence shipped with this exact source tree.**

Phase 2 acceptance covers:
- Vault-authoritative rebuildable multilingual projection and deterministic immutable snapshots.
- Assertion/evidence provenance, source-version lineage, explicit supersession, timezone-normalized temporal validity, half-open boundaries, conflict adjudication, and parallel facts.
- Lexical and model-backed retrieval with language/subject/predicate/structured-metadata filters plus labeled Precision/Recall/MRR/nDCG/MAP gates.
- Exact duplicate provenance preservation, scalable near-duplicate candidate audit, labeled semantic-dedup precision/recall/F1, and realistic semantic scan.
- Publisher 1.0 license semantics, attribution/non-commercial/manual-review propagation, PII candidate detection without raw-value leakage, and fail-closed unknown-license behavior.
- Normalized objects, raw/derived assets, annotation sidecars, asset lineage, snapshot integrity, corruption detection, and checksum-guarded trusted repair.
- Realistic incremental corpus above 1,100 documents/chunks plus OCR/STT/vision/video assets and derived artifacts.
- Publisher and Dataset Factory snapshot adapters without changing Vault source-of-truth authority.
- Deterministic replay mode for media collectors using logical source namespaces and injected clocks; default physical-locator behavior remains backward compatible.
- Reproducible release packaging with deterministic source archive/wheel and clean-room verification.

Production embedding/model/provider quality remains provider-specific and must pass the published benchmark/admission contract before deployment; the source release does not misrepresent the deterministic acceptance fixture as a production model.

Next strategic phase: **Phase 3 — Dataset Factory 2.0**.
