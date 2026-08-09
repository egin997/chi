# Phase 4 — Evaluation Infrastructure

Status: **ACTIVE — P4.1 accepted in the 1.4.0a1 checkpoint; P4.2 is next.**

## P4.1 accepted

- `EvaluationVault` is the authoritative store for held-out evaluation items, membership snapshots, and deterministic evaluation exports. It never owns training datasets; the existing Vault `datasets` / `dataset_samples` registry remains the sole training authority.
- Every item has an immutable content-derived `item_id` and fingerprint. Reusing an `external_id` with changed content, metadata, provenance, license, or governance fails closed.
- Items require task, language, modality, provenance, license status, explicit evaluation-only governance, `training_allowed=false`, and `held_out=true`. Unknown licenses require manual review.
- Frozen snapshots copy canonical governed item records and bind sorted item identities into a deterministic snapshot fingerprint. Later registration cannot change prior snapshot membership or bytes.
- Evaluation release identity binds the snapshot fingerprint, canonical JSONL contract, and Chimera version. Absolute paths and timestamps do not enter release identity or output bytes.
- Knowledge Vault ingestion rejects exact protected eval content and explicit held-out markers before object or metadata persistence.
- Text, multimodal, strategic multimodal, quality-release, and authoritative dataset-registry boundaries consult the Evaluation Vault guard. Missing evaluation storage permits normal operation; an existing unreadable/corrupt guard fails closed.
- Guard errors expose only item identities/fingerprints, not protected evaluation text.
- Persisted relative paths are POSIX-normalized for cross-platform manifest stability. Windows SQLite index replacement explicitly closes handles and retains bounded atomic-replace retries; shell-free Piper adapters support shebang fixtures on Windows.

## Acceptance evidence

The realistic acceptance corpus contains 16 held-out items across six tasks, four languages (`en-US`, `id-ID`, `fr-FR`, `es-ES`), and four modalities (text, image, audio, video). It includes an unknown-license/manual-review item.

Negative fixtures prove:

- exact eval prompts cannot be ingested into Knowledge Library;
- explicit held-out markers cannot enter knowledge or dataset persistence;
- knowledge that predates eval registration cannot later compile into training artifacts when its surface matches a protected eval item;
- corrupt Evaluation Vault guard state fails closed;
- item mutation through the API is rejected;
- snapshot and release tampering is detected;
- later item registration does not alter a frozen snapshot or release;
- Evaluation Vault contains no training dataset tables, while the original Vault remains the only dataset authority.

P4.1 completion is valid only with terminal evidence for 204/204 tests, compileall, cross-root acceptance, clean-room source reconstruction, deterministic sdist/wheel rebuild, clean wheel installation, and artifact checksum verification.

## P4.2 next

P4.2 will add near/semantic held-out contamination detection and the Eval Factory execution/scoring foundation. P4.1 exact-content isolation must remain a mandatory lower bound and may not be weakened.
