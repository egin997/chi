# P4.1 auditable evidence

Checkpoint: `1.4.0a1`

Milestone: P4.1 — Evaluation Vault + held-out isolation

Status: terminal PASS; Phase 4 remains ACTIVE and P4.2 is next.

## Canonical acceptance identity

- Corpus: 16 items, 7 task labels, 4 languages, 4 modalities
- Corpus SHA-256: `45360c9660dcb1555b7b484cc01d3828a145a60fe5607104990a706373c24ff5`
- Snapshot: `evalsnap-729b9fd180e1b883b18182c8`
- Snapshot fingerprint: `729b9fd180e1b883b18182c8c232f50e932cd5b433bb59526f0e2eaaf482a5b1`
- Release: `evalrel-feec6597289579009d305576`
- Release fingerprint: `feec6597289579009d30557691a0c72a87fadfcd6281e38bd6e8e957bb136d57`
- Release JSONL SHA-256: `059834a4c0ef177c5f2391c75b7f738873cd74cb33ce79f591eb352a4806f954`

## Release artifacts

- Deterministic source ZIP SHA-256: `d58f104193a456c07ed44abee7cf0300ce3d7780a971369d533068951b01df59`
- Wheel SHA-256: `2559db029e3b4faab9b5259078b01f7ab97d78d3e3c99e4e5cc1b495e8d16570`
- sdist SHA-256: `22e9e4c7b6f28a85c7be16fffbb90f06bc6c525bc8786e0e85109a58151095c4`
- Source manifest: 195 files; fingerprint `940cd69849205c2801f71e4ff60233c06bcc89edcfd61aadea20ef53de3a0c3d`

`acceptance.json` records every positive/negative P4.1 check. `release_verification.json` records clean-room compileall, clean P4.1 tests and acceptance, byte-identical double wheel/sdist builds, deterministic source ZIP reconstruction, artifact hashes, and clean wheel installation. `regression.json` records the final terminal 204-test and compileall gates.

The final regression gate is 204/204 tests: the frozen 194-test Phase 1–3 baseline plus 10 P4.1 tests. No timeout, partial run, or skipped multimedia test is accepted as evidence.

## Reproduction

```bash
python -m compileall -q src tests scripts
pytest -q
python scripts/phase4_p4_1_acceptance.py --work-root <work> --output <acceptance.json>
python scripts/phase4_p4_1_release.py \
  --source-root . --work-root <release-work> --output-root <artifacts> \
  --python <python> --evidence <release-verification.json>
```

FFmpeg and FFprobe are external tools required to exercise the existing video regression without skips. Their presence changes no P4.1 identity or artifact bytes.
