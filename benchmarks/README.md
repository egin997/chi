# Dedup Benchmarks

Benchmark files use JSONL. Each line contains:

```json
{"id":"case-id","left":"text A","right":"text B","label":"duplicate"}
```

Labels may be `duplicate`, `near_duplicate`, `different`, `non_duplicate`, or booleans.

The bundled smoke corpus verifies the mechanical behavior of the default near-duplicate baseline. Its small size does not certify general precision, multilingual semantic quality, or production readiness. Real deployments must maintain representative, independently reviewed benchmark corpora.
