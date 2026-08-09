# Intelligence Profiles

`chimera.semantic_dedup.v1` profiles are strict YAML/JSON contracts. Unknown fields and incorrect scalar types fail immediately.

The bundled profile uses deterministic lexical hashing. It establishes reproducibility and review contracts; it is not a claim of transformer-level semantic understanding.

Supported embedding backends:

- `hashing_lexical_v1`
- `signed_binary_hash_v1`
- `local_token_vectors_v1` (explicit local artifact; admission required by default)

Supported replaceable index backends:

- `sqlite_exact_v1`
- `jsonl_exact_v1`

Both index backends use exact linear similarity scans and are intended as reference implementations for local vaults.

`model_backed_example.yaml` and `../examples/token-vector-model.json` form a runnable admission-contract example. They are deliberately tiny and must not be interpreted as a production semantic model.
