# Recipes

Recipes are strict YAML or JSON contracts. Unknown fields fail fast instead of being silently ignored.

## Text

Tasks:

- `question_answering`
- `summarization`
- `instruction_sft`
- `cognitive_sft`
- `tool_sft`

Export profiles:

- `generic_messages`
- `sharegpt`
- `chatml`, defined as Chimera's `chatml-messages-v1` compatibility profile

Standard text generation uses deterministic `extractive_template`; `cognitive_sft` uses `epistemic_policy_v1`, and `tool_sft` uses `tool_policy_v1`. Tool-use recipes provide deterministic tool schemas and environment outcomes; the compiler derives whether/which tool is needed from snapshot evidence state and declared capabilities. LLM-backed synthesis remains excluded until prompt identity, provider policy, cost, and semantic evaluation are designed.

## Vision

Schema: `chimera.recipe.vision.v1`

Tasks:

- `image_captioning`
- `visual_question_answering`
- `image_text_matching`
- `region_description`
- `document_understanding`

Export profile: `chimera_multimodal_jsonl_v1`.

Vision compilation consumes validated annotations already stored in the vault. It does not run a caption or VQA model.

## TTS

Schema: `chimera.recipe.tts.v1`

Engine modes:

- `sidecar`: exact normalized text is mapped to an existing audio file through `chimera.tts.sidecar.v1`;
- `piper`: Chimera invokes an explicitly configured local Piper executable and model without using a shell.

Export profile: `chimera_tts_jsonl_v1`.

TTS recipes must define chunking, engine identity, technical audio validation, and license policy. Generated audio remains a derived asset linked to its source chunk and generator fingerprint.

## Video

Schema: `chimera.recipe.video.v1`

Tasks:

- `frame_captioning`
- `temporal_question_answering`
- `action_event_description`
- `timestamped_transcript`

Export profile: `chimera_video_jsonl_v1`.

Video compilation consumes active, validated temporal observations, aligned immutable frames, and overlapping transcript segments already stored in the vault. It does not execute action-recognition, captioning, or temporal-reasoning models. Historical inactive observations remain addressable by existing datasets.
