# DPM stock-model contract

DPM's baseline product contract is:

> Bring an ordinary compatible `.litertlm` model. DPM opens it read-only,
> verifies its identity, loads it through the standard LiteRT-LM engine, and
> provides deterministic structured memory outside the model.

Its backend contract is:

> Any standard LiteRT-LM backend capable of ordinary text inference can use
> DPM structured memory. Backend-specific identity is recorded when available
> and required only for stronger exact-output or capsule-restoration claims.

DPM does not store memory in model weights or tokenizer vocabulary. The model
receives ordinary text containing the canonical projected memory and the
current request. The durable authority is the DPM event log and deterministic
reducer.

## What is deterministic

For identical canonical event-log bytes, the same reducer contract and
configuration, and the same verified model artifact, the structured-memory
projection is byte-identical. Each committed turn always binds that state to
the model hash, projection manifest, agent request, token IDs, and evidence
hashes. When the producing execution can be attributed to a backend that
qualifies them, the receipt additionally records the loaded runtime/delegate
and resolved inference-profile hashes.

This does not assert that every arbitrary model generation will independently
regenerate byte-for-byte across different runtimes or machines. DPM reports
that stronger output capability separately.

| Capability | Requirement | Blocks ordinary DPM? |
| --- | --- | --- |
| Deterministic structured memory | Normal text-capable `.litertlm` inference, a verified model hash, and the canonical DPM log and reducer | Yes; this is the baseline |
| Deterministic CPU token selection | Compatible logits and the pinned CPU GREEDY sampler | No; this is separate from the model's CPU/GPU/NPU delegate |
| Exact-output regeneration | Qualified runtime/delegate and inference-profile identity plus exact-profile admission | No; stronger optional claim |
| Fast capsule restoration | Qualified backend identity plus fully representable and authenticated transient session state | No; optional optimization |

The runtime emits these as separate `product_capabilities` in every normal
`dpm_main` result. An unavailable capsule capability cannot make the ordinary
structured-memory capability unavailable.

## Backend independence

The main model-inference delegate and the sampler are not the same thing. The
current agent path uses a deterministic CPU GREEDY sampler for token selection;
that does not force model prefill and decode onto the CPU. `dpm_main` passes
`--backend=cpu`, `--backend=gpu`, or `--backend=npu` through the standard
LiteRT-LM `EngineSettings` path.

When an accelerator is distributed as a dynamic library rather than linked
into the host, `--runtime_library_dir=/path/to/litert-libraries` passes that
directory to LiteRT's standard accelerator registry. DPM does not load or
interpret the delegate itself.

Ordinary DPM requires the engine's backend-independent model-artifact hash. If
the loaded delegate cannot provide a complete runtime/profile identity, DPM
uses ordinary `Session::RunPrefill` and `Session::RunDecode`, records that the
backend identity is unqualified, and continues to provide durable structured
memory and canonical WinnerReplay. It does not ask that session to export or
restore transient state.

If a complete producing-backend identity is available, DPM records it as
execution provenance. A catalog replay does not misattribute an older winner
to the backend merely loaded by the replaying invocation. Exact-output
regeneration and capsule restoration additionally require a qualified identity
and their own evidence/admission checks. A missing backend identity therefore
removes only those stronger claims.

## Architecture

```text
Unmodified .litertlm model
          |
          v
Standard LiteRT-LM Engine
          |
          v
DPM runtime adapter
          |
          +-- canonical event log
          +-- deterministic structured reducer
          +-- canonical memory serialization
          +-- required model identity
          +-- optional backend/profile identity
          +-- durable result receipts
```

`ModelAssets` opens the model artifact in read-only mode. The DPM executable
disables model, weight, and program caches, verifies the model hash through the
normal LiteRT-LM identity path, and does not create a transformed model or a
sidecar next to it.

## Explicit non-requirements

Ordinary DPM must never require:

- DPM-specific model weights or fine-tuning;
- tokenizer vocabulary padding or inserted `<dpm-token-XXXXX>` tokens;
- DPM metadata embedded in the `.litertlm`;
- model repackaging or a custom model builder;
- capsule support for durable structured memory;
- a Sky-generated synthetic fixture as the production model path.

A synthetic model may still be useful for small hermetic unit tests, but it is
not an adoption step and cannot replace the published-model acceptance test.

## Prompting

The current Gemma 4 path uses the canonical raw DPM prompt successfully. For
example, its model-visible text includes a canonical payload of this form:

```text
DPM1
Use MEMORY for INPUT.
MEMORY 31
{"profile.name":"Ada Lovelace"}
KIND 1
INPUT 55
What is the name in MEMORY? Answer with only the value.
```

Supporting another model family's chat formatting should preserve the exact
DPM payload, place it inside that model's standard metadata-defined template,
and hash the exact template bytes into the inference-profile identity. That is
a prompt adapter, not a model modification. It is intentionally not a general
plugin framework in the current Gemma 4-only scope.

## Capsule-unavailable fallback

When the active model/runtime cannot represent a complete capsule, DPM:

1. recovers the durable canonical event log;
2. recomputes structured memory deterministically;
3. creates a fresh standard LiteRT-LM session;
4. prefills the complete canonical memory/request transcript; and
5. continues inference with the capability-bound sampler.

Capsules are used only after the loaded runtime proves that the full transient
state is representable and the restore is authenticated. Gemma 4 currently has
a pending token that can contain embeddings. Read-only token-history inspection
can observe that token's ID, but the capsule codec still rejects the embedding
state rather than silently dropping it. Extending the codec is the correct
future optimization; changing Gemma 4's weights or tokenizer is not.

## Published Gemma 4 acceptance test

The manual acceptance runner is pinned to the released Gemma 4 artifact:

- SHA-256:
  `181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c`
- Size: `2,588,147,712` bytes

It does not download, build, pad, or transform a model. It verifies the hash and
file metadata before and after execution, checks that no adjacent model artifact
appeared, writes `profile.name = Ada Lovelace` to two independent durable
stores, recalls the value in new processes, compares their receipts, recovers a
committed turn without inference, and finally recovers it without loading a
model.

```bash
bazelisk build \
  //runtime/dpm:dpm_main \
  //runtime/dpm:gemma4_stock_model_acceptance_test

bazelisk run //runtime/dpm:gemma4_stock_model_acceptance_test -- \
  --model_path=/absolute/path/to/gemma-4-E2B-it.litertlm \
  --dpm_binary="$PWD/bazel-bin/runtime/dpm/dpm_main" \
  --backend=cpu
```

The runner also accepts another standard LiteRT-LM backend, such as
`--backend=gpu`, when that backend can load and execute the published model on
the host. A passing CPU run is not evidence of physical GPU or NPU execution;
each backend claim requires its own run, and the result reports
`execution.configured_model_inference_backend`.

To exercise one durable log across two delegates, use (for example)
`--backend=cpu --recall_backend=gpu`. The fact turns then run on CPU and the
recall turns run on GPU in both independent stores. This is still conditional
on the ordinary LiteRT-LM distribution providing a compatible GPU backend; it
does not make DPM itself responsible for accelerator packaging.

The large published model is deliberately a manual integration input rather
than a repository test fixture.

`dpm_main` is an acceptance and diagnostic executable; it currently reloads and
re-verifies the model for each process. A long-lived application should embed
the DPM and LiteRT-LM libraries and keep the verified engine resident. The
stock-model acceptance result therefore proves compatibility, durability, and
the stated deterministic-memory boundary, not an optimized multi-turn host's
throughput.
