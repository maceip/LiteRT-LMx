# LiteRT-LM versus LiteRT-LMx memory benchmark

This package measures the product behavior DPM adds: remembering structured
facts durably and recalling them as conversation and memory grow. The primary
benchmark is a small user journey, not process startup or a synthetic token
throughput suite.

The comparison has three arms:

- **Stock incremental:** an additive, DPM-free probe compiled against the
  pinned, otherwise unmodified Google LiteRT-LM source. One engine stays loaded
  and one ordinary stateful session is used for each journey. Each turn
  prefills only the current calibrated input, so prior model state remains in
  the session's KV state.
- **LiteRT-LMx direct full replay:** one loaded LiteRT-LMx engine creates a
  fresh session and executes the exact physical request captured at the
  DPM-to-Engine boundary. It has the same full replay model work as DPM but no
  reducer, durable log, authenticated catalog, or receipt publication.
- **LiteRT-LMx durable DPM:** the production `DPMEngine::RunTurn` path,
  including deterministic structured reduction, durable event logging,
  authenticated winner publication, model inference, and a committed result
  receipt.

That separation answers two useful questions without blaming all model replay
cost on the memory library:

1. How much slower is the current fresh/full-replay strategy than ordinary
   resident LiteRT-LM incremental inference?
2. Once the same full replay is held constant, how much additional latency does
   DPM's reduction, durability, authentication, and receipt work add?

## The two journeys

The full run repeats six checkpoints:

- Remember `benchmark.anchor = Ada Lovelace`, then recall it immediately and
  after eight committed turns while structured memory remains byte-identical.
- Grow structured memory from one to eight small facts, measuring both the
  remember and recall turn at one and eight facts.

Every required recall must return `Ada Lovelace`. DPM must reproduce the exact
request, structured memory, output bytes, and exact processed token IDs in
independent stores. Stock recall correctness is a measured outcome, not a
precondition: if its ordinary incremental session forgets the fact, the receipt
reports the failure rate and continues timing. That session also owns its
generated history, so wording can legitimately differ from DPM on filler and
remember turns; those differences are counted rather than misreported as
benchmark failures. When output bytes do match exactly, cross-arm token
comparison removes only a configured terminal stop-token suffix because DPM's
processed-history API includes that stop token while stock LiteRT-LM's
`Responses` API omits it.

The receipt reports, per checkpoint:

- turn latency distributions for stock incremental, direct full replay, and
  durable DPM;
- stock prefill/decode time and DPM framework time;
- paired DPM-minus-direct bookkeeping latency;
- cumulative journey latency through that checkpoint;
- structured-memory, replay-input, and durable-log sizes;
- model-free committed-result recovery latency; and
- cold deterministic reducer latency.

Engine initialization and warmup are recorded but excluded from all primary
metrics. Each probe keeps one engine resident for its measurement window.

## Timing method

LiteRT-LM exposes benchmark-related timing machinery, but its benchmark-control
profile is not a passive stopwatch: it can truncate or pad prefill input, force
a decode count, and continue past an ordinary stop token. DPM also rejects an
Engine configured with that synthetic benchmark profile. Enabling it here would
change the memory journey being compared.

The probes instead time the same ordinary runtime boundaries directly with a
monotonic clock: session creation, `RunPrefill`, `RunDecode`, direct full replay,
and `DPMEngine::RunTurn`. This preserves the normal prompt, stopping, session,
and persistence behavior users actually see while retaining the useful
prefill/decode/turn breakdown.

## Reproducible ten-minute CPU run

Create a disposable checkout at the stock revision corresponding to the source
import, and compile the additive probe. The builder refuses tracked changes
before and after the build:

```sh
git worktree add --detach /tmp/litert-lm-stock \
  a8a8c4456e611cd84ee21ea92044993cf0f12486
python3 runtime/benchmark/build_stock_litert_lm_benchmark.py \
  --stock_checkout=/tmp/litert-lm-stock \
  --expected_revision=a8a8c4456e611cd84ee21ea92044993cf0f12486 \
  --metadata_output=/tmp/litert-lm-stock-build.json
```

Build the two resident probes and run the comparison with the published,
unchanged Gemma 4 artifact:

```sh
bazelisk build \
  //runtime/benchmark:dpm_memory_benchmark_main \
  //runtime/benchmark:stock_litert_lm_benchmark_main

python3 runtime/benchmark/dpm_memory_benchmark.py \
  --model=/path/to/gemma-4-E2B-it.litertlm \
  --stock_binary=/tmp/litert-lm-stock/bazel-bin/runtime/benchmark/stock_litert_lm_benchmark_main \
  --lmx_binary=bazel-bin/runtime/benchmark/dpm_memory_benchmark_main \
  --stock_checkout=/tmp/litert-lm-stock \
  --lmx_checkout="$PWD" \
  --backend=cpu \
  --num_cpu_threads=4 \
  --max_output_tokens=16 \
  --duration_seconds=600 \
  --output=/tmp/litert-lm-vs-lmx-memory-10m.json
```

By default, 80% of the comparison window is assigned to the paired LiteRT-LMx
direct/DPM probe and the remainder to stock incremental inference. The runner
finishes whole journeys, so actual measured time can slightly exceed ten
minutes. Use `--quick_smoke` to execute one reduced cycle per probe before a
long run.

The runner requires the published Gemma 4 SHA-256
`181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c`
and exact size, hashes the model before and after, records both binary hashes and
Git revisions, and embeds both raw child receipts in the final receipt. It does
not modify or rebuild the model.

## What this proves—and what it does not

This benchmark uses typed `dpm.factmap.v1` updates. It measures deterministic
structured-memory reduction and the runtime behavior around inference; it does
not measure natural-language fact extraction.

Stock LiteRT-LM receives the same DPM-calibrated current-turn bytes. That is
intentional: it holds the model-visible memory content constant and isolates
the execution strategy and durable-harness cost. It does not claim that stock
LiteRT-LM independently implements DPM's reducer, log, authentication, or
model-free recovery.

The default result supports claims only for this unchanged Gemma 4 artifact,
this host, and the measured CPU configuration. It does not establish GPU, NPU,
TPU, other-model, cross-OS, or cross-machine performance or exact-output
determinism. Gemma 4 capsule restore is currently unavailable, so LiteRT-LMx is
correctly measuring the fresh-session full-replay fallback; capsule restoration
is not a prerequisite for durable structured memory.

Generated receipts are external benchmark artifacts and should not be committed
by default.

## Cold-process diagnostic

`litert_lm_vs_lmx_benchmark.py` remains available as a narrower compatibility
diagnostic. It compares fresh-process, one-shot inference and includes model
loading. It is useful for diagnosing startup differences, but it is not the
primary memory benchmark and should not be used to characterize steady-state
memory latency.
