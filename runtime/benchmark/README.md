# Stock LiteRT-LM versus LiteRT-LMx benchmark

This package performs an honest, interleaved comparison between an unmodified
Google LiteRT-LM source revision and LiteRT-LMx's DPM product path. It does not
compare two differently templated prompts and does not call authenticated replay
"inference."

The benchmark has three parts:

- `stock_litert_lm_benchmark_main.cc` is a DPM-free probe that uses only the
  stock LiteRT-LM `Engine` API. It disables prompt templating and pins one
  candidate with deterministic CPU argmax selection. The pinned Google source
  declares but does not implement the explicit `GREEDY` enum, so the probe uses
  its supported `TOP_P(k=1)` fast path. That path returns the maximum-logit
  token without consulting its RNG and uses the same lowest-index tie rule as
  LiteRT-LMx's explicit `GREEDY` sampler.
- `build_stock_litert_lm_benchmark.py` overlays that probe as a new, untracked
  Bazel package in an explicitly pinned stock checkout. It refuses tracked
  source changes before and after the build.
- `litert_lm_vs_lmx_benchmark.py` obtains the exact canonical model-visible
  prompt from DPM, warms both arms, alternates execution order, gives every DPM
  sample a fresh store, rejects replay/recovery, verifies output bytes, and
  emits a machine-readable receipt.

## What the timing means

The primary metric is cold-process end-to-end latency. Each sample starts a new
process and includes model loading, session creation, prefill, and decode. The
DPM arm additionally includes its ordinary reduction, identity, durable-log,
authenticated-catalog, and receipt work. Temporary-directory creation and the
runner's result parsing are outside each per-arm latency.

The receipt also separates engine creation from a model-ready request. For the
stock arm, that request is session creation plus prefill and decode. For DPM,
it is the complete durable `RunTurn`, including reduction, persistence,
authenticated publication, prefill, and decode. These internal monotonic
timings make a cold-process difference diagnosable; the external process wall
time remains the primary symmetric metric. DPM exposes them only when the
benchmark opts in with `--include_benchmark_timing=true`; normal CLI output
does not gain a non-deterministic field.

This is useful for the product question "what does the durable DPM harness add
to a cold ordinary inference?" It is not a steady-state in-process tokens/sec
benchmark. Results from one backend must not be represented as measurements of
another backend.

## Reproducible run

Create a disposable worktree at the stock revision corresponding to the source
import, then build the additive probe:

```sh
git worktree add --detach /tmp/litert-lm-stock a8a8c4456e611cd84ee21ea92044993cf0f12486
python3 runtime/benchmark/build_stock_litert_lm_benchmark.py \
  --stock_checkout=/tmp/litert-lm-stock \
  --expected_revision=a8a8c4456e611cd84ee21ea92044993cf0f12486
```

Build DPM and run a ten-minute CPU comparison with the published, unchanged
Gemma 4 artifact:

```sh
bazelisk build //runtime/dpm:dpm_main
python3 runtime/benchmark/litert_lm_vs_lmx_benchmark.py \
  --model=/path/to/gemma-4-E2B-it.litertlm \
  --stock_binary=/tmp/litert-lm-stock/bazel-bin/runtime/benchmark/stock_litert_lm_benchmark_main \
  --dpm_binary=bazel-bin/runtime/dpm/dpm_main \
  --stock_checkout=/tmp/litert-lm-stock \
  --lmx_checkout="$PWD" \
  --backend=cpu \
  --num_cpu_threads=4 \
  --duration_seconds=600 \
  --output=/tmp/litert-lm-vs-lmx-10m.json
```

The published Gemma 4 SHA-256 and size are mandatory acceptance checks. The
runner hashes the 2.6 GB file before and after execution and refuses any custom,
rebuilt, or modified model.

The one-hour run and a checked-in raw-results corpus are intentionally outside
this harness change. A receipt can be retained as an external benchmark
artifact when desired; generated samples should not be committed by default.
