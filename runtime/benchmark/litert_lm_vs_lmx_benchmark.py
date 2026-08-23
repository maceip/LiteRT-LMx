#!/usr/bin/env python3
"""Interleaved stock LiteRT-LM versus LiteRT-LMx DPM benchmark.

The stock arm is a neutral probe compiled against an explicitly named Google
LiteRT-LM revision. The DPM arm uses a fresh durable store for every measured
invocation so authenticated replay can never replace inference. Both arms use
the exact canonical prompt bytes emitted by DPM, the same unmodified model,
backend, deterministic argmax token selection, output limit, and cache-free
cold process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence


EXPECTED_GEMMA4_SHA256 = (
    "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c"
)
EXPECTED_GEMMA4_SIZE = 2_588_147_712
CATALOG_KEY_ENVIRONMENT = "LITERT_LMX_DPM_CATALOG_KEY"
CATALOG_KEY = "litert-lmx-stock-comparison-key-material-2026-08-23"
LOG_ID = "stock-litert-lm-comparison"
CASE_ID = "same-model-same-prompt"
OPERATION_ID = "cold-process-inference"
DEFAULT_INPUT = "Reply with exactly DPM_BENCHMARK_OK and nothing else."
TIMESTAMP_US = 1_787_500_000_000_000
RESPONSE_TIMESTAMP_US = TIMESTAMP_US + 1


class BenchmarkFailure(RuntimeError):
  """A fairness control, subprocess, or output assertion failed."""


def require(condition: bool, message: str) -> None:
  if not condition:
    raise BenchmarkFailure(message)


def sha256_bytes(value: bytes) -> str:
  return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
  return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as source:
    while chunk := source.read(8 * 1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def fingerprint(path: Path) -> dict[str, Any]:
  metadata = path.stat()
  return {
      "device": metadata.st_dev,
      "inode": metadata.st_ino,
      "mode": metadata.st_mode,
      "size": metadata.st_size,
      "mtime_ns": metadata.st_mtime_ns,
      "sha256": sha256_file(path),
  }


def run_text(command: Sequence[str], cwd: Path) -> str:
  completed = subprocess.run(
      command,
      cwd=cwd,
      check=False,
      capture_output=True,
      text=True,
  )
  if completed.returncode != 0:
    raise BenchmarkFailure(
        f"Command failed ({' '.join(command)}): {completed.stderr.strip()}"
    )
  return completed.stdout.strip()


def git_revision(checkout: Path) -> str:
  revision = run_text(["git", "rev-parse", "HEAD"], checkout)
  require(
      len(revision) == 40
      and all(character in "0123456789abcdef" for character in revision),
      f"Invalid Git revision reported for {checkout}: {revision}",
  )
  return revision


def tracked_checkout_clean(checkout: Path) -> bool:
  return not run_text(
      ["git", "status", "--porcelain", "--untracked-files=no"], checkout
  )


def run_json_process(
    command: Sequence[str],
    environment: dict[str, str],
    timeout_seconds: int,
) -> tuple[dict[str, Any], float]:
  started = time.monotonic()
  try:
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        env=environment,
        timeout=timeout_seconds,
    )
  except subprocess.TimeoutExpired as error:
    raise BenchmarkFailure(
        f"Invocation exceeded {timeout_seconds} seconds: {command[0]}"
    ) from error
  elapsed = time.monotonic() - started
  if completed.returncode != 0:
    stderr = completed.stderr.decode("utf-8", errors="replace")
    stdout = completed.stdout.decode("utf-8", errors="replace")
    raise BenchmarkFailure(
        f"Invocation failed ({command[0]}, exit {completed.returncode}):\n"
        f"stderr: {stderr[-4000:]}\nstdout: {stdout[-2000:]}"
    )
  try:
    decoded = completed.stdout.decode("utf-8")
    result = json.loads(decoded)
  except (UnicodeDecodeError, json.JSONDecodeError) as error:
    raise BenchmarkFailure(
        f"Invocation did not emit one UTF-8 JSON object: {command[0]}"
    ) from error
  require(isinstance(result, dict), "Runtime result is not a JSON object.")
  require(result.get("status") == "ok", "Runtime did not report status=ok.")
  return result, elapsed


def dpm_command(
    binary: Path,
    model: Path,
    storage_root: Path,
    backend: str,
    runtime_library_dir: Path | None,
    num_cpu_threads: int,
    max_output_tokens: int,
    input_text: str,
) -> list[str]:
  command = [
      str(binary),
      f"--model_path={model}",
      f"--storage_root={storage_root}",
      f"--log_id={LOG_ID}",
      f"--case_id={CASE_ID}",
      f"--operation_id={OPERATION_ID}",
      f"--input={input_text}",
      f"--backend={backend}",
      f"--max_output_tokens={max_output_tokens}",
      f"--timestamp_us={TIMESTAMP_US}",
      f"--response_timestamp_us={RESPONSE_TIMESTAMP_US}",
      "--include_canonical_agent_input=true",
      "--include_benchmark_timing=true",
  ]
  if runtime_library_dir is not None:
    command.append(f"--runtime_library_dir={runtime_library_dir}")
  if backend == "cpu":
    command.extend(
        (
            f"--num_cpu_threads={num_cpu_threads}",
            "--enable_ynnpack=false",
        )
    )
  return command


def stock_command(
    binary: Path,
    model: Path,
    prompt_file: Path,
    backend: str,
    num_cpu_threads: int,
    max_output_tokens: int,
) -> list[str]:
  command = [
      str(binary),
      f"--model_path={model}",
      f"--input_prompt_file={prompt_file}",
      f"--backend={backend}",
      f"--max_output_tokens={max_output_tokens}",
  ]
  if backend == "cpu":
    command.extend(
        (
            f"--num_cpu_threads={num_cpu_threads}",
            "--enable_ynnpack=false",
        )
    )
  return command


def validate_dpm_result(
    result: dict[str, Any],
    expected_model_sha256: str,
    backend: str,
    expected_prompt: str | None,
) -> str:
  require(
      result["identity"]["model_artifact_sha256"] == expected_model_sha256,
      "DPM receipt binds another model artifact.",
  )
  execution = result["execution"]
  require(
      execution["configured_model_inference_backend"].lower() == backend,
      "DPM used another model-inference backend.",
  )
  require(
      execution["model_inference_executed_this_invocation"] is True,
      "DPM did not execute model inference in a measured fresh store.",
  )
  require(
      execution["committed_log_recovery"] is False
      and execution["agent_reused_authenticated_winner"] is False,
      "DPM replay or recovery contaminated a measured inference sample.",
  )
  prompt = result.get("canonical_agent_input")
  require(isinstance(prompt, str) and prompt, "DPM omitted its opted-in prompt.")
  require(
      len(prompt.encode("utf-8")) == execution["canonical_agent_input_bytes"],
      "DPM canonical prompt byte count is inconsistent.",
  )
  if expected_prompt is not None:
    require(prompt == expected_prompt, "DPM canonical prompt changed between runs.")
  require(
      isinstance(result.get("decision_output"), str),
      "DPM decision output is not UTF-8 text.",
  )
  require(
      isinstance(result.get("decision_token_ids"), list)
      and result["decision_token_ids"],
      "DPM omitted exact decision token IDs.",
  )
  timing = execution.get("timing_ms")
  require(
      isinstance(timing, dict)
      and all(
          isinstance(timing.get(field), (int, float))
          and timing[field] >= 0.0
          for field in (
              "pre_engine_setup",
              "engine_create",
              "dpm_runtime_setup",
              "dpm_turn",
              "helper_to_result",
          )
      ),
      "DPM omitted valid benchmark phase timing.",
  )
  return prompt


def validate_stock_result(
    result: dict[str, Any],
    backend: str,
    prompt_bytes: int,
) -> None:
  require(
      result.get("runtime") == "stock-litert-lm-engine-api",
      "Stock binary is not the neutral LiteRT-LM Engine probe.",
  )
  require(
      result["configured_model_inference_backend"].lower() == backend,
      "Stock probe used another model-inference backend.",
  )
  require(result["prompt_bytes"] == prompt_bytes, "Stock prompt length differs.")
  profile = result["profile"]
  require(
      profile["prompt_template_applied"] is False
      and profile["num_output_candidates"] == 1
      and profile["sampler_backend"] == "cpu"
      and profile["sampler_type"] == "top_p_k1_argmax"
      and profile["argmax_equivalent_to_dpm_greedy"] is True
      and profile["top_k"] == 1,
      "Stock probe did not report the pinned DPM-compatible profile.",
  )
  require(
      isinstance(result.get("decision_output"), str),
      "Stock decision output is not UTF-8 text.",
  )


def percentile(values: Sequence[float], fraction: float) -> float:
  require(values, "Cannot summarize an empty sample set.")
  ordered = sorted(values)
  if len(ordered) == 1:
    return ordered[0]
  position = (len(ordered) - 1) * fraction
  lower = math.floor(position)
  upper = math.ceil(position)
  if lower == upper:
    return ordered[lower]
  weight = position - lower
  return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def latency_summary(values: Sequence[float]) -> dict[str, float | int]:
  require(values, "Cannot summarize an empty latency set.")
  return {
      "samples": len(values),
      "minimum_seconds": min(values),
      "median_seconds": statistics.median(values),
      "mean_seconds": statistics.mean(values),
      "p95_seconds": percentile(values, 0.95),
      "maximum_seconds": max(values),
      "population_stddev_seconds": statistics.pstdev(values),
      "mean_invocations_per_minute": 60.0 / statistics.mean(values),
  }


def compact_sample(
    pair_index: int,
    order_position: int,
    arm: str,
    started_offset_seconds: float,
    elapsed_seconds: float,
    result: dict[str, Any],
) -> dict[str, Any]:
  output = result["decision_output"]
  sample: dict[str, Any] = {
      "pair_index": pair_index,
      "order_position": order_position,
      "arm": arm,
      "started_offset_seconds": started_offset_seconds,
      "elapsed_seconds": elapsed_seconds,
      "output_bytes": len(output.encode("utf-8")),
      "output_sha256": sha256_text(output),
  }
  if arm == "stock":
    sample["response_token_ids"] = result["response_token_ids"]
    sample["internal_timing_ms"] = result["timing_ms"]
  else:
    sample["decision_token_ids"] = result["decision_token_ids"]
    sample["internal_timing_ms"] = result["execution"]["timing_ms"]
    sample["agent_request_sha256"] = result["execution"][
        "agent_request_sha256"
    ]
    sample["agent_evidence_sha256"] = result["execution"][
        "agent_evidence_sha256"
    ]
  return sample


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument("--stock_binary", type=Path, required=True)
  parser.add_argument("--dpm_binary", type=Path, required=True)
  parser.add_argument("--stock_checkout", type=Path, required=True)
  parser.add_argument("--lmx_checkout", type=Path, required=True)
  parser.add_argument("--backend", default="cpu")
  parser.add_argument("--runtime_library_dir", type=Path)
  parser.add_argument("--num_cpu_threads", type=int, default=4)
  parser.add_argument("--max_output_tokens", type=int, default=32)
  parser.add_argument("--duration_seconds", type=float, default=600.0)
  parser.add_argument(
      "--max_pairs",
      type=int,
      help="Optional diagnostic cap; omit for the duration-based run.",
  )
  parser.add_argument("--timeout_seconds", type=int, default=300)
  parser.add_argument("--input", default=DEFAULT_INPUT)
  parser.add_argument("--output", type=Path, required=True)
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  try:
    require(args.duration_seconds > 0, "--duration_seconds must be positive.")
    require(args.max_pairs is None or args.max_pairs > 0,
            "--max_pairs must be positive when set.")
    require(args.timeout_seconds > 0, "--timeout_seconds must be positive.")
    require(args.max_output_tokens > 0, "--max_output_tokens must be positive.")
    backend = args.backend.lower()
    require(backend, "--backend must be nonempty.")
    if backend == "cpu":
      require(args.num_cpu_threads > 0, "CPU benchmark needs positive threads.")
    else:
      require(
          args.num_cpu_threads == 0 or args.num_cpu_threads == 4,
          "Non-CPU benchmark cannot apply --num_cpu_threads.",
      )

    model = args.model.expanduser().resolve(strict=True)
    stock_binary = args.stock_binary.expanduser().resolve(strict=True)
    dpm_binary = args.dpm_binary.expanduser().resolve(strict=True)
    stock_checkout = args.stock_checkout.expanduser().resolve(strict=True)
    lmx_checkout = args.lmx_checkout.expanduser().resolve(strict=True)
    runtime_library_dir = (
        args.runtime_library_dir.expanduser().resolve(strict=True)
        if args.runtime_library_dir is not None
        else None
    )
    output_path = args.output.expanduser().resolve()
    require(model.is_file(), "--model is not a regular file.")
    require(stock_binary.is_file(), "--stock_binary is not a regular file.")
    require(dpm_binary.is_file(), "--dpm_binary is not a regular file.")
    require(os.access(stock_binary, os.X_OK), "Stock binary is not executable.")
    require(os.access(dpm_binary, os.X_OK), "DPM binary is not executable.")
    if runtime_library_dir is not None:
      require(runtime_library_dir.is_dir(),
              "--runtime_library_dir is not a directory.")

    stock_revision = git_revision(stock_checkout)
    lmx_revision = git_revision(lmx_checkout)
    require(
        tracked_checkout_clean(stock_checkout),
        "Stock checkout has tracked changes; comparison would not be stock.",
    )
    require(
        tracked_checkout_clean(lmx_checkout),
        "LiteRT-LMx checkout has uncommitted tracked changes.",
    )

    print("Hashing the unchanged Gemma 4 model before warmup...", file=sys.stderr)
    model_before = fingerprint(model)
    require(
        model_before["sha256"] == EXPECTED_GEMMA4_SHA256
        and model_before["size"] == EXPECTED_GEMMA4_SIZE,
        "The model is not the admitted published Gemma 4 artifact.",
    )
    environment = os.environ.copy()
    environment[CATALOG_KEY_ENVIRONMENT] = CATALOG_KEY

    with tempfile.TemporaryDirectory(
        prefix="litert-lm-vs-lmx-benchmark-"
    ) as temporary:
      temporary_root = Path(temporary)
      calibration_store = temporary_root / "dpm-calibration"
      calibration_store.mkdir(mode=0o700)
      print("DPM calibration/warmup (excluded from measurement)...", file=sys.stderr)
      calibration, dpm_warmup_seconds = run_json_process(
          dpm_command(
              dpm_binary,
              model,
              calibration_store,
              backend,
              runtime_library_dir,
              args.num_cpu_threads,
              args.max_output_tokens,
              args.input,
          ),
          environment,
          args.timeout_seconds,
      )
      canonical_prompt = validate_dpm_result(
          calibration, EXPECTED_GEMMA4_SHA256, backend, None
      )
      canonical_prompt_bytes = canonical_prompt.encode("utf-8")
      prompt_file = temporary_root / "canonical-agent-input.txt"
      prompt_file.write_bytes(canonical_prompt_bytes)

      print("Stock LiteRT-LM warmup (excluded from measurement)...", file=sys.stderr)
      stock_warmup, stock_warmup_seconds = run_json_process(
          stock_command(
              stock_binary,
              model,
              prompt_file,
              backend,
              args.num_cpu_threads,
              args.max_output_tokens,
          ),
          environment,
          args.timeout_seconds,
      )
      validate_stock_result(stock_warmup, backend, len(canonical_prompt_bytes))
      require(
          stock_warmup["decision_output"] == calibration["decision_output"],
          "Warmup outputs differ despite identical model-visible input.",
      )

      samples: list[dict[str, Any]] = []
      full_outputs: dict[tuple[int, str], str] = {}
      token_ids: dict[tuple[int, str], list[int]] = {}
      measurement_start = time.monotonic()
      pair_index = 0
      while True:
        if pair_index > 0 and (
            time.monotonic() - measurement_start >= args.duration_seconds
        ):
          break
        if args.max_pairs is not None and pair_index >= args.max_pairs:
          break
        order = ("stock", "dpm") if pair_index % 2 == 0 else ("dpm", "stock")
        for order_position, arm in enumerate(order):
          started_offset = time.monotonic() - measurement_start
          if arm == "stock":
            result, elapsed = run_json_process(
                stock_command(
                    stock_binary,
                    model,
                    prompt_file,
                    backend,
                    args.num_cpu_threads,
                    args.max_output_tokens,
                ),
                environment,
                args.timeout_seconds,
            )
            validate_stock_result(result, backend, len(canonical_prompt_bytes))
            token_ids[(pair_index, arm)] = result["response_token_ids"]
          else:
            store = temporary_root / f"dpm-pair-{pair_index:05d}"
            store.mkdir(mode=0o700)
            result, elapsed = run_json_process(
                dpm_command(
                    dpm_binary,
                    model,
                    store,
                    backend,
                    runtime_library_dir,
                    args.num_cpu_threads,
                    args.max_output_tokens,
                    args.input,
                ),
                environment,
                args.timeout_seconds,
            )
            validate_dpm_result(
                result,
                EXPECTED_GEMMA4_SHA256,
                backend,
                canonical_prompt,
            )
            token_ids[(pair_index, arm)] = result["decision_token_ids"]
          output = result["decision_output"]
          require(
              output == calibration["decision_output"],
              f"{arm} output changed at measured pair {pair_index}.",
          )
          full_outputs[(pair_index, arm)] = output
          samples.append(
              compact_sample(
                  pair_index,
                  order_position,
                  arm,
                  started_offset,
                  elapsed,
                  result,
              )
          )
          print(
              f"pair={pair_index + 1} arm={arm} order={order_position + 1} "
              f"latency={elapsed:.3f}s "
              f"window={time.monotonic() - measurement_start:.1f}s",
              file=sys.stderr,
              flush=True,
          )
        require(
            full_outputs[(pair_index, "stock")]
            == full_outputs[(pair_index, "dpm")],
            f"Output bytes differ within pair {pair_index}.",
        )
        pair_index += 1

      measured_window_seconds = time.monotonic() - measurement_start
      require(pair_index > 0, "Benchmark produced no complete comparison pair.")

    print("Hashing the Gemma 4 model after measurement...", file=sys.stderr)
    model_after = fingerprint(model)
    require(model_after == model_before, "The model artifact changed during run.")

    stock_latencies = [
        sample["elapsed_seconds"] for sample in samples if sample["arm"] == "stock"
    ]
    dpm_latencies = [
        sample["elapsed_seconds"] for sample in samples if sample["arm"] == "dpm"
    ]
    require(
        len(stock_latencies) == len(dpm_latencies) == pair_index,
        "Benchmark did not complete balanced interleaved pairs.",
    )
    stock_summary = latency_summary(stock_latencies)
    dpm_summary = latency_summary(dpm_latencies)
    paired_ratios = [
        dpm_latencies[index] / stock_latencies[index]
        for index in range(pair_index)
    ]
    stock_engine_create = [
        sample["internal_timing_ms"]["engine_create"] / 1000.0
        for sample in samples
        if sample["arm"] == "stock"
    ]
    dpm_engine_create = [
        sample["internal_timing_ms"]["engine_create"] / 1000.0
        for sample in samples
        if sample["arm"] == "dpm"
    ]
    stock_model_ready_request = [
        (
            sample["internal_timing_ms"]["session_create"]
            + sample["internal_timing_ms"]["prefill"]
            + sample["internal_timing_ms"]["decode"]
        )
        / 1000.0
        for sample in samples
        if sample["arm"] == "stock"
    ]
    dpm_model_ready_request = [
        sample["internal_timing_ms"]["dpm_turn"] / 1000.0
        for sample in samples
        if sample["arm"] == "dpm"
    ]
    dpm_pre_engine_setup = [
        sample["internal_timing_ms"]["pre_engine_setup"] / 1000.0
        for sample in samples
        if sample["arm"] == "dpm"
    ]
    dpm_runtime_setup = [
        sample["internal_timing_ms"]["dpm_runtime_setup"] / 1000.0
        for sample in samples
        if sample["arm"] == "dpm"
    ]
    token_parity = all(
        token_ids[(index, "stock")] == token_ids[(index, "dpm")]
        for index in range(pair_index)
    )
    output_hashes = sorted({sample["output_sha256"] for sample in samples})

    receipt = {
        "schema": "litert-lm-vs-litert-lmx-benchmark.v1",
        "status": "passed",
        "scope": {
            "measurement": "cold-process end-to-end latency",
            "model_load_included": True,
            "warmup_excluded": True,
            "dpm_fresh_store_per_sample": True,
            "dpm_replay_or_recovery_allowed": False,
            "alternating_order": True,
            "target_duration_seconds": args.duration_seconds,
            "actual_measured_window_seconds": measured_window_seconds,
            "completed_pairs": pair_index,
            "raw_results_committed": False,
            "not_claimed": [
                "steady-state in-process token throughput",
                "performance of an unmeasured backend",
                "independent regeneration determinism on arbitrary hardware",
            ],
        },
        "fairness_controls": {
            "same_unmodified_model_sha256": EXPECTED_GEMMA4_SHA256,
            "same_model_visible_prompt_sha256": sha256_bytes(
                canonical_prompt_bytes
            ),
            "same_model_visible_prompt_bytes": len(canonical_prompt_bytes),
            "same_backend": backend,
            "same_token_selection": (
                "deterministic argmax with lowest-token-index tie break: "
                "stock CPU TOP_P(k=1), LiteRT-LMx CPU GREEDY"
            ),
            "same_max_output_tokens": args.max_output_tokens,
            "same_cpu_threads": (
                args.num_cpu_threads if backend == "cpu" else None
            ),
            "cache_mode": "disabled",
            "fixed_input_timestamp_us": TIMESTAMP_US,
            "fixed_response_timestamp_us": RESPONSE_TIMESTAMP_US,
        },
        "artifacts": {
            "model": {
                "path": str(model),
                "size": model_before["size"],
                "sha256": model_before["sha256"],
                "unchanged_before_after": True,
            },
            "stock_litert_lm": {
                "checkout": str(stock_checkout),
                "revision": stock_revision,
                "tracked_source_clean": True,
                "probe_contains_dpm_code": False,
                "binary": str(stock_binary),
                "binary_sha256": sha256_file(stock_binary),
            },
            "litert_lmx": {
                "checkout": str(lmx_checkout),
                "revision": lmx_revision,
                "tracked_source_clean": True,
                "binary": str(dpm_binary),
                "binary_sha256": sha256_file(dpm_binary),
            },
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpu_count": os.cpu_count(),
        },
        "warmup": {
            "dpm_seconds": dpm_warmup_seconds,
            "stock_seconds": stock_warmup_seconds,
            "output_sha256": sha256_text(calibration["decision_output"]),
            "output_bytes": len(calibration["decision_output"].encode("utf-8")),
        },
        "verification": {
            "all_output_bytes_identical": len(output_hashes) == 1,
            "unique_output_sha256": output_hashes,
            "dpm_exact_token_ids_stable": len(
                {
                    tuple(token_ids[(index, "dpm")])
                    for index in range(pair_index)
                }
            ) == 1,
            "stock_response_token_ids_stable": len(
                {
                    tuple(token_ids[(index, "stock")])
                    for index in range(pair_index)
                }
            ) == 1,
            "cross_arm_token_ids_identical": token_parity,
            "cross_arm_token_note": (
                "Stock Responses token IDs and DPM exact processed-history "
                "deltas have different API semantics; text-byte equality is "
                "the required cross-arm output check."
            ),
        },
        "summary": {
            "stock_litert_lm": stock_summary,
            "litert_lmx_dpm": dpm_summary,
            "dpm_over_stock_median_latency_ratio": (
                dpm_summary["median_seconds"] / stock_summary["median_seconds"]
            ),
            "dpm_minus_stock_median_seconds": (
                dpm_summary["median_seconds"] - stock_summary["median_seconds"]
            ),
            "median_paired_latency_ratio": statistics.median(paired_ratios),
            "p95_paired_latency_ratio": percentile(paired_ratios, 0.95),
            "phase_latency": {
                "stock_engine_create": latency_summary(stock_engine_create),
                "dpm_engine_create": latency_summary(dpm_engine_create),
                "stock_model_ready_request": latency_summary(
                    stock_model_ready_request
                ),
                "dpm_model_ready_durable_turn": latency_summary(
                    dpm_model_ready_request
                ),
                "dpm_pre_engine_setup": latency_summary(dpm_pre_engine_setup),
                "dpm_runtime_setup": latency_summary(dpm_runtime_setup),
                "dpm_over_stock_model_ready_request_median_ratio": (
                    statistics.median(dpm_model_ready_request)
                    / statistics.median(stock_model_ready_request)
                ),
            },
        },
        "samples": samples,
    }
    require(
        receipt["verification"]["all_output_bytes_identical"] is True,
        "Measured output hashes were not identical.",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    compact = {
        "status": receipt["status"],
        "receipt": str(output_path),
        "actual_measured_window_seconds": measured_window_seconds,
        "completed_pairs": pair_index,
        "all_output_bytes_identical": True,
        "stock_median_seconds": stock_summary["median_seconds"],
        "dpm_median_seconds": dpm_summary["median_seconds"],
        "dpm_over_stock_median_latency_ratio": receipt["summary"][
            "dpm_over_stock_median_latency_ratio"
        ],
        "dpm_over_stock_model_ready_request_median_ratio": (
            receipt["summary"]["phase_latency"]
            ["dpm_over_stock_model_ready_request_median_ratio"]
        ),
    }
    print(json.dumps(compact, indent=2, sort_keys=True))
    return 0
  except (BenchmarkFailure, OSError, subprocess.SubprocessError) as error:
    print(f"Comparison benchmark error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
