#!/usr/bin/env python3
"""Compare the memory path users actually experience in LiteRT-LM and DPM.

The runner coordinates two resident-engine probes over the same calibrated
Gemma 4 turn sequence:

* stock LiteRT-LM keeps one ordinary incremental session per journey;
* LiteRT-LMx directly executes DPM's exact full-replay request; and
* production DPM adds reduction, durability, authentication, and receipts.

Engine initialization and warmup are recorded but excluded. The probes time
ordinary session, prefill, decode, and DPM calls; they do not enable benchmark
controls that would truncate prompts or force a different decode length.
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
EXPECTED_STOCK_REVISION = "a8a8c4456e611cd84ee21ea92044993cf0f12486"
EXPECTED_FULL_CELLS = {
    "fixed-memory/recall-after-1-turns",
    "fixed-memory/recall-after-8-turns",
    "growing-memory/remember-1-facts",
    "growing-memory/recall-1-facts",
    "growing-memory/remember-8-facts",
    "growing-memory/recall-8-facts",
}
EXPECTED_QUICK_CELLS = {
    "fixed-memory/recall-after-1-turns",
    "growing-memory/remember-1-facts",
    "growing-memory/recall-1-facts",
}


class BenchmarkFailure(RuntimeError):
  """The workload, fairness controls, or a measured probe failed."""


def require(condition: bool, message: str) -> None:
  if not condition:
    raise BenchmarkFailure(message)


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as source:
    while chunk := source.read(8 * 1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def fingerprint(path: Path) -> dict[str, int | str]:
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


def run_probe(command: Sequence[str], timeout_seconds: int) -> float:
  """Runs a probe while leaving its progress stream visible to the user."""
  started = time.monotonic()
  try:
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        # Probe progress remains visible instead of being buffered for minutes.
        stderr=None,
        text=True,
        timeout=timeout_seconds,
    )
  except subprocess.TimeoutExpired as error:
    raise BenchmarkFailure(
        f"Probe exceeded its {timeout_seconds}-second timeout: {command[0]}"
    ) from error
  elapsed = time.monotonic() - started
  if completed.returncode != 0:
    raise BenchmarkFailure(
        f"Probe failed ({command[0]}, exit {completed.returncode}). "
        f"stdout: {completed.stdout[-2000:]}"
    )
  try:
    compact = json.loads(completed.stdout)
  except json.JSONDecodeError as error:
    raise BenchmarkFailure(
        f"Probe did not emit one JSON status object: {command[0]}"
    ) from error
  require(
      isinstance(compact, dict) and compact.get("status") == "passed",
      f"Probe did not report status=passed: {command[0]}",
  )
  return elapsed


def read_receipt(path: Path) -> dict[str, Any]:
  try:
    receipt = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as error:
    raise BenchmarkFailure(f"Invalid benchmark receipt: {path}") from error
  require(isinstance(receipt, dict), f"Receipt is not an object: {path}")
  return receipt


def percentile(values: Sequence[float], fraction: float) -> float:
  require(values, "Cannot summarize an empty measurement set.")
  require(0.0 <= fraction <= 1.0, "Percentile fraction is outside [0, 1].")
  ordered = sorted(values)
  if len(ordered) == 1:
    return ordered[0]
  position = fraction * (len(ordered) - 1)
  lower = math.floor(position)
  upper = math.ceil(position)
  weight = position - lower
  return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def distribution(values: Sequence[float]) -> dict[str, float | int]:
  require(values, "Cannot summarize an empty measurement set.")
  return {
      "samples": len(values),
      "minimum": min(values),
      "median": statistics.median(values),
      "mean": statistics.mean(values),
      "p95": percentile(values, 0.95),
      "maximum": max(values),
      "population_stddev": statistics.pstdev(values),
  }


def strip_terminal_stop(
    token_ids: Sequence[int], stop_sequences: Sequence[Sequence[int]]
) -> tuple[list[int], list[int]]:
  """Removes the longest configured terminal stop sequence, when present."""
  normalized = list(token_ids)
  candidates = sorted(
      (list(sequence) for sequence in stop_sequences if sequence),
      key=len,
      reverse=True,
  )
  for sequence in candidates:
    if len(normalized) >= len(sequence) and normalized[-len(sequence) :] == sequence:
      return normalized[: -len(sequence)], sequence
  return normalized, []


def group_samples(
    samples: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
  grouped: dict[str, list[dict[str, Any]]] = {}
  for sample in samples:
    require(isinstance(sample, dict), "A benchmark sample is not an object.")
    cell_id = sample.get("cell_id")
    require(isinstance(cell_id, str) and cell_id, "A sample has no cell_id.")
    grouped.setdefault(cell_id, []).append(sample)
  return grouped


def metric(
    grouped: dict[str, list[dict[str, Any]]], cell_id: str, field: str
) -> list[float]:
  values: list[float] = []
  for sample in grouped[cell_id]:
    value = sample.get(field)
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{cell_id} sample has no numeric {field}.",
    )
    values.append(float(value))
  return values


def boolean_rate(
    grouped: dict[str, list[dict[str, Any]]], cell_id: str, field: str
) -> dict[str, float | int]:
  values = [sample.get(field) for sample in grouped[cell_id]]
  require(
      values and all(isinstance(value, bool) for value in values),
      f"{cell_id} sample has no boolean {field}.",
  )
  successes = sum(bool(value) for value in values)
  return {
      "samples": len(values),
      "successes": successes,
      "failures": len(values) - successes,
      "success_rate": successes / len(values),
  }


def measured_workload_cells(workload: dict[str, Any]) -> set[str]:
  cells: set[str] = set()
  scenarios = workload.get("scenarios")
  require(isinstance(scenarios, list) and scenarios, "Workload has no scenarios.")
  for scenario in scenarios:
    require(isinstance(scenario, dict), "Workload scenario is not an object.")
    turns = scenario.get("turns")
    require(isinstance(turns, list) and turns, "Workload scenario has no turns.")
    for turn in turns:
      require(isinstance(turn, dict), "Workload turn is not an object.")
      cell_id = turn.get("measure_cell_id")
      if cell_id is not None:
        require(isinstance(cell_id, str) and cell_id, "Invalid measure_cell_id.")
        cells.add(cell_id)
  return cells


def validate_lmx_receipt(
    receipt: dict[str, Any], backend: str, quick_smoke: bool
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
  require(
      receipt.get("schema") == "litert-lmx.dpm-memory-benchmark"
      and receipt.get("format_version") == 1
      and receipt.get("status") == "passed",
      "LiteRT-LMx receipt has the wrong schema, version, or status.",
  )
  artifacts = receipt.get("artifacts")
  require(isinstance(artifacts, dict), "LiteRT-LMx receipt has no artifacts.")
  require(
      artifacts.get("model_sha256") == EXPECTED_GEMMA4_SHA256
      and artifacts.get("model_size") == EXPECTED_GEMMA4_SIZE
      and str(artifacts.get("backend", "")).lower() == backend,
      "LiteRT-LMx did not use the admitted model and backend.",
  )
  verification = receipt.get("verification")
  require(isinstance(verification, dict), "LiteRT-LMx omitted verification.")
  required_checks = (
      "all_dpm_direct_outputs_and_exact_tokens_equal",
      "all_required_memory_recalls_correct",
      "all_model_free_recoveries_equal",
      "model_file_unchanged",
  )
  require(
      all(verification.get(check) is True for check in required_checks),
      "LiteRT-LMx failed output, memory, recovery, or model verification.",
  )
  if not quick_smoke:
    require(
        verification.get(
            "all_independent_store_requests_memory_outputs_and_tokens_equal"
        )
        is True,
        "LiteRT-LMx did not reproduce the same result in independent stores.",
    )
  workload = receipt.get("workload")
  require(
      isinstance(workload, dict)
      and workload.get("schema") == "litert-lmx.dpm-memory-workload"
      and workload.get("format_version") == 1,
      "LiteRT-LMx omitted the versioned stock workload.",
  )
  expected_cells = EXPECTED_QUICK_CELLS if quick_smoke else EXPECTED_FULL_CELLS
  require(
      measured_workload_cells(workload) == expected_cells,
      "LiteRT-LMx workload does not contain the expected memory checkpoints.",
  )
  samples = receipt.get("samples")
  require(isinstance(samples, list) and samples, "LiteRT-LMx has no samples.")
  grouped = group_samples(samples)
  require(set(grouped) == expected_cells, "LiteRT-LMx sample cells are incomplete.")
  return workload, grouped


def validate_stock_receipt(
    receipt: dict[str, Any], backend: str, expected_cells: set[str]
) -> dict[str, list[dict[str, Any]]]:
  require(
      receipt.get("schema") == "stock-litert-lm.incremental-memory-benchmark"
      and receipt.get("format_version") == 1
      and receipt.get("status") == "passed",
      "Stock receipt has the wrong schema, version, or status.",
  )
  profile = receipt.get("profile")
  require(isinstance(profile, dict), "Stock receipt has no profile.")
  require(
      str(profile.get("configured_model_inference_backend", "")).lower()
      == backend
      and profile.get("prompt_template_applied") is False
      and profile.get("sampler") == "cpu_top_p_k1_argmax",
      "Stock probe did not use the expected backend and deterministic profile.",
  )
  verification = receipt.get("verification")
  require(
      isinstance(verification, dict)
      and isinstance(verification.get("all_required_memory_recalls_correct"), bool)
      and verification.get("ordinary_stateful_incremental_session") is True,
      "Stock probe omitted recall outcomes or did not use an incremental session.",
  )
  samples = receipt.get("samples")
  require(isinstance(samples, list) and samples, "Stock receipt has no samples.")
  grouped = group_samples(samples)
  require(set(grouped) == expected_cells, "Stock sample cells are incomplete.")
  return grouped


def validate_cross_arm_tokens(
    stock_grouped: dict[str, list[dict[str, Any]]],
    stop_sequences: Sequence[Sequence[int]],
) -> dict[str, Any]:
  stripped_sequences: set[tuple[int, ...]] = set()
  compared = 0
  content_token_mismatches = 0
  skipped_for_output_difference = 0
  for cell_id, samples in stock_grouped.items():
    for sample in samples:
      if sample.get("output_bytes_equal_dpm_workload") is not True:
        skipped_for_output_difference += 1
        continue
      stock_ids = sample.get("stock_response_token_ids")
      dpm_ids = sample.get("dpm_exact_token_ids")
      require(
          isinstance(stock_ids, list)
          and all(isinstance(value, int) for value in stock_ids)
          and isinstance(dpm_ids, list)
          and all(isinstance(value, int) for value in dpm_ids),
          f"{cell_id} has malformed token IDs.",
      )
      normalized_stock, stock_stop = strip_terminal_stop(stock_ids, stop_sequences)
      normalized_dpm, dpm_stop = strip_terminal_stop(dpm_ids, stop_sequences)
      if normalized_stock != normalized_dpm:
        content_token_mismatches += 1
      if stock_stop:
        stripped_sequences.add(tuple(stock_stop))
      if dpm_stop:
        stripped_sequences.add(tuple(dpm_stop))
      compared += 1
  return {
      "all_content_token_ids_equal_for_exact_output_samples_after_terminal_stop_normalization": (
          content_token_mismatches == 0
      ),
      "compared_exact_output_stock_samples": compared,
      "content_token_mismatches": content_token_mismatches,
      "token_comparison_skipped_for_output_difference": (
          skipped_for_output_difference
      ),
      "terminal_stop_sequences_removed_when_present": [
          list(sequence) for sequence in sorted(stripped_sequences)
      ],
      "api_semantics": (
          "DPM exact processed history can include the terminal stop token; "
          "stock Responses omits it. Only a configured terminal stop suffix "
          "is removed before comparing generated content token IDs."
      ),
  }


def build_cell_summary(
    lmx_grouped: dict[str, list[dict[str, Any]]],
    stock_grouped: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
  summary: dict[str, Any] = {}
  for cell_id in sorted(lmx_grouped):
    stock_turn = distribution(
        metric(stock_grouped, cell_id, "stock_incremental_turn_ms")
    )
    direct_turn = distribution(
        metric(lmx_grouped, cell_id, "lmx_direct_full_replay_turn_ms")
    )
    dpm_turn = distribution(metric(lmx_grouped, cell_id, "dpm_durable_turn_ms"))
    stock_cumulative = distribution(
        metric(stock_grouped, cell_id, "stock_scenario_cumulative_ms")
    )
    dpm_cumulative = distribution(
        metric(lmx_grouped, cell_id, "dpm_scenario_cumulative_ms")
    )
    first = lmx_grouped[cell_id][0]
    summary[cell_id] = {
        "operation": first["operation"],
        "axis_name": first["axis_name"],
        "axis_value": first["axis_value"],
        "memory_and_replay_shape": {
            "prior_committed_turns": first["prior_committed_turns"],
            "canonical_memory_bytes": first["canonical_memory_bytes"],
            "model_visible_memory_bytes": first["model_visible_memory_bytes"],
            "current_input_text_bytes": first["current_input_text_bytes"],
            "lmx_full_replay_text_bytes": first["full_replay_text_bytes"],
            "lmx_full_replay_exact_token_ids": first[
                "full_replay_exact_token_ids"
            ],
            "durable_log_bytes": first["durable_log_bytes"],
        },
        "stock_outcomes": {
            "required_recall_correct": boolean_rate(
                stock_grouped, cell_id, "required_recall_correct"
            ),
            "exact_output_bytes_equal_dpm": boolean_rate(
                stock_grouped, cell_id, "output_bytes_equal_dpm_workload"
            ),
        },
        "turn_latency_ms": {
            "stock_incremental": stock_turn,
            "lmx_direct_full_replay": direct_turn,
            "lmx_dpm_durable": dpm_turn,
            "dpm_minus_direct_full_replay": distribution(
                metric(lmx_grouped, cell_id, "dpm_minus_direct_full_replay_ms")
            ),
            "dpm_framework_excluding_runtime": distribution(
                metric(lmx_grouped, cell_id, "dpm_framework_excluding_runtime_ms")
            ),
            "stock_prefill": distribution(
                metric(stock_grouped, cell_id, "stock_prefill_ms")
            ),
            "stock_decode": distribution(
                metric(stock_grouped, cell_id, "stock_decode_ms")
            ),
            "dpm_over_stock_median_ratio": (
                dpm_turn["median"] / stock_turn["median"]
            ),
            "dpm_minus_stock_median_ms": (
                dpm_turn["median"] - stock_turn["median"]
            ),
            "direct_full_replay_over_stock_median_ratio": (
                direct_turn["median"] / stock_turn["median"]
            ),
            "direct_full_replay_minus_stock_median_ms": (
                direct_turn["median"] - stock_turn["median"]
            ),
        },
        "journey_cumulative_latency_ms": {
            "stock_incremental": stock_cumulative,
            "lmx_dpm_durable": dpm_cumulative,
            "dpm_over_stock_median_ratio": (
                dpm_cumulative["median"] / stock_cumulative["median"]
            ),
            "dpm_minus_stock_median_ms": (
                dpm_cumulative["median"] - stock_cumulative["median"]
            ),
        },
        "durability_latency": {
            "recover_committed_without_model_ms": distribution(
                metric(lmx_grouped, cell_id, "recover_committed_without_model_ms")
            ),
            "cold_full_log_reduce_us": distribution(
                metric(lmx_grouped, cell_id, "cold_full_log_reduce_mean_us")
            ),
        },
    }
  return summary


def lmx_command(
    binary: Path,
    model: Path,
    storage_root: Path,
    output: Path,
    backend: str,
    num_cpu_threads: int,
    enable_ynnpack: bool,
    max_output_tokens: int,
    duration_seconds: float,
    quick_smoke: bool,
) -> list[str]:
  threads = num_cpu_threads if backend == "cpu" else 0
  return [
      str(binary),
      f"--model_path={model}",
      f"--storage_root={storage_root}",
      f"--output={output}",
      f"--backend={backend}",
      f"--num_cpu_threads={threads}",
      f"--enable_ynnpack={'true' if enable_ynnpack else 'false'}",
      f"--max_output_tokens={max_output_tokens}",
      f"--duration_seconds={duration_seconds}",
      f"--quick_smoke={'true' if quick_smoke else 'false'}",
  ]


def stock_command(
    binary: Path,
    model: Path,
    workload: Path,
    output: Path,
    backend: str,
    num_cpu_threads: int,
    enable_ynnpack: bool,
    max_output_tokens: int,
    duration_seconds: float,
) -> list[str]:
  threads = num_cpu_threads if backend == "cpu" else 0
  return [
      str(binary),
      f"--model_path={model}",
      f"--memory_workload_file={workload}",
      f"--output={output}",
      f"--backend={backend}",
      f"--num_cpu_threads={threads}",
      f"--enable_ynnpack={'true' if enable_ynnpack else 'false'}",
      f"--max_output_tokens={max_output_tokens}",
      f"--duration_seconds={duration_seconds}",
  ]


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument("--stock_binary", type=Path, required=True)
  parser.add_argument("--lmx_binary", type=Path, required=True)
  parser.add_argument("--stock_checkout", type=Path, required=True)
  parser.add_argument("--lmx_checkout", type=Path, required=True)
  parser.add_argument("--backend", default="cpu")
  parser.add_argument("--num_cpu_threads", type=int, default=4)
  parser.add_argument("--enable_ynnpack", action="store_true")
  parser.add_argument("--max_output_tokens", type=int, default=16)
  parser.add_argument("--duration_seconds", type=float, default=600.0)
  parser.add_argument(
      "--lmx_fraction",
      type=float,
      default=0.8,
      help="Fraction of measured time assigned to paired LMX direct/DPM work.",
  )
  parser.add_argument("--timeout_seconds", type=int, default=900)
  parser.add_argument(
      "--quick_smoke",
      action="store_true",
      help="Run one reduced journey cycle in each probe, ignoring duration.",
  )
  parser.add_argument("--output", type=Path, required=True)
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  try:
    require(args.duration_seconds > 0.0, "--duration_seconds must be positive.")
    require(0.0 < args.lmx_fraction < 1.0, "--lmx_fraction must be inside (0, 1).")
    require(args.timeout_seconds > 0, "--timeout_seconds must be positive.")
    require(args.max_output_tokens > 0, "--max_output_tokens must be positive.")
    backend = args.backend.lower()
    require(backend, "--backend must be nonempty.")
    if backend == "cpu":
      require(args.num_cpu_threads > 0, "CPU benchmark requires positive threads.")
    else:
      require(
          not args.enable_ynnpack,
          "--enable_ynnpack applies only to the CPU model-inference backend.",
      )

    model = args.model.expanduser().resolve(strict=True)
    stock_binary = args.stock_binary.expanduser().resolve(strict=True)
    lmx_binary = args.lmx_binary.expanduser().resolve(strict=True)
    stock_checkout = args.stock_checkout.expanduser().resolve(strict=True)
    lmx_checkout = args.lmx_checkout.expanduser().resolve(strict=True)
    output_path = args.output.expanduser().resolve()
    require(model.is_file(), "--model is not a regular file.")
    require(stock_binary.is_file(), "--stock_binary is not a regular file.")
    require(lmx_binary.is_file(), "--lmx_binary is not a regular file.")
    require(os.access(stock_binary, os.X_OK), "Stock binary is not executable.")
    require(os.access(lmx_binary, os.X_OK), "LMX binary is not executable.")

    stock_revision = git_revision(stock_checkout)
    lmx_revision = git_revision(lmx_checkout)
    require(
        stock_revision == EXPECTED_STOCK_REVISION,
        "Stock checkout is not the pinned imported LiteRT-LM baseline.",
    )
    require(
        tracked_checkout_clean(stock_checkout),
        "Stock checkout has tracked changes and cannot be called stock.",
    )
    require(
        tracked_checkout_clean(lmx_checkout),
        "LiteRT-LMx checkout has uncommitted tracked changes.",
    )

    print("Hashing the unchanged Gemma 4 model before measurement...", file=sys.stderr)
    model_before = fingerprint(model)
    require(
        model_before["size"] == EXPECTED_GEMMA4_SIZE
        and model_before["sha256"] == EXPECTED_GEMMA4_SHA256,
        "The model is not the admitted published Gemma 4 artifact.",
    )

    lmx_target = args.duration_seconds * args.lmx_fraction
    if args.quick_smoke:
      lmx_target = 1.0
    with tempfile.TemporaryDirectory(prefix="dpm-memory-benchmark-") as temporary:
      temporary_root = Path(temporary)
      lmx_receipt_path = temporary_root / "lmx.json"
      stock_receipt_path = temporary_root / "stock.json"
      print(
          f"Running resident LiteRT-LMx direct/DPM memory arm "
          f"(target {lmx_target:.1f}s)...",
          file=sys.stderr,
          flush=True,
      )
      lmx_wall_seconds = run_probe(
          lmx_command(
              lmx_binary,
              model,
              temporary_root / "stores",
              lmx_receipt_path,
              backend,
              args.num_cpu_threads,
              args.enable_ynnpack,
              args.max_output_tokens,
              lmx_target,
              args.quick_smoke,
          ),
          max(args.timeout_seconds, math.ceil(lmx_target) + 300),
      )
      lmx_receipt = read_receipt(lmx_receipt_path)
      workload, lmx_grouped = validate_lmx_receipt(
          lmx_receipt, backend, args.quick_smoke
      )
      lmx_measured_seconds = float(
          lmx_receipt["measurement"]["actual_duration_seconds"]
      )
      stock_target = max(1.0, args.duration_seconds - lmx_measured_seconds)
      if args.quick_smoke:
        stock_target = 1.0
      print(
          f"Running resident stock incremental-memory arm "
          f"(target {stock_target:.1f}s)...",
          file=sys.stderr,
          flush=True,
      )
      stock_wall_seconds = run_probe(
          stock_command(
              stock_binary,
              model,
              lmx_receipt_path,
              stock_receipt_path,
              backend,
              args.num_cpu_threads,
              args.enable_ynnpack,
              args.max_output_tokens,
              stock_target,
          ),
          max(args.timeout_seconds, math.ceil(stock_target) + 300),
      )
      stock_receipt = read_receipt(stock_receipt_path)
      expected_cells = measured_workload_cells(workload)
      stock_grouped = validate_stock_receipt(
          stock_receipt, backend, expected_cells
      )
      stop_sequences = stock_receipt["profile"].get("stop_token_ids")
      require(isinstance(stop_sequences, list), "Stock receipt has no stop tokens.")
      token_verification = validate_cross_arm_tokens(
          stock_grouped, stop_sequences
      )
      summary_by_cell = build_cell_summary(lmx_grouped, stock_grouped)

      # Preserve the complete child evidence before the temporary directory is
      # removed. Generated receipts remain external benchmark artifacts.
      raw_receipts = {
          "litert_lmx": lmx_receipt,
          "stock_litert_lm": stock_receipt,
      }

    print("Hashing the unchanged Gemma 4 model after measurement...", file=sys.stderr)
    model_after = fingerprint(model)
    require(model_after == model_before, "Gemma 4 changed during the benchmark.")
    stock_measured_seconds = float(
        stock_receipt["measurement"]["actual_duration_seconds"]
    )
    total_measured_seconds = lmx_measured_seconds + stock_measured_seconds
    output_hashes = {
        sample["decision_output"]
        for samples in stock_grouped.values()
        for sample in samples
    }

    receipt = {
        "schema": "litert-lm-vs-litert-lmx-memory-benchmark",
        "format_version": 1,
        "status": "passed",
        "scope": {
            "question": (
                "How much latency does LiteRT-LMx's durable structured-memory "
                "path add to ordinary stock LiteRT-LM incremental memory?"
            ),
            "journeys": [
                "recall one fixed fact immediately and after eight turns",
                "remember and recall while structured memory grows to eight facts",
            ],
            "target_comparison_seconds": args.duration_seconds,
            "actual_comparison_seconds": total_measured_seconds,
            "engine_initialization_excluded": True,
            "warmup_excluded": True,
            "ordinary_runtime_calls_timed_directly": True,
            "benchmark_control_mode_enabled": False,
            "typed_structured_fact_updates": True,
            "natural_language_fact_extraction_measured": False,
        },
        "arms": {
            "stock_incremental": (
                "Pinned unmodified LiteRT-LM Engine API. One resident engine "
                "and one ordinary stateful incremental session per journey; "
                "only the current calibrated memory turn is prefilled."
            ),
            "lmx_direct_full_replay": (
                "Current LiteRT-LMx Engine, fresh session, exact full physical "
                "DPM request, without reducer/log/catalog/receipt work."
            ),
            "lmx_dpm_durable": (
                "Production DPM RunTurn with deterministic reducer, durable "
                "event log, authenticated winner catalog, and receipt."
            ),
        },
        "measurement": {
            "backend": backend,
            "num_cpu_threads": args.num_cpu_threads if backend == "cpu" else None,
            "enable_ynnpack": args.enable_ynnpack if backend == "cpu" else None,
            "max_output_tokens": args.max_output_tokens,
            "lmx_target_seconds": lmx_target,
            "lmx_actual_seconds": lmx_measured_seconds,
            "lmx_process_wall_seconds_including_engine_and_hashing": lmx_wall_seconds,
            "stock_target_seconds": stock_target,
            "stock_actual_seconds": stock_measured_seconds,
            "stock_process_wall_seconds_including_engine_setup": stock_wall_seconds,
            "quick_smoke": args.quick_smoke,
        },
        "fairness_controls": {
            "same_unchanged_model": True,
            "same_calibrated_current_turn_bytes": True,
            "same_exact_current_turn_input_bytes": True,
            "same_required_recall_question_and_expected_value": True,
            "exact_measured_output_bytes_required_to_match": False,
            "unmeasured_stock_filler_output_divergences": stock_receipt[
                "measurement"
            ]["unmeasured_output_divergences"],
            "same_deterministic_argmax_profile": True,
            "same_model_inference_backend": True,
            "same_output_token_limit": True,
            "same_cpu_threads_when_cpu": True,
            "prompt_template_applied": False,
            "cache_mode": "disabled",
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
                "binary": str(stock_binary),
                "binary_sha256": sha256_file(stock_binary),
                "probe_is_additive_and_contains_no_dpm_code": True,
            },
            "litert_lmx": {
                "checkout": str(lmx_checkout),
                "revision": lmx_revision,
                "tracked_source_clean": True,
                "binary": str(lmx_binary),
                "binary_sha256": sha256_file(lmx_binary),
            },
        },
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpu_count": os.cpu_count(),
        },
        "verification": {
            "unique_decision_outputs": sorted(output_hashes),
            "dpm_all_required_memory_recalls_correct": True,
            "stock_all_required_memory_recalls_correct": stock_receipt[
                "verification"
            ]["all_required_memory_recalls_correct"],
            "stock_required_memory_recall_success_rate": stock_receipt[
                "verification"
            ]["required_memory_recall_success_rate"],
            "independent_dpm_stores_reproduced_request_memory_output_and_tokens": (
                not args.quick_smoke
            ),
            "all_model_free_recoveries_equal": True,
            "model_file_unchanged": True,
            **token_verification,
        },
        "summary_by_cell": summary_by_cell,
        "claim_limits": [
            "This measures one published Gemma 4 model on this host and backend.",
            "It does not measure GPU, NPU, TPU, another model, or another host.",
            "It does not claim arbitrary cross-machine exact output determinism.",
            "Stock receives the same DPM-calibrated structured-memory turn bytes; "
            "this isolates execution strategy and durable-harness cost.",
            "Gemma 4 capsule restore is unavailable, so current LiteRT-LMx uses "
            "the correct fresh-session full-replay fallback.",
        ],
        "raw_receipts": raw_receipts,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    headlines: dict[str, Any] = {}
    for cell_id in sorted(summary_by_cell):
      latency = summary_by_cell[cell_id]["turn_latency_ms"]
      headlines[cell_id] = {
          "stock_incremental_median_ms": latency["stock_incremental"]["median"],
          "lmx_direct_full_replay_median_ms": latency[
              "lmx_direct_full_replay"
          ]["median"],
          "lmx_dpm_durable_median_ms": latency["lmx_dpm_durable"]["median"],
          "dpm_over_stock_median_ratio": latency[
              "dpm_over_stock_median_ratio"
          ],
      }
    print(
        json.dumps(
            {
                "status": "passed",
                "receipt": str(output_path),
                "actual_comparison_seconds": total_measured_seconds,
                "model_unchanged": True,
                "headlines": headlines,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
  except (BenchmarkFailure, OSError, subprocess.SubprocessError) as error:
    print(f"DPM memory comparison error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
