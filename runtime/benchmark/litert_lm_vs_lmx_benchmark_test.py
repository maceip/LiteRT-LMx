#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import unittest

from runtime.benchmark import litert_lm_vs_lmx_benchmark as benchmark


class BenchmarkHelpersTest(unittest.TestCase):

  def test_percentile_interpolates_sorted_values(self) -> None:
    self.assertEqual(benchmark.percentile([4.0, 1.0, 3.0, 2.0], 0.5), 2.5)
    self.assertAlmostEqual(
        benchmark.percentile([1.0, 2.0, 3.0, 4.0], 0.95), 3.85
    )

  def test_latency_summary_reports_cold_process_rate(self) -> None:
    summary = benchmark.latency_summary([10.0, 20.0, 30.0])
    self.assertEqual(summary["samples"], 3)
    self.assertEqual(summary["median_seconds"], 20.0)
    self.assertEqual(summary["mean_invocations_per_minute"], 3.0)

  def test_commands_pin_same_model_backend_and_token_limit(self) -> None:
    model = Path("/model/gemma4.litertlm")
    dpm = benchmark.dpm_command(
        Path("/bin/dpm"),
        model,
        Path("/store"),
        "cpu",
        None,
        4,
        32,
        "input",
    )
    stock = benchmark.stock_command(
        Path("/bin/stock"),
        model,
        Path("/prompt"),
        "cpu",
        4,
        32,
    )
    for required in (
        "--model_path=/model/gemma4.litertlm",
        "--backend=cpu",
        "--max_output_tokens=32",
        "--num_cpu_threads=4",
        "--enable_ynnpack=false",
    ):
      self.assertIn(required, dpm)
      self.assertIn(required, stock)
    self.assertIn("--include_canonical_agent_input=true", dpm)
    self.assertIn("--include_benchmark_timing=true", dpm)

  def test_validate_stock_result_rejects_prompt_template(self) -> None:
    result = {
        "status": "ok",
        "runtime": "stock-litert-lm-engine-api",
        "configured_model_inference_backend": "CPU",
        "prompt_bytes": 10,
        "decision_output": "ok",
        "profile": {
            "prompt_template_applied": True,
            "num_output_candidates": 1,
            "sampler_backend": "cpu",
            "sampler_type": "top_p_k1_argmax",
            "argmax_equivalent_to_dpm_greedy": True,
            "top_k": 1,
        },
    }
    with self.assertRaisesRegex(benchmark.BenchmarkFailure, "pinned"):
      benchmark.validate_stock_result(result, "cpu", 10)


if __name__ == "__main__":
  unittest.main()
