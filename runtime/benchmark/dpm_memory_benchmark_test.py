#!/usr/bin/env python3

from __future__ import annotations

import unittest

from runtime.benchmark import dpm_memory_benchmark as benchmark


class DPMMemoryBenchmarkHelpersTest(unittest.TestCase):

  def test_percentile_and_distribution(self) -> None:
    values = [4.0, 1.0, 3.0, 2.0]
    self.assertEqual(benchmark.percentile(values, 0.5), 2.5)
    self.assertAlmostEqual(benchmark.percentile(values, 0.95), 3.85)
    summary = benchmark.distribution(values)
    self.assertEqual(summary["samples"], 4)
    self.assertEqual(summary["median"], 2.5)
    self.assertAlmostEqual(summary["population_stddev"], 1.11803398875)

  def test_terminal_stop_normalization_uses_longest_suffix(self) -> None:
    normalized, removed = benchmark.strip_terminal_stop(
        [10, 20, 30, 40], [[40], [30, 40], [99]]
    )
    self.assertEqual(normalized, [10, 20])
    self.assertEqual(removed, [30, 40])
    unchanged, removed = benchmark.strip_terminal_stop([10, 20], [[40]])
    self.assertEqual(unchanged, [10, 20])
    self.assertEqual(removed, [])

  def test_cross_arm_tokens_allows_only_terminal_stop_difference(self) -> None:
    grouped = {
        "recall": [
            {
                "output_bytes_equal_dpm_workload": True,
                "stock_response_token_ids": [7, 8],
                "dpm_exact_token_ids": [7, 8, 106],
            }
        ]
    }
    result = benchmark.validate_cross_arm_tokens(grouped, [[1], [50], [106]])
    self.assertTrue(
        result[
            "all_content_token_ids_equal_for_exact_output_samples_after_terminal_stop_normalization"
        ]
    )
    self.assertEqual(
        result["terminal_stop_sequences_removed_when_present"], [[106]]
    )

  def test_cross_arm_tokens_records_content_difference(self) -> None:
    grouped = {
        "recall": [
            {
                "output_bytes_equal_dpm_workload": True,
                "stock_response_token_ids": [7, 9],
                "dpm_exact_token_ids": [7, 8, 106],
            }
        ]
    }
    result = benchmark.validate_cross_arm_tokens(grouped, [[106]])
    self.assertFalse(
        result[
            "all_content_token_ids_equal_for_exact_output_samples_after_terminal_stop_normalization"
        ]
    )
    self.assertEqual(result["content_token_mismatches"], 1)


if __name__ == "__main__":
  unittest.main()
