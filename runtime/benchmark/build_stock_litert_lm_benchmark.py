#!/usr/bin/env python3
"""Builds the neutral benchmark probe against an unmodified LiteRT-LM tree.

The stock checkout's tracked files must be clean and remain unchanged. This
script adds only an untracked runtime/benchmark package containing the neutral
probe, then asks that checkout's Bazel configuration to build it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Sequence


class StockBuildFailure(RuntimeError):
  """The stock source or resulting benchmark binary failed validation."""


def require(condition: bool, message: str) -> None:
  if not condition:
    raise StockBuildFailure(message)


def run_text(command: Sequence[str], cwd: Path) -> str:
  completed = subprocess.run(
      command,
      cwd=cwd,
      check=False,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      text=True,
  )
  if completed.returncode != 0:
    raise StockBuildFailure(
        f"Command failed ({' '.join(command)}):\n{completed.stderr.strip()}"
    )
  return completed.stdout.strip()


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as source:
    while chunk := source.read(8 * 1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def validate_revision(revision: str) -> None:
  require(
      len(revision) == 40 and all(char in "0123456789abcdef" for char in revision),
      "--expected_revision must be a full lowercase 40-character Git SHA.",
  )


def main() -> int:
  parser = argparse.ArgumentParser(
      description=(
          "Overlay and build the neutral benchmark probe without changing any "
          "tracked file in a stock LiteRT-LM checkout."
      )
  )
  parser.add_argument("--stock_checkout", type=Path, required=True)
  parser.add_argument("--expected_revision", required=True)
  parser.add_argument("--bazelisk", default="bazelisk")
  parser.add_argument(
      "--metadata_output",
      type=Path,
      help="Optional path for the resulting build metadata JSON.",
  )
  args = parser.parse_args()

  try:
    validate_revision(args.expected_revision)
    stock_checkout = args.stock_checkout.expanduser().resolve(strict=True)
    require(stock_checkout.is_dir(), "--stock_checkout is not a directory.")
    source_dir = Path(__file__).resolve().parent
    source_file = source_dir / "stock_litert_lm_benchmark_main.cc"
    build_file = source_dir / "stock_probe.BUILD"
    require(source_file.is_file() and build_file.is_file(),
            "Benchmark probe source files are missing.")

    actual_revision = run_text(
        ["git", "rev-parse", "HEAD"], cwd=stock_checkout
    )
    require(
        actual_revision == args.expected_revision,
        "Stock checkout revision differs from --expected_revision: "
        f"{actual_revision}",
    )
    tracked_status = run_text(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=stock_checkout,
    )
    require(
        not tracked_status,
        "Stock checkout has tracked changes; refusing to label it stock.",
    )

    overlay_dir = stock_checkout / "runtime" / "benchmark"
    if overlay_dir.exists():
      require(
          overlay_dir.is_dir()
          and (overlay_dir / "stock_litert_lm_benchmark_main.cc").is_file()
          and (overlay_dir / "BUILD").is_file(),
          "Stock runtime/benchmark already exists and is not this probe overlay.",
      )
      require(
          (overlay_dir / "stock_litert_lm_benchmark_main.cc").read_bytes()
          == source_file.read_bytes()
          and (overlay_dir / "BUILD").read_bytes() == build_file.read_bytes(),
          "Existing stock benchmark overlay differs from the requested probe.",
      )
    else:
      overlay_dir.mkdir(parents=True)
      shutil.copyfile(
          source_file, overlay_dir / "stock_litert_lm_benchmark_main.cc"
      )
      shutil.copyfile(build_file, overlay_dir / "BUILD")

    subprocess.run(
        [
            args.bazelisk,
            "build",
            "//runtime/benchmark:stock_litert_lm_benchmark_main",
        ],
        cwd=stock_checkout,
        check=True,
    )
    bazel_bin = Path(
        run_text([args.bazelisk, "info", "bazel-bin"], cwd=stock_checkout)
    )
    binary = (
        bazel_bin
        / "runtime"
        / "benchmark"
        / "stock_litert_lm_benchmark_main"
    ).resolve(strict=True)
    require(binary.is_file(), "Bazel did not produce the stock probe binary.")

    tracked_status_after = run_text(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=stock_checkout,
    )
    require(
        not tracked_status_after,
        "Building the stock probe unexpectedly changed tracked stock source.",
    )
    metadata = {
        "status": "ok",
        "stock_checkout": str(stock_checkout),
        "stock_revision": actual_revision,
        "tracked_stock_source_unchanged": True,
        "additive_untracked_probe": [
            "runtime/benchmark/BUILD",
            "runtime/benchmark/stock_litert_lm_benchmark_main.cc",
        ],
        "binary": str(binary),
        "binary_sha256": sha256_file(binary),
    }
    encoded = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    if args.metadata_output is not None:
      output_path = args.metadata_output.expanduser().resolve()
      output_path.parent.mkdir(parents=True, exist_ok=True)
      output_path.write_text(encoded, encoding="utf-8")
    sys.stdout.write(encoded)
    return 0
  except (OSError, StockBuildFailure, subprocess.SubprocessError) as error:
    print(f"Stock benchmark build error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
