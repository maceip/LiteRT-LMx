#!/usr/bin/env python3
"""Manual acceptance test for DPM with the unmodified published Gemma 4 model.

This runner intentionally has no model-builder or model-transformation path. It
accepts an already published .litertlm plus a built dpm_main executable, runs
independent durable stores, and proves the model artifact is unchanged.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence


EXPECTED_MODEL_SHA256 = (
    "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c"
)
EXPECTED_MODEL_SIZE = 2_588_147_712
CATALOG_KEY_ENVIRONMENT = "LITERT_LMX_DPM_CATALOG_KEY"
CATALOG_KEY = (
    "litert-lmx-stock-gemma4-acceptance-key-material-2026-08-23"
)
LOG_ID = "stock-gemma4-read-only-model"
CASE_ID = "deterministic-structured-memory"
FACT_OPERATION_ID = "set-profile-name"
RECALL_OPERATION_ID = "recall-profile-name"
FACT_ID = "profile.name"
FACT_VALUE = "Ada Lovelace"
RECALL_PROMPT = "What is the name in MEMORY? Answer with only the value."


class AcceptanceFailure(RuntimeError):
  """A product-contract assertion failed."""


def require(condition: bool, message: str) -> None:
  if not condition:
    raise AcceptanceFailure(message)


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as source:
    while chunk := source.read(8 * 1024 * 1024):
      digest.update(chunk)
  return digest.hexdigest()


def model_fingerprint(path: Path) -> dict[str, Any]:
  metadata = path.stat()
  return {
      "device": metadata.st_dev,
      "inode": metadata.st_ino,
      "mode": stat.S_IMODE(metadata.st_mode),
      "uid": metadata.st_uid,
      "gid": metadata.st_gid,
      "size": metadata.st_size,
      "mtime_ns": metadata.st_mtime_ns,
      "sha256": sha256_file(path),
  }


def direct_directory_entries(path: Path) -> list[str]:
  return sorted(entry.name for entry in path.iterdir())


def run_dpm(
    binary: Path,
    flags: Sequence[str],
    timeout_seconds: int,
) -> tuple[dict[str, Any], float]:
  environment = os.environ.copy()
  environment[CATALOG_KEY_ENVIRONMENT] = CATALOG_KEY
  command = [str(binary), *flags]
  started = time.monotonic()
  try:
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        env=environment,
    )
  except subprocess.TimeoutExpired as error:
    raise AcceptanceFailure(
        f"DPM invocation exceeded {timeout_seconds} seconds"
    ) from error
  elapsed = time.monotonic() - started
  if completed.returncode != 0:
    raise AcceptanceFailure(
        "DPM invocation failed with exit code "
        f"{completed.returncode}: {completed.stderr.strip()}"
    )
  try:
    result = json.loads(completed.stdout)
  except json.JSONDecodeError as error:
    raise AcceptanceFailure(
        "DPM did not emit one JSON result; stdout was: "
        f"{completed.stdout[-2000:]}"
    ) from error
  require(result.get("status") == "ok", "DPM result did not report status=ok")
  return result, elapsed


def normal_flags(
    model: Path,
    storage_root: Path,
    operation_id: str,
    backend: str,
    runtime_library_dir: Path | None,
    num_cpu_threads: int,
    max_output_tokens: int,
    timestamp_us: int,
    response_timestamp_us: int,
    fact: bool,
) -> list[str]:
  flags = [
      f"--model_path={model}",
      f"--storage_root={storage_root}",
      f"--log_id={LOG_ID}",
      f"--case_id={CASE_ID}",
      f"--operation_id={operation_id}",
      f"--backend={backend}",
      f"--max_output_tokens={max_output_tokens}",
      f"--timestamp_us={timestamp_us}",
      f"--response_timestamp_us={response_timestamp_us}",
  ]
  if runtime_library_dir is not None:
    flags.append(f"--runtime_library_dir={runtime_library_dir}")
  if backend == "cpu":
    flags.append(f"--num_cpu_threads={num_cpu_threads}")
  if fact:
    flags.extend((f"--fact_id={FACT_ID}", f"--fact_value={FACT_VALUE}"))
  else:
    flags.append(f"--input={RECALL_PROMPT}")
  return flags


def recover_only_flags(storage_root: Path) -> list[str]:
  return [
      f"--storage_root={storage_root}",
      f"--log_id={LOG_ID}",
      f"--case_id={CASE_ID}",
      f"--operation_id={RECALL_OPERATION_ID}",
      "--recover_only",
  ]


def without_storage_root(result: dict[str, Any]) -> dict[str, Any]:
  normalized = copy.deepcopy(result)
  normalized.pop("storage_root", None)
  return normalized


def assert_model_identity(result: dict[str, Any]) -> None:
  require(
      result["identity"]["model_artifact_sha256"] == EXPECTED_MODEL_SHA256,
      "receipt identity does not bind the published Gemma 4 artifact",
  )
  product = result["product_capabilities"]
  model = product["ordinary_litertlm_model"]
  require(model["supported"] is True, "ordinary .litertlm support not advertised")
  require(
      model["opened_read_only_this_invocation"] is True,
      "model was not advertised as opened read-only",
  )
  for requirement in (
      "model_modification_required",
      "model_repackaging_required",
      "dpm_model_metadata_required",
  ):
    require(model[requirement] is False, f"unexpected requirement: {requirement}")
  require(
      model["verified_model_sha256"] == EXPECTED_MODEL_SHA256,
      "product capability reports another model hash",
  )


def assert_capability_boundary(
    result: dict[str, Any], expected_backend: str
) -> None:
  require(
      result["execution"]["configured_model_inference_backend"].lower() ==
      expected_backend.lower(),
      "DPM did not report the requested model-inference backend",
  )
  identity = result["identity"]
  if identity["backend_identity_qualified"]:
    require(
        identity["runtime_artifact_sha256"] is not None and
        identity["inference_profile_sha256"] is not None,
        "qualified backend identity omitted its runtime or profile hash",
    )
    require(
        identity["backend_identity_provenance"] ==
        "durable-producing-execution-receipt",
        "qualified backend identity has unclear provenance",
    )
  else:
    require(
        identity["runtime_artifact_sha256"] is None and
        identity["inference_profile_sha256"] is None,
        "unqualified backend identity exposed partial strong-claim hashes",
    )
  require(
      identity["backend_identity_required_for_ordinary_dpm"] is False,
      "backend identity incorrectly gates ordinary DPM",
  )
  product = result["product_capabilities"]
  require(
      product["runtime_capabilities_observed_this_invocation"] is True,
      "runtime capabilities were not observed",
  )
  memory = product["deterministic_structured_memory"]
  require(memory["available"] is True, "structured memory baseline unavailable")
  require(
      memory["required_for_ordinary_dpm"] is True,
      "structured memory is not marked as the baseline",
  )
  require(
      memory["requires_qualified_backend_identity"] is False,
      "structured memory incorrectly requires qualified backend identity",
  )
  token_selection = product["deterministic_cpu_token_selection"]
  require(
      token_selection["available"] is True,
      "Gemma 4 execution did not pin deterministic CPU token selection",
  )
  require(
      token_selection["required_for_ordinary_dpm"] is False,
      "CPU token selection incorrectly gates ordinary DPM",
  )
  exact_output = product["exact_output_regeneration"]
  require(
      exact_output["required_for_ordinary_dpm"] is False,
      "exact-output regeneration incorrectly gates ordinary DPM",
  )
  require(
      exact_output["requires_qualified_backend_identity"] is True,
      "exact-output regeneration omitted its backend-identity requirement",
  )
  capsule = product["capsule_restore"]
  require(
      capsule["required_for_ordinary_dpm"] is False,
      "capsule restore incorrectly gates ordinary DPM",
  )
  require(
      capsule["requires_qualified_backend_identity"] is True,
      "capsule restore omitted its backend-identity requirement",
  )
  require(
      capsule["available"] is False,
      "this acceptance path unexpectedly advertised capsule restoration",
  )
  fallback = product["fresh_session_full_prefill_fallback"]
  require(fallback["available"] is True, "full-prefill fallback unavailable")
  require(
      fallback["required_when_capsule_restore_is_unavailable"] is True,
      "full-prefill fallback is not bound to missing capsule support",
  )


def assert_recovered_result(
    original: dict[str, Any], recovered: dict[str, Any]
) -> None:
  for field in ("projected_memory", "decision_output", "decision_token_ids"):
    require(recovered[field] == original[field], f"recovery changed {field}")
  for field in (
      "backend_identity_qualified",
      "backend_identity_provenance",
      "model_artifact_sha256",
      "runtime_artifact_sha256",
      "inference_profile_sha256",
      "dpm_reducer_contract_sha256",
      "dpm_projector_config_sha256",
  ):
    require(
        recovered["identity"][field] == original["identity"][field],
        f"recovery changed identity field {field}",
    )
  for field in (
      "projection_manifest_sha256",
      "projection_evidence_sha256",
      "agent_evidence_sha256",
      "source_prefix_sha256",
      "agent_request_sha256",
      "agent_transcript_sha256",
  ):
    require(
        recovered["execution"][field] == original["execution"][field],
        f"recovery changed evidence field {field}",
    )


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model_path", required=True, type=Path)
  parser.add_argument("--dpm_binary", required=True, type=Path)
  parser.add_argument("--storage_parent", type=Path)
  parser.add_argument(
      "--backend",
      default="cpu",
      help="backend for fact turns and, by default, recall turns",
  )
  parser.add_argument(
      "--recall_backend",
      help=(
          "optional different backend for recall and committed recovery; "
          "exercises one durable log across delegates"
      ),
  )
  parser.add_argument(
      "--runtime_library_dir",
      type=Path,
      help="directory containing dynamically loaded LiteRT accelerators",
  )
  parser.add_argument("--num_cpu_threads", type=int, default=4)
  parser.add_argument("--max_output_tokens", type=int, default=16)
  parser.add_argument("--timeout_seconds", type=int, default=600)
  return parser.parse_args(argv)


def acceptance_main(args: argparse.Namespace) -> dict[str, Any]:
  model = args.model_path.resolve(strict=True)
  binary = args.dpm_binary.resolve(strict=True)
  require(model.is_file(), "--model_path is not a regular file")
  require(not model.is_symlink(), "--model_path must not be a symlink")
  require(binary.is_file(), "--dpm_binary is not a regular file")
  require(os.access(binary, os.X_OK), "--dpm_binary is not executable")
  require(args.num_cpu_threads > 0, "--num_cpu_threads must be positive")
  require(args.max_output_tokens > 0, "--max_output_tokens must be positive")
  require(args.timeout_seconds > 0, "--timeout_seconds must be positive")
  recall_backend = args.recall_backend or args.backend

  runtime_library_dir = None
  if args.runtime_library_dir is not None:
    runtime_library_dir = args.runtime_library_dir.resolve(strict=True)
    require(
        runtime_library_dir.is_dir(),
        "--runtime_library_dir is not a directory",
    )

  storage_parent = None
  if args.storage_parent is not None:
    storage_parent = args.storage_parent.resolve(strict=True)
    require(storage_parent.is_dir(), "--storage_parent is not a directory")

  before = model_fingerprint(model)
  require(
      before["sha256"] == EXPECTED_MODEL_SHA256,
      "--model_path is not the published Gemma 4 acceptance artifact",
  )
  require(
      before["size"] == EXPECTED_MODEL_SIZE,
      "published Gemma 4 artifact has an unexpected byte size",
  )
  parent_entries_before = direct_directory_entries(model.parent)

  timings: dict[str, float] = {}
  with tempfile.TemporaryDirectory(
      prefix="litert-lmx-gemma4-stock-acceptance-",
      dir=storage_parent,
  ) as temporary_root:
    root = Path(temporary_root)
    stores = (root / "store-a", root / "store-b")
    fact_results = []
    recall_results = []

    for index, store in enumerate(stores):
      label = chr(ord("a") + index)
      print(f"Running independent store {label} fact turn...", file=sys.stderr)
      fact, elapsed = run_dpm(
          binary,
          normal_flags(
              model,
              store,
              FACT_OPERATION_ID,
              args.backend,
              runtime_library_dir,
              args.num_cpu_threads,
              args.max_output_tokens,
              timestamp_us=1_000_000,
              response_timestamp_us=1_000_001,
              fact=True,
          ),
          args.timeout_seconds,
      )
      timings[f"store_{label}_fact_seconds"] = elapsed
      assert_model_identity(fact)
      assert_capability_boundary(fact, args.backend)
      fact_results.append(fact)

      print(f"Running independent store {label} recall turn...", file=sys.stderr)
      recall, elapsed = run_dpm(
          binary,
          normal_flags(
              model,
              store,
              RECALL_OPERATION_ID,
              recall_backend,
              runtime_library_dir,
              args.num_cpu_threads,
              args.max_output_tokens,
              timestamp_us=2_000_000,
              response_timestamp_us=2_000_001,
              fact=False,
          ),
          args.timeout_seconds,
      )
      timings[f"store_{label}_recall_seconds"] = elapsed
      assert_model_identity(recall)
      assert_capability_boundary(recall, recall_backend)
      require(
          recall["decision_output"].strip() == FACT_VALUE,
          "Gemma 4 did not recall the deterministic structured fact",
      )
      recall_results.append(recall)

    require(
        without_storage_root(fact_results[0]) ==
        without_storage_root(fact_results[1]),
        "independent fact-turn receipts differ",
    )
    require(
        without_storage_root(recall_results[0]) ==
        without_storage_root(recall_results[1]),
        "independent recall-turn receipts differ",
    )

    print("Recovering the committed recall after loading the model...", file=sys.stderr)
    committed_recovery, elapsed = run_dpm(
        binary,
        normal_flags(
            model,
            stores[0],
            RECALL_OPERATION_ID,
            recall_backend,
            runtime_library_dir,
            args.num_cpu_threads,
            args.max_output_tokens,
            timestamp_us=2_000_000,
            response_timestamp_us=2_000_001,
            fact=False,
        ),
        args.timeout_seconds,
    )
    timings["committed_recovery_with_model_seconds"] = elapsed
    assert_model_identity(committed_recovery)
    assert_capability_boundary(committed_recovery, recall_backend)
    assert_recovered_result(recall_results[0], committed_recovery)
    require(
        committed_recovery["execution"]["committed_log_recovery"] is True,
        "duplicate operation did not use committed-log recovery",
    )
    require(
        committed_recovery["execution"]
        ["model_inference_executed_this_invocation"] is False,
        "duplicate operation unexpectedly executed inference",
    )

    print("Recovering the committed recall without a model...", file=sys.stderr)
    model_free_recovery, elapsed = run_dpm(
        binary,
        recover_only_flags(stores[0]),
        args.timeout_seconds,
    )
    timings["model_free_recovery_seconds"] = elapsed
    assert_recovered_result(recall_results[0], model_free_recovery)
    require(
        model_free_recovery["execution"]
        ["litert_engine_loaded_this_invocation"] is False,
        "recover-only unexpectedly loaded the LiteRT engine",
    )
    require(
        model_free_recovery["execution"]
        ["model_inference_executed_this_invocation"] is False,
        "recover-only unexpectedly executed inference",
    )
    require(
        model_free_recovery["product_capabilities"]["durable_log_recovery"]
        ["model_required"] is False,
        "recover-only reports that a model is required",
    )

    accepted_token_ids = recall_results[0]["decision_token_ids"]
    accepted_identity = recall_results[0]["identity"]

  after = model_fingerprint(model)
  parent_entries_after = direct_directory_entries(model.parent)
  require(after == before, "DPM changed the published model file")
  require(
      parent_entries_after == parent_entries_before,
      "DPM created or removed an artifact next to the published model",
  )

  return {
      "status": "passed",
      "contract": "ordinary-read-only-litertlm-with-external-dpm-memory",
      "model_path": str(model),
      "model_sha256_before": before["sha256"],
      "model_sha256_after": after["sha256"],
      "model_bytes": before["size"],
      "model_metadata_unchanged": after == before,
      "model_directory_entries_unchanged": (
          parent_entries_after == parent_entries_before
      ),
      "model_builder_invoked": False,
      "model_transformation_invoked": False,
      "fact_model_inference_backend": args.backend,
      "recall_model_inference_backend": recall_backend,
      "cross_backend_log_continuity": args.backend != recall_backend,
      "independent_store_receipts_identical": True,
      "recalled_value": FACT_VALUE,
      "decision_token_ids": accepted_token_ids,
      "model_artifact_identity_sha256": accepted_identity[
          "model_artifact_sha256"
      ],
      "runtime_artifact_identity_sha256": accepted_identity[
          "runtime_artifact_sha256"
      ],
      "inference_profile_identity_sha256": accepted_identity[
          "inference_profile_sha256"
      ],
      "committed_recovery_without_inference": True,
      "model_free_recovery": True,
      "capsule_restore_required": False,
      "timings": timings,
  }


def main(argv: Sequence[str]) -> int:
  try:
    result = acceptance_main(parse_args(argv))
  except (AcceptanceFailure, OSError, KeyError, TypeError) as error:
    print(f"Gemma 4 stock-model acceptance FAILED: {error}", file=sys.stderr)
    return 1
  print(json.dumps(result, indent=2, sort_keys=True))
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
