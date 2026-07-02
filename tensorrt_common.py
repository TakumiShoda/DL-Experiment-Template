#!/usr/bin/env python3
"""Shared TensorRT helpers for export and benchmark wrappers.

Where:
  tensorrt_common.py
What:
  Resolves the `trtexec` binary, builds stable command lines, and saves logs.
Why:
  The repository needs one thin place that defines the official-like TensorRT
  invocation so export and benchmark stay aligned.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from rfdetr.export._tensorrt import parse_trtexec_output


def resolve_trtexec_bin(explicit_path: str | None) -> str:
    """Prefer an explicit path, then env, then PATH.

    TensorRT is not a Python-only dependency. Failing early with a concrete
    message is better than a later subprocess error with less context.
    """

    if explicit_path:
        path = Path(explicit_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"trtexec binary not found: {path}")
        return str(path)

    path_from_env = None
    if "TRTEXEC_BIN" in os.environ:
        path_from_env = Path(os.environ["TRTEXEC_BIN"]).expanduser()
        if not path_from_env.exists():
            raise FileNotFoundError(f"TRTEXEC_BIN points to a missing file: {path_from_env}")
        return str(path_from_env)

    path_from_system = shutil.which("trtexec")
    if path_from_system:
        return path_from_system

    raise FileNotFoundError(
        "trtexec was not found. Install TensorRT binaries or set TRTEXEC_BIN=/path/to/trtexec."
    )


def build_trtexec_flags(
    *,
    workspace_mib: int,
    fp16: bool,
    use_cuda_graph: bool,
    use_spin_wait: bool,
    warmup_ms: int,
    avg_runs: int,
    duration_s: int,
    verbose: bool,
    no_data_transfers: bool,
) -> list[str]:
    flags = [f"--memPoolSize=workspace:{workspace_mib}"]
    if fp16:
        flags.append("--fp16")
    if use_cuda_graph:
        flags.append("--useCudaGraph")
    if use_spin_wait:
        flags.append("--useSpinWait")
    if no_data_transfers:
        flags.append("--noDataTransfers")
    flags.extend(
        [
            f"--warmUp={warmup_ms}",
            f"--avgRuns={avg_runs}",
            f"--duration={duration_s}",
        ]
    )
    if verbose:
        flags.append("--verbose")
    return flags


def build_trtexec_env(command_or_binary: str) -> dict[str, str]:
    """Attach TensorRT tar-layout libs when the binary is outside system paths."""

    env = os.environ.copy()
    trtexec_path = Path(command_or_binary).expanduser()
    if "/" in command_or_binary:
        # TensorRT tar installs keep shared libraries next to the binary under
        # ../lib. Prepending that directory avoids forcing the user to export
        # LD_LIBRARY_PATH manually for every benchmark command.
        candidate_lib_dir = trtexec_path.resolve().parent.parent / "lib"
        if candidate_lib_dir.exists():
            current = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = (
                f"{candidate_lib_dir}:{current}" if current else str(candidate_lib_dir)
            )
    return env


def trtexec_supports_flag(binary: str, flag: str) -> bool:
    """Check CLI support against `trtexec --help`.

    TensorRT 11 removed global precision flags such as `--fp16`, so we need a
    capability check instead of assuming a fixed CLI across releases.
    """

    result = subprocess.run(
        [binary, "--help"],
        capture_output=True,
        text=True,
        check=False,
        env=build_trtexec_env(binary),
    )
    help_text = result.stdout + "\n" + result.stderr
    return flag in help_text


def run_trtexec(command: list[str], log_path: Path, dry_run: bool) -> dict[str, object]:
    """Run trtexec, persist logs, and return parsed latency stats.

    The raw stdout/stderr are always written. That makes later incident review
    easier when benchmark numbers look suspicious.
    """

    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = build_trtexec_env(command[0])

    if dry_run:
        stdout = " ".join(command)
        stderr = ""
        returncode = 0
    else:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        stdout = result.stdout
        stderr = result.stderr
        returncode = result.returncode

    log_path.write_text(stdout, encoding="utf-8")
    if stderr:
        log_path.with_suffix(".stderr.log").write_text(stderr, encoding="utf-8")

    if returncode != 0:
        raise RuntimeError(f"trtexec failed with exit code {returncode}. See {log_path}")

    stats = parse_trtexec_output(stdout)
    stats["command"] = command
    stats["dry_run"] = dry_run
    return stats


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
