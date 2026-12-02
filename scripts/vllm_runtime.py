"""Shared offline vLLM process lifecycle and stage artifact utilities.

Only callers choose when to inspect hardware or start a server. Importing this
module has no process, network, GPU, or filesystem side effects.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from generation_provenance import bundle_rows as bundle_rows
from runner_persistence import atomic_write_bytes
from runner_persistence import read_json as read_json
from runner_persistence import sha256_file as sha256_file

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: Any) -> None:
    """Retain vLLM's unsorted pretty JSON with no trailing newline."""
    atomic_write_bytes(
        path,
        json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"),
        temporary_suffix=f".tmp-{os.getpid()}",
        durable=False,
    )


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def model_name(role: dict[str, Any]) -> str:
    return f"{role['provider']}/{role['model']}"


def local_snapshot_path(model_id: str) -> Path:
    snapshots = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--{model_id.replace('/', '--')}"
        / "snapshots"
    )
    candidates = sorted(
        (path for path in snapshots.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if not (candidate / "config.json").is_file():
            continue
        index = candidate / "model.safetensors.index.json"
        if index.is_file():
            files = {
                candidate / str(filename)
                for filename in (read_json(index).get("weight_map") or {}).values()
            }
            if files and all(path.is_file() for path in files):
                return candidate
        elif any(candidate.glob("*.safetensors")):
            return candidate
    raise FileNotFoundError(f"No complete local snapshot for {model_id}")


def health_ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=3
        ) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def tail(path: Path, lines: int = 60) -> str:
    if not path.exists():
        return ""
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    )


def start_server(
    role: dict[str, Any],
    *,
    vllm: Path,
    port: int,
    parallel: int,
    log_path: Path,
) -> subprocess.Popen[bytes]:
    if health_ready(port):
        raise RuntimeError(f"Port {port} already has a healthy model server")
    name = str(role["model"])
    model_family = str(role.get("model_family") or "")
    command = [
        str(vllm),
        "serve",
        str(local_snapshot_path(name)),
        "--served-model-name",
        name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        str(role.get("dtype") or "auto"),
        "--max-model-len",
        str(max(32768, int(role.get("max_seq_length") or 32768))),
        "--gpu-memory-utilization",
        "0.80",
        "--max-num-seqs",
        str(parallel),
        "--enable-prefix-caching",
        "--generation-config",
        "vllm",
        "--trust-remote-code",
    ]
    if model_family == "gpt_oss":
        command.extend(["--attention-config", '{"backend":"TRITON_ATTN"}'])
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{vllm.parent}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "0",
        }
    )
    if model_family == "gpt_oss":
        environment["TIKTOKEN_ENCODINGS_BASE"] = str(
            ROOT / ".local" / "tiktoken_encodings"
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as output:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"vLLM server for {name} exited with {process.returncode}:\n"
                f"{tail(log_path)}"
            )
        if health_ready(port):
            return process
        time.sleep(5)
    stop_server(process)
    raise TimeoutError(f"vLLM server for {name} did not become ready")


def stop_server(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as output:
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=True,
        )


def ensure_idle_gpu() -> None:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    active = [
        line
        for line in completed.stdout.splitlines()
        if line.strip() and set(part.strip() for part in line.split(",")) != {"[N/A]"}
    ]
    if active:
        raise RuntimeError(
            "GPU already has a compute process; refusing to overlap experiments"
        )


def run_with_server(
    role: dict[str, Any],
    command: list[str],
    *,
    vllm: Path,
    port: int,
    parallel: int,
    server_log: Path,
    driver_log: Path,
) -> None:
    """Run one driver and always clean up only the server group we started."""
    server = start_server(
        role, vllm=vllm, port=port, parallel=parallel, log_path=server_log
    )
    try:
        run_logged(command, driver_log)
    finally:
        stop_server(server)
