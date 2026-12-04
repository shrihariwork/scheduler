"""Lifecycle wrapper to benchmark vLLM 0.34.0 or SGLang 0.5.23 cleanly on GPU 0."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_gpu_clear(timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not out:
            return
        time.sleep(1.0)
    print("Warning: GPU still has active PIDs:", out, flush=True)


def start_server(cmd: list[str], port: int, log_path: Path) -> subprocess.Popen:
    wait_gpu_clear()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w")
    env = os.environ.copy()
    env["PATH"] = f"/usr/local/cuda-13.0/bin:{env.get('PATH', '')}"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    print(f"\n=== Launching server on port {port}: {' '.join(cmd)} ===", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + 360.0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text()[-3000:]
            raise RuntimeError(f"Server exited early with code {proc.returncode}:\n{tail}")
        try:
            with opener.open(url, timeout=3) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200 and "Qwen/Qwen3-0.6B" in body:
                    print(f"=== Server ready on port {port}! ===", flush=True)
                    return proc
        except Exception:
            pass
        time.sleep(1.5)
    stop_server(proc)
    tail = log_path.read_text()[-3000:]
    raise TimeoutError(f"Server on port {port} timed out after 360s:\n{tail}")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        wait_gpu_clear(15.0)
        return
    print("\n=== Stopping server process group ===", flush=True)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    wait_gpu_clear(20.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    parser.add_argument(
        "--vllm-bin",
        default=os.environ.get("VLLM_BIN", str(ROOT / ".venv-vllm" / "bin" / "vllm")),
        help="Path to the vllm CLI binary (or set VLLM_BIN)",
    )
    parser.add_argument(
        "--sglang-python",
        default=os.environ.get("SGLANG_PYTHON", sys.executable),
        help="Path to the Python interpreter with sglang installed (or set SGLANG_PYTHON)",
    )
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    py_suite = str(ROOT / ".venv-vllm" / "bin" / "python")
    if not Path(py_suite).exists():
        py_suite = sys.executable

    if args.engine == "vllm":
        name = "vllm-0.34.0"
        port = pick_free_port()
        vllm_bin = args.vllm_bin
        cmd_no_pfx = [
            vllm_bin,
            "serve",
            "Qwen/Qwen3-0.6B",
            "--dtype",
            "bfloat16",
            "--no-enable-prefix-caching",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        cmd_pfx = [
            vllm_bin,
            "serve",
            "Qwen/Qwen3-0.6B",
            "--dtype",
            "bfloat16",
            "--enable-prefix-caching",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    else:
        name = "sglang-0.5.23"
        port = pick_free_port()
        sg_py = args.sglang_python
        cmd_no_pfx = [
            sg_py,
            "-m",
            "sglang.launch_server",
            "--model-path",
            "Qwen/Qwen3-0.6B",
            "--dtype",
            "bfloat16",
            "--cuda-graph-max-bs-decode",
            "128",
            "--disable-radix-cache",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        cmd_pfx = [
            sg_py,
            "-m",
            "sglang.launch_server",
            "--model-path",
            "Qwen/Qwen3-0.6B",
            "--dtype",
            "bfloat16",
            "--cuda-graph-max-bs-decode",
            "128",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

    base_url = f"http://127.0.0.1:{port}"
    out_dir = ROOT / "results" / "a6000" / name
    skip_flag = ["--skip-existing"] if args.skip_existing else []

    # Phase A: Prefix caching OFF (W1, W2 N=100/N=500, W5 sweep)
    proc = None
    try:
        proc = start_server(cmd_no_pfx, port, out_dir / "server_no_prefix.log")
        subprocess.run(
            [
                py_suite,
                "scripts/run_suite.py",
                "--target",
                "http",
                "--name",
                name,
                "--base-url",
                base_url,
                "--phase",
                "no-prefix",
                *skip_flag,
            ],
            cwd=ROOT,
            check=True,
        )
    finally:
        stop_server(proc)

    # Phase B: Prefix caching ON (W3 shared-prefix @ 8.0 req/s)
    port2 = pick_free_port()
    cmd_pfx[-1] = str(port2)
    base_url2 = f"http://127.0.0.1:{port2}"
    proc = None
    try:
        proc = start_server(cmd_pfx, port2, out_dir / "server_shared_prefix.log")
        subprocess.run(
            [
                py_suite,
                "scripts/run_suite.py",
                "--target",
                "http",
                "--name",
                name,
                "--base-url",
                base_url2,
                "--phase",
                "shared-prefix",
                *skip_flag,
            ],
            cwd=ROOT,
            check=True,
        )
    finally:
        stop_server(proc)


if __name__ == "__main__":
    main()
