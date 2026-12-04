"""Run the complete benchmark suite (W1, W2 N=100/N=500, W3, W4, W5 load sweep)
for either an in-process scheduler target or a running HTTP server (vLLM / SGLang).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
RATES = [1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0]


def run_cmd(cmd: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print(f"<<< Finished in {time.perf_counter() - t0:.1f}s", flush=True)


def run_tput_mean(base_cmd: list[str], num_prompts: int, out_json: Path, reps: int = 3) -> None:
    vals = []
    tot_vals = []
    req_vals = []
    last_doc = None
    for rep in range(reps):
        rep_path = out_json.with_name(f"{out_json.stem}_rep{rep}.json")
        run_cmd(
            base_cmd
            + [
                "throughput",
                "--seed",
                str(rep),  # vary seed slightly or keep 0? Blog uses seed=0; prefix cache is off on HTTP, fresh proc on inproc!
                "--dataset",
                "random",
                "--num-prompts",
                str(num_prompts),
                "--input-len",
                "512",
                "--output-len",
                "128",
                "--range-ratio",
                "0.8",
                "--output-json",
                str(rep_path),
            ]
        )
        doc = json.loads(rep_path.read_text())
        last_doc = doc
        vals.append(doc["summary"]["output_throughput"])
        tot_vals.append(doc["summary"]["total_token_throughput"])
        req_vals.append(doc["summary"]["request_throughput"])
    assert last_doc is not None
    last_doc["summary"]["output_throughput_runs"] = vals
    last_doc["summary"]["output_throughput"] = statistics.fmean(vals)
    last_doc["summary"]["total_token_throughput"] = statistics.fmean(tot_vals)
    last_doc["summary"]["request_throughput"] = statistics.fmean(req_vals)
    out_json.write_text(json.dumps(last_doc, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        choices=["scheduler", "a6000-tuned", "http"],
        required=True,
    )
    parser.add_argument("--name", required=True, help="Output folder name under results/a6000/")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--phase",
        choices=["all", "no-prefix", "shared-prefix"],
        default="all",
        help="For HTTP servers, split runs into no-prefix-cache vs shared-prefix-cache",
    )
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "a6000" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.target == "scheduler":
        py = str(ROOT / ".venv" / "bin" / "python")
        entry = [py, "bench.py"]
    elif args.target == "a6000-tuned":
        py = str(ROOT / ".venv" / "bin" / "python")
        entry = [py, "scripts/bench_a6000_tuned.py"]
    else:
        py = str(ROOT / ".venv-vllm" / "bin" / "python")
        entry = [py, "bench_http.py"]

    def extra_http() -> list[str]:
        if args.target == "http":
            return ["--base-url", args.base_url, "--model", args.model]
        return []

    if args.phase in ("all", "no-prefix"):
        # W4: Closed-loop latency (in-process targets only)
        if args.target in ("scheduler", "a6000-tuned"):
            lat_json = out_dir / "latency.json"
            if not (args.skip_existing and lat_json.exists()):
                run_cmd(
                    entry
                    + [
                        "latency",
                        "--seed",
                        "0",
                        "--batch-size",
                        "8",
                        "--input-len",
                        "128",
                        "--output-len",
                        "64",
                        "--num-iters-warmup",
                        "3",
                        "--num-iters",
                        "10",
                        "--output-json",
                        str(lat_json),
                    ]
                )

        # W1: Main Serve (random, N=100, 512 in / 128 out, ±80%, 1.8 req/s)
        w1_json = out_dir / "serve_random_1.8.json"
        if not (args.skip_existing and w1_json.exists()):
            run_cmd(
                entry
                + [
                    "serve",
                    *extra_http(),
                    "--seed",
                    "0",
                    "--dataset",
                    "random",
                    "--num-prompts",
                    "100",
                    "--input-len",
                    "512",
                    "--output-len",
                    "128",
                    "--range-ratio",
                    "0.8",
                    "--request-rate",
                    "1.8",
                    "--burstiness",
                    "1.0",
                    "--percentiles",
                    "50,90,99",
                    "--num-warmups",
                    "1",
                    "--output-json",
                    str(w1_json),
                ]
            )

        # W2: Max Throughput (N=100 blog parity + N=500 A6000 steady-state, mean of 3)
        for n_prompts in (100, 500):
            tput_json = out_dir / f"throughput_n{n_prompts}.json"
            if not (args.skip_existing and tput_json.exists()):
                # Use seed=0 for rep0 (exact parity with blog), 1 and 2 for reps 1..2
                vals, tot_vals, req_vals = [], [], []
                last_doc = None
                for rep in range(3):
                    rep_path = out_dir / f"throughput_n{n_prompts}_rep{rep}.json"
                    run_cmd(
                        entry
                        + [
                            "throughput",
                            *extra_http(),
                            "--seed",
                            str(rep),
                            "--dataset",
                            "random",
                            "--num-prompts",
                            str(n_prompts),
                            "--input-len",
                            "512",
                            "--output-len",
                            "128",
                            "--range-ratio",
                            "0.8",
                            "--output-json",
                            str(rep_path),
                        ]
                    )
                    doc = json.loads(rep_path.read_text())
                    last_doc = doc
                    vals.append(doc["summary"]["output_throughput"])
                    tot_vals.append(doc["summary"]["total_token_throughput"])
                    req_vals.append(doc["summary"]["request_throughput"])
                assert last_doc is not None
                last_doc["summary"]["output_throughput_runs"] = vals
                last_doc["summary"]["output_throughput"] = statistics.fmean(vals)
                last_doc["summary"]["total_token_throughput"] = statistics.fmean(tot_vals)
                last_doc["summary"]["request_throughput"] = statistics.fmean(req_vals)
                tput_json.write_text(json.dumps(last_doc, indent=2))

        # W5: Arrival-rate load sweep (1..48 req/s)
        sweep_dir = out_dir / "sweep"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        for rate in RATES:
            # At >=24 req/s, 100 requests arrive in <=4s; using 200 requests at high rates
            # gives a cleaner steady-state window, while keeping N=100 for 1..16 req/s (exact blog parity)
            n_req = 100 if rate <= 16.0 else 200
            r_json = sweep_dir / f"rate_{rate:g}.json"
            if not (args.skip_existing and r_json.exists()):
                run_cmd(
                    entry
                    + [
                        "serve",
                        *extra_http(),
                        "--seed",
                        "0",
                        "--dataset",
                        "random",
                        "--num-prompts",
                        str(n_req),
                        "--input-len",
                        "512",
                        "--output-len",
                        "128",
                        "--range-ratio",
                        "0.8",
                        "--request-rate",
                        str(rate),
                        "--burstiness",
                        "1.0",
                        "--percentiles",
                        "50,90,99",
                        "--num-warmups",
                        "1",
                        "--output-json",
                        str(r_json),
                    ]
                )

    if args.phase in ("all", "shared-prefix"):
        # W3: Shared-prefix serve (384 shared + 128 suffix, ±80%, 8.0 req/s)
        w3_json = out_dir / "serve_shared_prefix_8.0.json"
        if not (args.skip_existing and w3_json.exists()):
            run_cmd(
                entry
                + [
                    "serve",
                    *extra_http(),
                    "--seed",
                    "0",
                    "--dataset",
                    "shared-prefix",
                    "--prefix-len",
                    "384",
                    "--num-prompts",
                    "100",
                    "--input-len",
                    "128",
                    "--output-len",
                    "128",
                    "--range-ratio",
                    "0.8",
                    "--request-rate",
                    "8.0",
                    "--burstiness",
                    "1.0",
                    "--percentiles",
                    "50,90,99",
                    "--num-warmups",
                    "1",
                    "--output-json",
                    str(w3_json),
                ]
            )


if __name__ == "__main__":
    main()

