"""Automated rung-by-rung benchmark runner using an isolated git worktree sharing .venv."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv" / "bin" / "python"
WORKTREE = ROOT / ".worktree-rung"
OUT_ROOT = ROOT / "results" / "a6000" / "rungs"

# Ordered rung definitions: (slug, label, git_ref, run_serve_random, run_tput, run_shared_prefix, tput_repeats)
RUNGS = [
    ("01-naive", "01 naive", "rung-01-naive", False, False, False, 0),
    ("02-kv-cache", "02 kv cache", "rung-02-kv-cache", True, True, False, 1),
    ("03-continuous", "03 continuous", "rung-03-continuous", True, True, False, 1),
    ("04-chunked", "04 chunked", "rung-04-chunked", True, True, False, 1),
    ("05-flash-attn", "05 flash-attn", "rung-05-flash-attn", True, True, False, 1),
    ("06-paged", "06 paged", "rung-06-paged", True, True, True, 3),
    ("07-prefix", "07 prefix", "rung-07-prefix", True, True, True, 3),
    ("08-graphs", "08 graphs", "rung-08-graphs", True, True, True, 3),
    ("09-overlap", "09 overlap", "rung-09-overlap", True, True, True, 3),
    ("10a-compile-untuned", "10a compile (untuned)", "a39d11c", True, True, True, 3),
]


def run_cmd(cmd: list[str], cwd: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd)
    print(f"\n>>> [{cwd.name}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=cwd, env=env, check=True)
    print(f"<<< Finished in {time.perf_counter() - t0:.1f}s", flush=True)


def cleanup_worktree() -> None:
    if WORKTREE.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(WORKTREE)],
            cwd=ROOT,
            check=False,
        )
        if WORKTREE.exists():
            shutil.rmtree(WORKTREE)
    subprocess.run(["git", "worktree", "prune"], cwd=ROOT, check=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        nargs="*",
        help="Optional subset of rung slugs to run (default: all)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip individual benchmark JSON files that already exist",
    )
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    selected = [r for r in RUNGS if not args.only or r[0] in args.only]

    try:
        for slug, label, ref, do_w1, do_w2, do_w3, tput_reps in selected:
            print(f"\n==================== {label} ({ref}) ====================", flush=True)
            cleanup_worktree()
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(WORKTREE), ref],
                cwd=ROOT,
                check=True,
            )

            rung_dir = OUT_ROOT / slug
            rung_dir.mkdir(parents=True, exist_ok=True)

            # W4: Closed-loop latency (batch 8, 128 in / 64 out)
            lat_json = rung_dir / "latency.json"
            if not (args.skip_existing and lat_json.exists()):
                run_cmd(
                    [
                        str(PYTHON),
                        "bench.py",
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
                    ],
                    cwd=WORKTREE,
                )

            # W1: Main Serve (random, N=100, 512 in / 128 out, ±80%, 1.8 req/s)
            if do_w1:
                w1_json = rung_dir / "serve_random_1.8.json"
                if not (args.skip_existing and w1_json.exists()):
                    run_cmd(
                        [
                            str(PYTHON),
                            "bench.py",
                            "serve",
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
                        ],
                        cwd=WORKTREE,
                    )

            # W2: Max Throughput (random, N=100, 512 in / 128 out, ±80%)
            if do_w2:
                tput_agg_json = rung_dir / "throughput_n100.json"
                if not (args.skip_existing and tput_agg_json.exists()):
                    rep_vals = []
                    last_doc = None
                    for rep in range(tput_reps):
                        rep_json = rung_dir / f"throughput_n100_rep{rep}.json"
                        run_cmd(
                            [
                                str(PYTHON),
                                "bench.py",
                                "throughput",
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
                                "--output-json",
                                str(rep_json),
                            ],
                            cwd=WORKTREE,
                        )
                        doc = json.loads(rep_json.read_text())
                        last_doc = doc
                        rep_vals.append(doc["summary"]["output_throughput"])
                    if last_doc is not None:
                        last_doc["summary"]["output_throughput_runs"] = rep_vals
                        last_doc["summary"]["output_throughput"] = statistics.fmean(rep_vals)
                        tput_agg_json.write_text(json.dumps(last_doc, indent=2))

            # W3: Shared-Prefix Serve (384 shared + 128 suffix, ±80%, 8.0 req/s)
            if do_w3:
                w3_json = rung_dir / "serve_shared_prefix_8.0.json"
                if not (args.skip_existing and w3_json.exists()):
                    run_cmd(
                        [
                            str(PYTHON),
                            "bench.py",
                            "serve",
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
                        ],
                        cwd=WORKTREE,
                    )
    finally:
        cleanup_worktree()


if __name__ == "__main__":
    main()

