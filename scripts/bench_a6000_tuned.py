"""Run bench.py with A6000-scaled KV cache pool, token budget, and CUDA graph buckets."""

import importlib.util
from pathlib import Path
import sys
import torch

torch._dynamo.config.cache_size_limit = 64

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bench import engine as bench_engine

A6000_KWARGS = dict(
    tok_budget=4096,
    num_pages=16384,  # 28.0 GiB KV cache (262k tokens), zero preemptions at N=500
    page_size=16,
    max_seq_len=4096,
    graph_buckets=(1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 256),
)

bench_engine.from_args = lambda args: bench_engine.make(**A6000_KWARGS)

spec = importlib.util.spec_from_file_location("bench_cli", ROOT / "bench.py")
assert spec and spec.loader
bench_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench_cli)

if __name__ == "__main__":
    bench_cli.main()
