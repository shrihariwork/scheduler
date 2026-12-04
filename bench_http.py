"""Benchmark an OpenAI-compatible HTTP server (vLLM / SGLang) using scheduler's exact datasets, arrival schedule, and metric definitions.

Usage examples:
  .venv-vllm/bin/python bench_http.py serve --base-url http://127.0.0.1:8000 \
      --dataset random --num-prompts 100 --input-len 512 --output-len 128 \
      --range-ratio 0.8 --request-rate 1.8 --percentiles 50,90,99 \
      --output-json results/a6000/vllm/serve_random.json

  .venv-vllm/bin/python bench_http.py throughput --base-url http://127.0.0.1:8000 \
      --dataset random --num-prompts 100 --input-len 512 --output-len 128 \
      --range-ratio 0.8 --output-json results/a6000/vllm/throughput_n100.json
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import random
import time

import aiohttp

from bench import datasets, metrics
from bench.driver import arrival_times
from bench.serve import parse_slo
from bench.throughput import THROUGHPUT_KEYS
from bench.types import Request, RequestRecord

SHOW_DEFAULTS = argparse.ArgumentDefaultsHelpFormatter


async def _send_one(
    session: aiohttp.ClientSession,
    api_url: str,
    model: str,
    req: Request,
    start_time: float,
    ignore_eos: bool = False,
) -> RequestRecord:
    if req.arrival_time > 0.0:
        delay = req.arrival_time - (time.perf_counter() - start_time)
        if delay > 0.0:
            await asyncio.sleep(delay)

    payload = {
        "model": model,
        "prompt": req.prompt_ids,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": ignore_eos,
        "skip_special_tokens": False,
        "stream_options": {"include_usage": True},
    }

    all_choice_ts: list[float] = []
    nonempty_choice_ts: list[float] = []
    reported_completion_tokens: int | None = None
    reported_prompt_tokens: int = len(req.prompt_ids)

    async with session.post(api_url, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"HTTP {resp.status} from {api_url}: {body[:500]}")

        async for raw_line in resp.content:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break

            ts = time.perf_counter() - start_time
            obj = json.loads(data_str)

            usage = obj.get("usage")
            if usage:
                if usage.get("completion_tokens") is not None:
                    reported_completion_tokens = int(usage["completion_tokens"])
                if usage.get("prompt_tokens") is not None:
                    reported_prompt_tokens = int(usage["prompt_tokens"])

            choices = obj.get("choices")
            if choices:
                c0 = choices[0]
                all_choice_ts.append(ts)
                if c0.get("text"):
                    nonempty_choice_ts.append(ts)

    # Reconcile SSE chunk timestamps with server's exact completion_tokens count.
    if reported_completion_tokens is not None:
        if len(all_choice_ts) == reported_completion_tokens:
            token_times = all_choice_ts
        elif len(nonempty_choice_ts) == reported_completion_tokens:
            token_times = nonempty_choice_ts
        elif len(all_choice_ts) > reported_completion_tokens > 0:
            token_times = all_choice_ts[:reported_completion_tokens]
        else:
            token_times = nonempty_choice_ts or all_choice_ts
    else:
        token_times = nonempty_choice_ts or all_choice_ts

    if not token_times:
        # Fallback if 0 tokens were emitted cleanly
        token_times = [time.perf_counter() - start_time]

    return RequestRecord(
        req_id=req.req_id,
        prompt_len=reported_prompt_tokens,
        arrival_time=req.arrival_time,
        token_times=token_times,
    )


async def drive_http(
    session: aiohttp.ClientSession,
    api_url: str,
    model: str,
    requests: list[Request],
    ignore_eos: bool = False,
) -> tuple[list[RequestRecord], float]:
    ordered = sorted(requests, key=lambda x: x.arrival_time)
    start = time.perf_counter()
    tasks = [
        asyncio.create_task(_send_one(session, api_url, model, r, start, ignore_eos))
        for r in ordered
    ]
    records = await asyncio.gather(*tasks)
    duration = time.perf_counter() - start
    # Return ordered by req_id to match bench/driver.py
    records_by_id = sorted(records, key=lambda r: r.req_id)
    return records_by_id, duration


async def run_async(args: argparse.Namespace) -> None:
    api_url = args.base_url.rstrip("/") + "/v1/completions"
    connector = aiohttp.TCPConnector(limit=0, force_close=False)
    timeout = aiohttp.ClientTimeout(total=1800)

    requests = datasets.from_args(args)
    if args.mode == "serve":
        times = arrival_times(
            len(requests),
            args.request_rate,
            args.burstiness,
            random.Random(args.seed),
        )
        requests = [replace(r, arrival_time=t) for r, t in zip(requests, times)]
        num_warmups = args.num_warmups
    else:
        requests = [replace(r, arrival_time=0.0) for r in requests]
        num_warmups = 1

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # Warm TCP pool + server kernels using synthetic non-overlapping tokens
        synth_warmups = [
            Request(req_id=-1 - i, prompt_ids=[100 + i] * 32, max_tokens=8, arrival_time=0.0)
            for i in range(4)
        ]
        await drive_http(session, api_url, args.model, synth_warmups, args.ignore_eos)

        if num_warmups > 0:
            warmup_reqs = [replace(r, arrival_time=0.0) for r in requests[:num_warmups]]
            await drive_http(session, api_url, args.model, warmup_reqs, args.ignore_eos)

        records, duration = await drive_http(
            session, api_url, args.model, requests, args.ignore_eos
        )

    if args.mode == "serve":
        summary = metrics.summarize(
            records, duration, args.percentiles, dict(args.goodput or [])
        )
        metrics.print_summary(f"HTTP Serving Benchmark ({args.base_url})", summary)
    else:
        full = metrics.summarize(records, duration, percentiles=[50.0, 90.0, 99.0])
        summary = {k: full[k] for k in THROUGHPUT_KEYS}
        summary["input_tokens"] = full["input_tokens"]
        summary["output_tokens"] = full["output_tokens"]
        metrics.print_summary(f"HTTP Throughput Benchmark ({args.base_url})", summary)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        metrics.save_json(Path(args.output_json), args, summary)


def add_http_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=0, help="for prompts and arrivals")
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="OpenAI-compatible server base URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-0.6B",
        help="served model name",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        default=False,
        help="force max_tokens generation ignoring EOS (default False to match engine.py)",
    )
    parser.add_argument(
        "--output-json", metavar="PATH", help="write args + summary to this file"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_serve = subparsers.add_parser("serve", formatter_class=SHOW_DEFAULTS)
    add_http_args(p_serve)
    datasets.add_args(p_serve)
    p_serve.add_argument("--request-rate", type=float, default=float("inf"))
    p_serve.add_argument("--burstiness", type=float, default=1.0)
    p_serve.add_argument(
        "--percentiles",
        type=lambda s: [float(p) for p in s.split(",")],
        default=[50.0, 90.0, 99.0],
    )
    p_serve.add_argument("--goodput", type=parse_slo, nargs="+")
    p_serve.add_argument("--num-warmups", type=int, default=1)

    p_tput = subparsers.add_parser("throughput", formatter_class=SHOW_DEFAULTS)
    add_http_args(p_tput)
    datasets.add_args(p_tput)

    args = parser.parse_args()
    try:
        import uvloop

        uvloop.run(run_async(args))
    except ImportError:
        asyncio.run(run_async(args))


if __name__ == "__main__":
    main()

