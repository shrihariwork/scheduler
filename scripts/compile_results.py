"""Aggregate all A6000 benchmark JSON outputs into Markdown tables and high-DPI plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "a6000"
CHARTS = RES / "charts"

# Blog RTX 3060 reference numbers for side-by-side comparison
BLOG_3060_MAX_TPS = {
    "02 kv cache": 150,
    "03 continuous": 224,
    "04 chunked": 222,
    "05 flash-attn": 577,
    "06 paged": 1315,
    "07 prefix": 1296,
    "08 graphs": 1380,
    "09 overlap": 1451,
    "10a compile (untuned)": 1911,
    "10 compile + tuned": 2143,
    "vLLM 0.34.0": 2176,
    "SGLang 0.5.23": 2187,
}


def fmt_dist(d: dict) -> str:
    def f(x: float) -> str:
        return f"{x:.1f}" if x < 100 else f"{x:.0f}"
    return f"{f(d['p50'])} / {f(d['p90'])} / {f(d['p99'])}"


def load_json(p: Path) -> dict | None:
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)

    entries = [
        ("01 naive", RES / "rungs" / "01-naive"),
        ("02 kv cache", RES / "rungs" / "02-kv-cache"),
        ("03 continuous", RES / "rungs" / "03-continuous"),
        ("04 chunked", RES / "rungs" / "04-chunked"),
        ("05 flash-attn", RES / "rungs" / "05-flash-attn"),
        ("06 paged", RES / "rungs" / "06-paged"),
        ("07 prefix", RES / "rungs" / "07-prefix"),
        ("08 graphs", RES / "rungs" / "08-graphs"),
        ("09 overlap", RES / "rungs" / "09-overlap"),
        ("10a compile (untuned)", RES / "rungs" / "10a-compile-untuned"),
        ("10 compile + tuned", RES / "scheduler-final"),
        ("11 a6000-tuned", RES / "scheduler-a6000-tuned"),
        ("vLLM 0.34.0", RES / "vllm-0.34.0"),
        ("SGLang 0.5.23", RES / "sglang-0.5.23"),
    ]

    lines: list[str] = []
    lines.append("# RTX A6000 Benchmark Summary Tables\n")

    # Table 1: Serve random @ 1.8 req/s + max TPS
    lines.append("## 1. Serve, random prompts at 1.8 req/s, plus max TPS (ms, p50 / p90 / p99)\n")
    lines.append("| Engine / Rung | TTFT | TPOT | ITL | E2E | Max TPS (N=100) | Max TPS (N=500) | 3060 Max TPS | A6000 vs 3060 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    prog_labels, prog_tps_a6000, prog_tps_3060, prog_tpot_p50, prog_ttft_p50 = [], [], [], [], []

    for label, d in entries:
        if label == "01 naive":
            lines.append("| 01 naive | (too slow) | (too slow) | (too slow) | (too slow) | — | — | — | — |")
            continue
        w1 = load_json(d / "serve_random_1.8.json")
        t100 = load_json(d / "throughput_n100.json")
        t500 = load_json(d / "throughput_n500.json")
        if not w1:
            continue
        s = w1["summary"]
        tps100 = t100["summary"]["output_throughput"] if t100 else None
        tps500 = t500["summary"]["output_throughput"] if t500 else None
        ref3060 = BLOG_3060_MAX_TPS.get(label)
        ratio_str = f"{tps100 / ref3060:.2f}x" if (tps100 and ref3060) else "—"
        tps100_str = f"{tps100:.0f}" if tps100 else "—"
        tps500_str = f"{tps500:.0f}" if tps500 else "—"
        ref_str = f"{ref3060}" if ref3060 else "—"
        lines.append(
            f"| {label} | {fmt_dist(s['ttft_ms'])} | {fmt_dist(s['tpot_ms'])} | "
            f"{fmt_dist(s['itl_ms'])} | {fmt_dist(s['e2el_ms'])} | "
            f"**{tps100_str}** | {tps500_str} | {ref_str} | {ratio_str} |"
        )
        if tps100:
            prog_labels.append(label)
            prog_tps_a6000.append(tps100)
            prog_tps_3060.append(ref3060 or 0)
            prog_tpot_p50.append(s["tpot_ms"]["p50"])
            prog_ttft_p50.append(s["ttft_ms"]["p50"])

    # Table 2: Shared prefix @ 8.0 req/s
    lines.append("\n## 2. Serve, shared prefix (384 shared + ~128 own tokens) at 8 req/s (ms, p50 / p90 / p99)\n")
    lines.append("| Engine / Rung | TTFT | TPOT | ITL | E2E | out tok/s |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    pfx_labels, pfx_ttft_p50, pfx_ttft_p99 = [], [], []
    for label, d in entries:
        w3 = load_json(d / "serve_shared_prefix_8.0.json")
        if not w3:
            continue
        s = w3["summary"]
        disp = "06 paged (no prefix cache)" if label == "06 paged" else label
        lines.append(
            f"| {disp} | {fmt_dist(s['ttft_ms'])} | {fmt_dist(s['tpot_ms'])} | "
            f"{fmt_dist(s['itl_ms'])} | {fmt_dist(s['e2el_ms'])} | {s['output_throughput']:.0f} |"
        )
        pfx_labels.append(disp.replace(" (no prefix cache)", "\n(no pfx)"))
        pfx_ttft_p50.append(s["ttft_ms"]["p50"])
        pfx_ttft_p99.append(s["ttft_ms"]["p99"])

    # Table 3: Closed-loop latency
    lines.append("\n## 3. Latency, closed loop: batch 8, 128 in / 64 out (ms, p50 / p90 / p99)\n")
    lines.append("| Rung | decode step | prefill | batch |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for label, d in entries:
        lat = load_json(d / "latency.json")
        if not lat:
            continue
        s = lat["summary"]
        note = "\\*" if any(k in label for k in ("prefix", "graphs", "overlap", "compile", "a6000")) else ""
        lines.append(
            f"| {label} | {fmt_dist(s['decode_step_ms'])} | {fmt_dist(s['prefill_ms'])}{note} | {fmt_dist(s['batch_ms'])} |"
        )

    # Table 4: Arrival-rate load sweep
    sweep_engines = [
        ("scheduler (compile+tuned)", RES / "scheduler-final" / "sweep"),
        ("scheduler (a6000-tuned)", RES / "scheduler-a6000-tuned" / "sweep"),
        ("vLLM 0.34.0", RES / "vllm-0.34.0" / "sweep"),
        ("SGLang 0.5.23", RES / "sglang-0.5.23" / "sweep"),
    ]
    rates = [1, 2, 4, 8, 12, 16, 24, 32, 48]
    lines.append("\n## 4. Arrival-Rate Load Sweep (`random`, 512 in / 128 out ±80%)\n")
    lines.append("| Rate (req/s) | Engine | TTFT (p50/p90/p99) | TPOT (p50/p90/p99) | ITL (p50/p90/p99) | E2E (p50/p90/p99) | out tok/s |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

    sweep_data: dict[str, dict[str, list[float]]] = {}
    for eng_name, sdir in sweep_engines:
        sweep_data[eng_name] = {"rates": [], "tpot_p50": [], "tpot_p99": [], "ttft_p50": [], "ttft_p99": [], "tput": []}
        for r in rates:
            doc = load_json(sdir / f"rate_{r:g}.json")
            if not doc:
                continue
            s = doc["summary"]
            sweep_data[eng_name]["rates"].append(r)
            sweep_data[eng_name]["tpot_p50"].append(s["tpot_ms"]["p50"])
            sweep_data[eng_name]["tpot_p99"].append(s["tpot_ms"]["p99"])
            sweep_data[eng_name]["ttft_p50"].append(s["ttft_ms"]["p50"])
            sweep_data[eng_name]["ttft_p99"].append(s["ttft_ms"]["p99"])
            sweep_data[eng_name]["tput"].append(s["output_throughput"])

    for r in rates:
        for eng_name, sdir in sweep_engines:
            doc = load_json(sdir / f"rate_{r:g}.json")
            if not doc:
                continue
            s = doc["summary"]
            lines.append(
                f"| {r} | {eng_name} | {fmt_dist(s['ttft_ms'])} | {fmt_dist(s['tpot_ms'])} | "
                f"{fmt_dist(s['itl_ms'])} | {fmt_dist(s['e2el_ms'])} | {s['output_throughput']:.0f} |"
            )

    (RES / "summary_tables.md").write_text("\n".join(lines) + "\n")

    # Plot 1: Rung progression (A6000 vs 3060 Max TPS + TPOT p50 + Shared Prefix TTFT)
    if prog_labels:
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), dpi=180)

        # Panel A: Max TPS A6000 vs 3060
        x = range(len(prog_labels))
        w = 0.38
        axes[0].bar([i - w / 2 for i in x], prog_tps_a6000, width=w, label="RTX A6000 (48GB)", color="#2563eb")
        axes[0].bar([i + w / 2 for i in x], prog_tps_3060, width=w, label="RTX 3060 (Blog)", color="#94a3b8")
        axes[0].set_xticks(list(x))
        axes[0].set_xticklabels(prog_labels, rotation=38, ha="right", fontsize=8.5)
        axes[0].set_ylabel("Output Throughput (tok/s)")
        axes[0].set_title("Peak Throughput (N=100): A6000 vs. Blog RTX 3060")
        axes[0].legend(fontsize=8.5)

        # Panel B: TPOT p50 @ 1.8 req/s
        axes[1].plot(list(x), prog_tpot_p50, marker="o", linewidth=2, color="#dc2626")
        axes[1].set_xticks(list(x))
        axes[1].set_xticklabels(prog_labels, rotation=38, ha="right", fontsize=8.5)
        axes[1].set_ylabel("TPOT p50 (ms)")
        axes[1].set_title("Serve @ 1.8 req/s: TPOT p50 Progression (A6000)")

        # Panel C: Shared-prefix TTFT p50 & p99 @ 8 req/s
        if pfx_labels:
            xp = range(len(pfx_labels))
            axes[2].bar([i - w / 2 for i in xp], pfx_ttft_p50, width=w, label="TTFT p50", color="#059669")
            axes[2].bar([i + w / 2 for i in xp], pfx_ttft_p99, width=w, label="TTFT p99", color="#10b981", alpha=0.65)
            axes[2].set_xticks(list(xp))
            axes[2].set_xticklabels(pfx_labels, rotation=38, ha="right", fontsize=8)
            axes[2].set_ylabel("TTFT (ms)")
            axes[2].set_title("Shared-Prefix Serve @ 8 req/s: TTFT (A6000)")
            axes[2].legend(fontsize=8.5)

        fig.tight_layout()
        fig.savefig(CHARTS / "a6000_rung_progression.png")
        plt.close(fig)

    # Plot 2: Arrival-rate load sweep (1..48 req/s)
    if any(v["rates"] for v in sweep_data.values()):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=180)
        palette = {
            "scheduler (compile+tuned)": ("#2563eb", "o", "-"),
            "scheduler (a6000-tuned)": ("#7c3aed", "s", "--"),
            "vLLM 0.34.0": ("#ea580c", "^", "-"),
            "SGLang 0.5.23": ("#059669", "D", "-"),
        }
        for eng_name, d in sweep_data.items():
            if not d["rates"]:
                continue
            color, marker, ls = palette[eng_name]
            axes[0].plot(d["rates"], d["tpot_p50"], label=eng_name, color=color, marker=marker, linestyle=ls, linewidth=2)
            axes[1].plot(d["rates"], d["ttft_p50"], label=f"{eng_name} (p50)", color=color, marker=marker, linestyle=ls, linewidth=2)
            axes[2].plot(d["rates"], d["tput"], label=eng_name, color=color, marker=marker, linestyle=ls, linewidth=2)

        axes[0].set_xlabel("Arrival Rate (req/s)")
        axes[0].set_ylabel("TPOT p50 (ms)")
        axes[0].set_title("Load Sweep: TPOT p50 vs. Arrival Rate")
        axes[0].legend(fontsize=8.5)

        axes[1].set_xlabel("Arrival Rate (req/s)")
        axes[1].set_ylabel("TTFT p50 (ms)")
        axes[1].set_yscale("log")
        axes[1].set_title("Load Sweep: TTFT p50 vs. Arrival Rate (log scale)")
        axes[1].legend(fontsize=8)

        axes[2].set_xlabel("Arrival Rate (req/s)")
        axes[2].set_ylabel("Output Throughput (tok/s)")
        axes[2].set_title("Load Sweep: Output Throughput vs. Arrival Rate")
        axes[2].legend(fontsize=8.5)

        fig.tight_layout()
        fig.savefig(CHARTS / "a6000_load_sweep.png")
        plt.close(fig)

    print("Wrote", RES / "summary_tables.md", "and charts in", CHARTS)


if __name__ == "__main__":
    main()

