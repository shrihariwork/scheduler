# RTX A6000 Benchmark Report: `scheduler` vs. vLLM 0.34.0 & SGLang 0.5.23

This report benchmarks [`scheduler`](../../engine.py) (`Qwen/Qwen3-0.6B`, `bfloat16`) across all 10 optimization rungs, an A6000-scaled configuration, **vLLM 0.34.0**, and **SGLang 0.5.23** on an **NVIDIA RTX A6000 (48 GB)** workstation, reproducing every KPI and workload from [Building an LLM Inference Engine from Scratch](https://easonhuang.dev/blog/llm_inference_engine).

---

## 1. Hardware & Software Testbed

| Dimension | Blog Reference System | Benchmark System | Architectural Consequence |
| :--- | :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 3060 (12 GB) | **NVIDIA RTX A6000 (48 GB, `sm_86`)** | 4x VRAM (`47.4 GiB` usable), enabling 28 GiB paged KV pools (`16,384` pages) |
| **Memory Bandwidth** | 360 GB/s (~403 GB/s OC) | **768 GB/s** (2.13x spec) | Single-request bf16 weight-streaming roof rises from ~300 to **~640 tok/s** (~1.56 ms/tok) |
| **BF16 Compute** | 51.2 TFLOP/s | **154.8 TFLOP/s** (3.02x spec) | Compute/bandwidth ridge shifts from batch ~142 to **batch ~202** |
| **Host CPU** | Modern desktop CPU | **Intel Xeon E5-2650 v4 @ 2.20 GHz** (12C/24T, 2.9 GHz max) | Broadwell single-core IPC makes eager Python kernel dispatch ~3–5x slower — magnifying the impact of **CUDA Graphs** and **`torch.compile`** |
| **CUDA / Driver** | CUDA 13 | **CUDA 13.0 (`V13.0.88`) / Driver `580.196.07`** | Native CUDA 13 runtime across all three engines |
| **Engines Tested** | `scheduler` (`rung-01..10`), `vLLM 0.34.0`, `SGLang 0.5.23` | `scheduler` (`rung-01..10` + `a6000-tuned`), `vLLM 0.34.0`, `SGLang 0.5.23` | Identical engine versions; vLLM & SGLang driven via [`bench_http.py`](../../bench_http.py) with identical `seed=0` token IDs, Poisson arrivals, and EOS stopping |

### Correctness Verification Against HuggingFace (`Qwen/Qwen3-0.6B`, `bf16`)
- **[`test.py`](../../test.py)**: `13 / 13` prompts passed single-forward logit checks against `AutoModelForCausalLM` (`0` failures).
- **[`test_engine.py`](../../test_engine.py)** (default & stressed `tok_budget=16 num_pages=13`): `17 / 22` exact greedy matches, `5 / 22` tie-gap (`<= 0.125` bf16 ULP) matches, **`0` failures**, validating prefix-cache block hits, free-queue cache reuse, block eviction, and recompute preemption.

---

## 2. Executive Visual Summary

### Rung Progression (RTX A6000 vs. Blog RTX 3060)
![Rung Progression on RTX A6000 vs Blog RTX 3060](charts/a6000_rung_progression.png)

### Arrival-Rate Load Sweep (`1..48 req/s`)
![Arrival-Rate Load Sweep on RTX A6000](charts/a6000_load_sweep.png)

> [!IMPORTANT]
> **Key Headline Findings on RTX A6000 + Xeon E5-2650 v4:**
> 1. **Peak Throughput Parity & A6000 Scaling:** On the blog's `N=100` throughput test, stock `scheduler` (`10 compile + tuned`) reaches **`3,387 tok/s`** (**1.58x** over the blog's RTX 3060 `2,143 tok/s`), landing at **`99.2%` of vLLM 0.34.0 (`3,416 tok/s`)** and **`98.3%` of SGLang 0.5.23 (`3,447 tok/s`)**. Scaling KV cache & decode CUDA graphs to A6000 (`11 a6000-tuned`: `num_pages=16384`, `tok_budget=4096`, graphs up to `256`) pushes `scheduler` to **`3,658 tok/s` at `N=100`** and **`4,595 output tok/s` (`30,499 total tok/s`) at `N=500`**, beating both vLLM (`3,651 tok/s`) and SGLang (`3,893 tok/s`) in offline batch capacity.
> 2. **7.4x Decode Jump from CUDA Graphs:** Because the host CPU is a `2.20 GHz` Xeon E5-2650 v4 paired with a fast Ampere GPU, eager rungs (`02 kv cache` through `07 prefix`) spend **47–61 ms per step** bottlenecked on ~420 Python/PyTorch kernel launches while the A6000 sits >95% idle. Enabling **CUDA Graphs (`rung-08`)** slashes `TPOT p50` **7.4x in one step (`47.5 -> 6.4 ms`)**, and **`torch.compile` (`rung-10`)** cuts it further to **`3.4 ms`**.
> 3. **Mixed-Batch Graph Fallback Explains Online Tail Latency:** Under higher arrival rates (`16..48 req/s`) and `shared-prefix` (`8 req/s`), whenever a new arrival's prefill chunk mixes with running decodes (`nt > b`), [`model/qwen3_lm.py`](../../model/qwen3_lm.py) bypasses CUDA graphs and traverses 28 per-layer `@torch.compiler.disable` breaks in [`model/attention.py`](../../model/attention.py), creating a **~35–37 ms host-dispatch step floor**. **vLLM 0.34.0** (piecewise CUDA graphs across mixed batches) and **SGLang 0.5.23** (separated prefill/decode batches) avoid this cliff and maintain ~1.5–1.8x lower E2E latency at `24–48 req/s`.

---

## 3. Full KPI Tables (RTX A6000 vs. Blog Baselines)

### Table 1: Serve, Random Prompts at `1.8 req/s` (`N=100`, `512` in / `128` out ±80%), plus Max TPS
*(Latencies in ms as `p50 / p90 / p99`; prefix caching OFF for vLLM & SGLang)*

| Engine / Rung | TTFT (ms) | TPOT (ms) | ITL (ms) | E2E (ms) | Max TPS (`N=100`) | Max TPS (`N=500`) | Blog 3060 TPS | A6000 / 3060 (`N=100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01 naive` | (too slow) | (too slow) | (too slow) | (too slow) | — | — | — | — |
| `02 kv cache` | 45928 / 83615 / 95742 | 61.2 / 63.0 / 70.3 | 60.7 / 62.6 / 65.5 | 51927 / 90610 / 103517 | **57** | — | 150 | 0.38x |
| `03 continuous` | 8365 / 13523 / 15632 | 64.7 / 68.4 / 69.7 | 61.6 / 66.3 / 131 | 12699 / 22785 / 27510 | **114** | — | 224 | 0.51x |
| `04 chunked` | 9114 / 16063 / 18003 | 65.9 / 70.3 / 74.5 | 61.2 / 117 / 127 | 13780 / 24957 / 30200 | **108** | — | 222 | 0.49x |
| `05 flash-attn` | 274 / 3939 / 5336 | 49.3 / 50.3 / 52.9 | 49.6 / 51.3 / 53.2 | 5624 / 11321 / 15494 | **145** | — | 577 | 0.25x |
| `06 paged` | 100 / 142 / 156 | 49.7 / 50.4 / 51.4 | 50.2 / 51.1 / 52.6 | 4579 / 10241 / 11383 | **527** | — | 1315 | 0.40x |
| `07 prefix` | 99.5 / 137 / 146 | 47.5 / 48.0 / 48.9 | 47.6 / 49.0 / 50.7 | 4297 / 9806 / 10886 | **532** | — | 1296 | 0.41x |
| `08 graphs` | 80.4 / 116 / 141 | 6.4 / 7.6 / 11.4 | 6.1 / 6.7 / 47.2 | 690 / 1441 / 1682 | **1,219** | — | 1380 | 0.88x |
| `09 overlap` | 97.0 / 120 / 150 | 5.5 / 6.6 / 8.1 | 5.3 / 5.8 / 46.4 | 593 / 1263 / 1493 | **1,245** | — | 1451 | 0.86x |
| `10a compile (untuned)` | 73.5 / 91.9 / 114 | 3.4 / 4.0 / 4.4 | 3.2 / 3.6 / 3.7 | 369 / 795 / 923 | **1,726** | — | 1911 | 0.90x |
| **`10 compile + tuned`** | **43.3 / 45.9 / 66.5** | **3.4 / 4.0 / 4.3** | **3.4 / 3.8 / 4.4** | **378 / 768 / 875** | **3,387** | **3,823** | 2143 | **1.58x** |
| **`11 a6000-tuned`** | **44.9 / 51.3 / 71.4** | **3.4 / 4.0 / 4.4** | **3.3 / 3.8 / 4.4** | **380 / 767 / 883** | **3,658** | **4,595** | — | **1.71x** vs 3060 |
| **`vLLM 0.34.0`** | **35.3 / 51.4 / 63.6** | **3.0 / 3.4 / 3.8** | **3.0 / 3.6 / 4.5** | **292 / 660 / 792** | **3,416** | **3,651** | 2176 | **1.57x** |
| **`SGLang 0.5.23`** | **26.5 / 36.0 / 134** | **2.8 / 3.2 / 4.5** | **2.8 / 3.3 / 4.0** | **311 / 615 / 715** | **3,447** | **3,893** | 2187 | **1.58x** |

---

### Table 2: Serve, Shared Prefix (`384` shared + `~128` suffix ±80%) at `8.0 req/s`
*(Latencies in ms as `p50 / p90 / p99`; prefix caching ON for vLLM & SGLang)*

| Engine / Rung | TTFT (ms) | TPOT (ms) | ITL (ms) | E2E (ms) | `out tok/s` | Blog 3060 TTFT p50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `06 paged (no prefix cache)` | 121 / 149 / 175 | 48.9 / 49.5 / 51.0 | 49.1 / 50.2 / 50.8 | 4129 / 9483 / 11031 | 345 | 47.0 |
| `07 prefix` | 74.5 / 93.5 / 96.6 | 48.9 / 49.7 / 50.5 | 49.3 / 50.3 / 51.5 | 3992 / 9418 / 10991 | 339 | 17.8 |
| `08 graphs` | 52.5 / 65.0 / 93.0 | 8.8 / 11.2 / 29.5 | 6.5 / 7.2 / 49.7 | 748 / 1568 / 2150 | 523 | 17.0 |
| `09 overlap` | 55.1 / 101 / 139 | 6.8 / 8.4 / 9.7 | 5.3 / 5.7 / 49.6 | 612 / 1286 / 1559 | 524 | 22.4 |
| `10a compile (untuned)` | 40.3 / 73.9 / 83.4 | 4.2 / 5.2 / 6.6 | 3.5 / 3.9 / 36.5 | 346 / 802 / 1025 | 530 | — |
| **`10 compile + tuned`** | **37.9 / 62.4 / 79.3** | **4.3 / 5.3 / 7.9** | **3.6 / 4.3 / 34.8** | **358 / 815 / 1038** | **530** | 16.0 |
| **`11 a6000-tuned`** | **39.2 / 71.9 / 82.4** | **4.2 / 5.3 / 35.8** | **3.5 / 3.9 / 36.1** | **342 / 799 / 1021** | **529** | — |
| **`vLLM 0.34.0`** | **25.0 / 28.1 / 36.8** | **3.4 / 3.6 / 3.9** | **3.2 / 4.1 / 12.0** | **278 / 635 / 795** | **544** | 18.0 |
| **`SGLang 0.5.23`** | **34.7 / 51.0 / 65.7** | **3.4 / 4.0 / 4.7** | **2.9 / 3.6 / 22.7** | **310 / 663 / 807** | **554** | 17.7 |

---

### Table 3: Closed-Loop Step Latency (`batch=8`, `128` in / `64` out, `p50 / p90 / p99` ms)

| Rung | `decode step` (ms) | `prefill` (ms) | `batch` (ms) | Blog 3060 `decode step` p50 |
| :--- | :---: | :---: | :---: | :---: |
| `01 naive` | 60.8 / 64.0 / 65.2 | 59.3 / 63.7 / 64.3 | 3882 / 3971 / 3995 | 83.6 |
| `02 kv cache` | 61.0 / 61.9 / 62.4 | 67.2 / 68.6 / 68.7 | 3888 / 3906 / 3913 | 11.2 |
| `03 continuous` | 62.0 / 62.8 / 64.1 | 66.8 / 68.3 / 68.5 | 3945 / 3952 / 3953 | 12.3 |
| `04 chunked` | 60.8 / 62.2 / 126 | 65.1 / 66.4 / 67.4 | 4125 / 4137 / 4152 | 12.8 |
| `05 flash-attn` | 49.8 / 50.7 / 51.4 | 50.2 / 50.7 / 51.0 | 3252 / 3273 / 3274 | 9.6 |
| `06 paged` | 48.8 / 49.7 / 50.7 | 48.3 / 48.9 / 49.1 | 3185 / 3205 / 3224 | 9.1 |
| `07 prefix` | 46.7 / 47.6 / 48.9 | 46.7 / 47.4 / 47.9\* | 2971 / 2995 / 2995 | 9.4 |
| `08 graphs` | **6.3 / 6.9 / 7.2** | 47.5 / 47.8 / 48.3\* | **454 / 457 / 458** | 6.7 |
| `09 overlap` | **5.5 / 6.0 / 6.3** | 48.1 / 49.1 / 49.3\* | **409 / 415 / 415** | 6.1 |
| `10a compile (untuned)` | **3.5 / 3.6 / 3.6** | 36.3 / 36.4 / 36.6\* | **265 / 265 / 265** | — |
| **`10 compile + tuned`** | **3.5 / 3.9 / 4.3** | **36.8 / 37.2 / 37.3\*** | **268 / 269 / 270** | 4.6 |
| **`11 a6000-tuned`** | **3.5 / 3.9 / 4.2** | **36.1 / 37.5 / 39.5\*** | **268 / 270 / 272** | — |

*\*Prefix cache hits: closed-loop benchmark re-runs the same 8 prompts (`7/8` pages cached, final page prefilled).*

---

### Table 4: Arrival-Rate Load Sweep (`1..48 req/s`, Random `512` in / `128` out ±80%)

| Rate (`req/s`) | Engine | TTFT (`p50/p90/p99`) | TPOT (`p50/p90/p99`) | ITL (`p50/p90/p99`) | E2E (`p50/p90/p99`) | `out tok/s` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | `scheduler (compile+tuned)` | 49.3 / 52.7 / 89.8 | 3.4 / 3.8 / 4.2 | 3.4 / 4.0 / 4.4 | 355 / 754 / 874 | 77 |
| **1** | `scheduler (a6000-tuned)` | 45.2 / 52.0 / 77.1 | 3.3 / 3.7 / 4.0 | 3.2 / 3.6 / 4.1 | 340 / 721 / 841 | 77 |
| **1** | `vLLM 0.34.0` | 36.7 / 50.4 / 70.8 | 3.0 / 3.3 / 3.5 | 2.9 / 3.5 / 4.2 | 281 / 638 / 727 | 74 |
| **1** | `SGLang 0.5.23` | 26.7 / 28.8 / 41.7 | 2.7 / 3.0 / 3.2 | 2.7 / 3.2 / 3.6 | 278 / 598 / 671 | 75 |
| **2** | `scheduler (compile+tuned)` | 48.0 / 50.8 / 89.6 | 3.6 / 4.1 / 4.4 | 3.6 / 4.1 / 4.5 | 392 / 800 / 928 | 154 |
| **2** | `scheduler (a6000-tuned)` | 43.2 / 50.5 / 74.2 | 3.5 / 3.9 / 4.4 | 3.4 / 3.8 / 4.3 | 384 / 770 / 897 | 154 |
| **2** | `vLLM 0.34.0` | 33.8 / 47.0 / 58.9 | 3.1 / 3.4 / 3.6 | 3.1 / 3.7 / 4.3 | 295 / 678 / 780 | 147 |
| **2** | `SGLang 0.5.23` | 26.7 / 29.4 / 40.1 | 2.8 / 3.1 / 3.5 | 2.7 / 3.3 / 4.1 | 273 / 606 / 697 | 150 |
| **4** | `scheduler (compile+tuned)` | 39.8 / 58.2 / 84.4 | 3.8 / 4.5 / 4.9 | 3.6 / 4.2 / 34.4 | 393 / 851 / 1037 | 301 |
| **4** | `scheduler (a6000-tuned)` | 40.7 / 54.2 / 80.8 | 3.7 / 4.4 / 4.8 | 3.5 / 3.9 / 35.8 | 384 / 814 / 1017 | 301 |
| **4** | `vLLM 0.34.0` | 32.0 / 43.8 / 56.3 | 3.2 / 3.7 / 3.8 | 3.2 / 3.8 / 4.8 | 310 / 700 / 835 | 293 |
| **4** | `SGLang 0.5.23` | 26.7 / 29.5 / 42.7 | 2.9 / 3.3 / 3.8 | 2.8 / 3.3 / 6.2 | 284 / 617 / 743 | 299 |
| **8** | `scheduler (compile+tuned)` | 38.7 / 69.6 / 76.9 | 4.6 / 5.4 / 6.6 | 3.9 / 4.6 / 34.8 | 483 / 999 / 1124 | 597 |
| **8** | `scheduler (a6000-tuned)` | 43.9 / 79.8 / 94.6 | 4.5 / 5.4 / 7.0 | 3.8 / 4.2 / 39.5 | 508 / 1009 / 1139 | 597 |
| **8** | `vLLM 0.34.0` | 32.8 / 43.4 / 55.9 | 3.5 / 4.0 / 4.3 | 3.4 / 4.1 / 21.7 | 361 / 772 / 888 | 581 |
| **8** | `SGLang 0.5.23` | 28.6 / 33.9 / 43.3 | 3.2 / 3.7 / 4.0 | 3.0 / 3.5 / 16.4 | 323 / 688 / 829 | 583 |
| **12** | `scheduler (compile+tuned)` | 39.7 / 70.5 / 98.8 | 5.2 / 6.7 / 7.7 | 4.2 / 5.2 / 35.2 | 512 / 1222 / 1571 | 843 |
| **12** | `scheduler (a6000-tuned)` | 41.8 / 75.9 / 101 | 5.2 / 6.8 / 7.3 | 4.1 / 5.2 / 37.0 | 550 / 1236 / 1584 | 852 |
| **12** | `vLLM 0.34.0` | 33.8 / 46.3 / 57.2 | 3.9 / 4.5 / 5.1 | 3.6 / 4.5 / 22.3 | 383 / 842 / 984 | 845 |
| **12** | `SGLang 0.5.23` | 28.8 / 40.2 / 49.5 | 3.6 / 4.2 / 4.7 | 3.2 / 4.1 / 16.9 | 341 / 763 / 910 | 862 |
| **16** | `scheduler (compile+tuned)` | 43.2 / 83.8 / 101 | 6.7 / 8.7 / 35.6 | 4.6 / 6.0 / 36.1 | 640 / 1564 / 1871 | 1,104 |
| **16** | `scheduler (a6000-tuned)` | 51.0 / 91.3 / 107 | 6.7 / 9.2 / 38.2 | 4.5 / 6.0 / 38.0 | 672 / 1586 / 1918 | 1,109 |
| **16** | `vLLM 0.34.0` | 34.8 / 51.1 / 69.7 | 4.3 / 5.2 / 5.5 | 3.8 / 4.9 / 23.0 | 437 / 965 / 1189 | 1,115 |
| **16** | `SGLang 0.5.23` | 29.9 / 44.1 / 48.2 | 4.1 / 5.0 / 6.4 | 3.4 / 5.0 / 18.1 | 382 / 898 / 1131 | 1,112 |
| **24** | `scheduler (compile+tuned)` | 73.4 / 101 / 109 | 12.1 / 19.4 / 36.9 | 6.8 / 35.6 / 37.2 | 1130 / 2535 / 3350 | 1,971 |
| **24** | `scheduler (a6000-tuned)` | 75.9 / 97.2 / 108 | 11.6 / 17.2 / 37.7 | 6.6 / 36.8 / 38.2 | 1126 / 2476 / 3125 | 1,992 |
| **24** | `vLLM 0.34.0` | 44.8 / 64.7 / 80.3 | 6.5 / 8.3 / 23.5 | 5.0 / 13.1 / 25.9 | 671 / 1448 / 1801 | 2,036 |
| **24** | `SGLang 0.5.23` | 38.8 / 51.8 / 65.1 | 6.7 / 9.7 / 26.2 | 4.8 / 15.3 / 40.1 | 660 / 1481 / 1788 | 2,015 |
| **32** | `scheduler (compile+tuned)` | 75.5 / 97.1 / 107 | 15.6 / 20.4 / 36.4 | 8.6 / 35.2 / 36.5 | 1458 / 3087 / 3790 | 2,429 |
| **32** | `scheduler (a6000-tuned)` | 83.0 / 105 / 116 | 17.7 / 35.8 / 42.4 | 9.5 / 38.4 / 42.7 | 1472 / 3436 / 4405 | 2,428 |
| **32** | `vLLM 0.34.0` | 53.0 / 72.3 / 97.3 | 8.3 / 11.2 / 23.5 | 6.3 / 21.9 / 26.7 | 841 / 1753 / 2288 | 2,542 |
| **32** | `SGLang 0.5.23` | 44.2 / 56.0 / 72.1 | 10.0 / 13.8 / 49.5 | 6.4 / 19.5 / 56.8 | 885 / 2020 / 2608 | 2,561 |
| **48** | `scheduler (compile+tuned)` | 94.6 / 118 / 197 | 23.2 / 37.5 / 39.8 | 14.2 / 39.0 / 41.1 | 2054 / 4018 / 4730 | 3,001 |
| **48** | `scheduler (a6000-tuned)` | 88.5 / 109 / 116 | 22.4 / 36.8 / 39.8 | 13.4 / 39.2 / 40.9 | 1923 / 3798 / 4553 | 3,076 |
| **48** | `vLLM 0.34.0` | 74.8 / 102 / 124 | 13.3 / 20.9 / 31.8 | 10.3 / 26.9 / 41.7 | 1316 / 2753 / 3312 | 3,238 |
| **48** | `SGLang 0.5.23` | 50.2 / 74.1 / 101 | 17.2 / 32.1 / 133 | 10.6 / 23.5 / 178 | 1553 / 3284 / 3967 | 3,205 |

---

## 4. Deep-Dive Systems Analysis & Next-Step Optimizations

1. **Why Eager Rungs Were CPU-Starved (`01`..`07`) While Graph + Compile Rungs Flew (`08`..`11`):**
   - On `Qwen3-0.6B`, 28 decoder layers execute ~420 eager PyTorch ops per forward pass. On the `Xeon E5-2650 v4 @ 2.20 GHz`, Python/PyTorch dispatch costs ~115 µs/op (~48 ms/step), completely masking `02 kv cache` vs. `01 naive` (`61.0 ms` vs. `60.8 ms` decode step in Table 3).
   - Once **CUDA Graphs (`08 graphs`)** collapse all 28 decode layers into a single graph replay, host dispatch vanishes and `decode step` drops **7.4x (`46.7 -> 6.3 ms`)**. Adding **`torch.compile` (`10 compile`)** fuses RMSNorm, QKNorm, RoPE, and SwiGLU kernels inside the captured graph, cutting `decode step` to **`3.5 ms`** (vs. `4.6 ms` on the blog's 3060).

2. **Why `~35 ms` Appears in `scheduler`'s `prefill` and High-Load `ITL p99`:**
   - Diagnostic tracing (`TORCH_LOGS="recompiles"`) confirmed `torch._dynamo` compiles `Qwen3.forward` with only 3 specializations, **but** `@torch.compiler.disable` on `_write_kv_and_attend` in [`model/attention.py`](../../model/attention.py) splits the compiled forward pass into **29 Dynamo subgraphs per step** whenever CUDA graphs are not used (`nt > b`, i.e., any prefill or mixed prefill+decode step).
   - At `4..16 req/s`, `ITL p50` stays at `3.4–4.6 ms` (pure decode graph steps), while `ITL p99` locks onto **`34.4–36.1 ms`** (steps where an incoming request's prefill mixes into the decode batch). At `24..48 req/s`, nearly every step contains a prefill chunk, pulling `TPOT p50` up to `12–23 ms`.

> [!TIP]
> **Two High-Impact Optimizations for A6000:**
> 1. **Separate Prefill Steps from Decode Steps (SGLang-style Scheduler Policy):** Instead of mixing prefill chunks into every decode step in [`engine.py`](../../engine.py), running pure decode steps on CUDA graphs and batching prefills every `K` steps keeps `90%+` of steps on the `3.5 ms` CUDA graph even at `32–48 req/s`.
> 2. **Register Custom Op for KV Write + FlashInfer Run (Zero Graph Breaks):** Wrapping `_write_kv_and_attend` as a `torch.library.custom_op` (mutating `kv_cache` in-place without `@torch.compiler.disable` graph breaks) eliminates the 28 Python transitions during prefill, cutting single-step `prefill_ms` from `~36 ms` down toward `<8 ms`.

---

## 5. Reproducing These Benchmarks

```bash
# 1. Sync scheduler environment
uv sync --group dev

# 2. Run scheduler master + A6000-tuned + rung-01..10 ablation
.venv/bin/python scripts/run_suite.py --target scheduler --name scheduler-final
.venv/bin/python scripts/run_suite.py --target a6000-tuned --name scheduler-a6000-tuned
.venv/bin/python scripts/run_ablation.py

# 3. Run vLLM 0.34.0 and SGLang 0.5.23 via unified OpenAI HTTP streaming driver
python scripts/run_http_engine.py --engine vllm --vllm-bin /path/to/vllm
python scripts/run_http_engine.py --engine sglang --sglang-python /path/to/sglang/python

# 4. Regenerate summary tables and plots
.venv/bin/python scripts/compile_results.py
```
