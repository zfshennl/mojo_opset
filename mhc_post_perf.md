# mhc_post performance report

Generated 2026-11-18 (UTC) on host `ascend-950pr-223-2-2`.

```sh
pytest tests/performance/functions/test_mhc_post.py \
       --perf-l2-flush --perf-trace-dir <traces-dir> \
       --perf-output mhc_post_perf.json
```

## Environment

| Item | Value |
| --- | --- |
| Target / device | `npu.a5.950pr` / Ascend950PR_9579 (index 0, 56 vector cores) |
| Device memory / L2 | 123.2 GiB / 128 MiB |
| Implementation | `triton` (kernel `_mhc_post_kernel`, 1 kernel per call) |
| Software | python 3.11.17, torch 2.13.0+cpu, torch_npu 2.13.0, triton_ascend 3.6.0 |
| Revision | `cb4de1a4b938` on branch `npu_kernels_dev5` (mhc_post feature commit) |
| Raw data | `mhc_post_perf.tar.gz` = `mhc_post_perf.json` + per-case `kernel_details.csv` |

## Measurement

| Setting | Value |
| --- | --- |
| Timers | e2e, profiler (profiler = per-call kernel span) |
| Warmup / repeats / instances | 10 / 20 / 2 (rotate) |
| L2 flush | `buffer_sum_read_v1:201326592` — 192 MiB buffer summed (read) before every measured call, as triton-ascend `do_bench_npu` |
| Flush scope | Runs outside every timed window; its `ReduceSum` kernel is never attributed to a profiler sample |
| Flush buffer vs L2 | 192 MiB buffer > 128 MiB L2, so cached lines are fully replaced |
| Traces | retained per case under `--perf-trace-dir` (`kernel_details.csv` per case) |
| Harness | `harness_sha256 2c1ea1c1fbeb…` |

## Workload

Real mHC model specs, all `hc_mult=4`: GLM-5.3-Flash / DeepSeek-V4-Flash
(hidden 4096), DeepSeek V4.1 (hidden 5120), DeepSeek V4-Pro (hidden 7168).
Serving scenarios per spec: batched decode, speculative verification
(256 sequences × 5 tokens) and chunked prefill (2048 / 8192 tokens).

## Results (cold L2 per measured call)

Profiler time is the span of the single `_mhc_post_kernel` device kernel per
call; e2e is synchronized host wall time. IO bytes = read `T·m·H` bf16
(residual) + `T·H` bf16 (x) + `T·(m+m²)` fp32 gates + write `T·m·H` bf16;
effective bandwidth = IO bytes ÷ profiler median; MBU = bandwidth ÷ chip GM
peak 1.4 TB/s (957b, skill `ascend950pr.json`).

| Case | tokens | mult | hidden | IO (MiB) | profiler µs median (p10–p90) | e2e µs | BW (TB/s) | MBU total (read-only) | mem Δpeak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| glm53flash-decode-256 | 256 | 4 | 4096 | 18.02 | 12.91 (12.3–13.3) | 49.3 | 1.46 | 104.5% (58.1%) | 8.0 |
| glm53flash-verify-1280 | 1280 | 4 | 4096 | 90.10 | 43.21 (42.0–43.7) | 95.1 | 2.19 | 156.2% (86.8%) | 40.0 |
| glm53flash-chunked-prefill-2048 | 2048 | 4 | 4096 | 144.16 | 72.26 (69.9–73.3) | 174.2 | 2.09 | 149.4% (83.1%) | 64.0 |
| glm53flash-chunked-prefill-8192 | 8192 | 4 | 4096 | 576.62 | 379.61 (377.9–381.1) | 426.6 | 1.59 | 113.8% (63.3%) | 256.0 |
| v41-decode-256 | 256 | 4 | 5120 | 22.52 | 16.65 (16.1–17.1) | 58.1 | 1.42 | 101.3% (56.3%) | 10.0 |
| v41-dspark-verify-1280 | 1280 | 4 | 5120 | 112.60 | 63.09 (62.7–64.0) | 114.6 | 1.87 | 133.7% (74.3%) | 50.0 |
| v41-chunked-prefill-2048 | 2048 | 4 | 5120 | 180.16 | 105.62 (104.4–107.3) | 151.4 | 1.79 | 127.8% (71.0%) | 80.0 |
| v41-chunked-prefill-8192 | 8192 | 4 | 5120 | 720.62 | 496.15 (494.8–498.6) | 581.5 | 1.52 | 108.8% (60.5%) | 320.0 |
| v4pro-decode-256 | 256 | 4 | 7168 | 31.52 | 17.87 (17.6–18.2) | 64.6 | 1.85 | 132.1% (73.4%) | 14.0 |
| v4pro-chunked-prefill-2048 | 2048 | 4 | 7168 | 252.16 | 143.57 (140.2–145.1) | 193.3 | 1.84 | 131.5% (73.1%) | 112.0 |

## Notes

- All 10 cases passed with exit status 0; no skips.
- Per-sample kernel details contain only `_mhc_post_kernel`; the L2-flush
  `ReduceSum` kernels appear in the retained traces but are excluded from all
  statistics (30 launches per case in `kernel_details.csv`).
- **MBU total > 100% on mid shapes is the L2 write-back window, not an
  error**: the flush clears L2 *before* the call, so reads come from HBM
  (read-only MBU 56–87%), while the ≤128 MiB write set is absorbed as dirty
  L2 lines and drains during the *next* flush, outside the kernel window.
  MBU calibers (per case): `MBU_total = (B_read+B_write)/(t·1.4 TB/s)`,
  `MBU_read = B_read/(t·1.4 TB/s)`, and for write sets beyond L2
  `MBU_hbm = (B_read + B_write − 128 MiB)/(t·1.4 TB/s)` (absorption upper
  bound ⇒ DRAM-utilization lower bound; the excess of MBU_total over
  MBU_hbm is exactly the absorbed-write term). For the 8192-token cases the
  write set (256/320 MiB) exceeds L2: charging the forced spill plus reads
  gives 470.4 MB / 379.6 µs = 1.24 TB/s = **88.5% of GM peak** (v41-8192:
  621.4 MB / 496.2 µs = 1.25 TB/s = 89.5%) — the kernel saturates the memory
  side in the large regime.
- **Cold write vs cold read control (same host, 30 reps, L2 flushed outside
  timing)**: `fill_` of 40 MiB completes in 23.2 µs (1.81 TB/s) while a
  `sum()` read of the same 40 MiB takes 41.3 µs (1.01 TB/s); at 128 MiB it is
  50.2 µs (2.67 TB/s) vs 106.3 µs (1.26 TB/s). A cold write finishing faster
  than a cold read — and faster than the 1.4 TB/s HBM peak allows — proves
  stores retire at L2 (write-back) and the DRAM drain is deferred; it also
  rules out read amplification, which would *lower* effective bandwidth
  (MTE2 0.9+ with read-only MBU ≤ 87% shows reads are cold and
  DRAM-bounded).

## Bound analysis per scenario (kernel_details.csv pipeline ratios)

`aiv_*_ratio` = fraction of vector-core kernel time each pipeline is busy
(1.00 = saturated); medians over 30 launches per case.

| Case | dur µs | blocks | VEC | SCALAR | MTE2 load | MTE3 store | Bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| glm53flash-decode-256 | 12.74 | 56 | 0.70 | 0.30 | 0.62 | 0.18 | mixed load+vector |
| glm53flash-verify-1280 | 42.71 | 56 | 0.88 | 0.24 | 0.91 | 0.24 | **dual saturation (load + vector)** |
| glm53flash-chunked-prefill-2048 | 72.90 | 56 | 0.82 | 0.22 | 0.95 | 0.23 | dual saturation, load-leaning |
| glm53flash-chunked-prefill-8192 | 380.53 | 56 | 0.60 | 0.15 | 0.99 | 0.49 | **MTE2 load-bound** |
| v41-decode-256 | 16.29 | 56 | 0.63 | 0.19 | 0.39 | 0.17 | mixed, vector-leaning |
| v41-dspark-verify-1280 | 63.37 | 56 | 0.70 | 0.14 | 0.50 | 0.19 | mixed |
| v41-chunked-prefill-2048 | 106.75 | 56 | 0.67 | 0.13 | 0.60 | 0.18 | mixed |
| v41-chunked-prefill-8192 | 498.38 | 56 | 0.56 | 0.10 | 0.84 | 0.23 | load-leaning |
| v4pro-decode-256 | 17.75 | 56 | 0.82 | 0.30 | 0.71 | 0.22 | dual saturation |
| v4pro-chunked-prefill-2048 | 144.47 | 56 | 0.72 | 0.22 | 0.98 | 0.26 | **MTE2 load-bound** |

- Unlike `hc_collapse` (VEC ≤ 0.35 everywhere), **mhc_post co-saturates the
  vector pipe** (VEC 0.56–0.88): computing `m+1` FP32 Axpy per output element
  across `m·H` outputs per token raises arithmetic intensity to ~1.6 ALU-eq/IO
  byte (hc_collapse ≈ 0.9), so loads and vector issue overlap nearly fully on
  the whole-row-tile shapes.
- Large prefill (≥ 2048 tokens at hidden 7168, 8192 at 4096/5120): MTE2
  0.84–0.99 — DRAM-read bound, the intended regime.
- Stores never limit (MTE3 ≤ 0.49); scalar overhead ≤ 0.30 and shrinking with
  size.

---

# ALU-eq 计算量与 MFU / MBU（a5 实测 / a2 预估）

口径沿用 situ_and_mul_perf.md / hc_collapse_perf.md 建立的标定指令模型
（ops-theoretical-performance-estimation skill 的 `vector_instruction_types.json`，
fp32 256 B/指令 = 64 元素/条）：ALU 与 Cast 各计 1（fp32↔bf16 转换
`conversion_2slot_t1`，asc-devkit 表 10），乘加按 **Axpy（融合 FMA）计 1**，
分立 Mul+Add 为上界；MFU 分母为 op 口径向量峰值（a5 957b = 56 核 × 1.65 GHz
× 2 槽 × 64 元素 = **11.83 TOPS**；a2 910B1 = 48 核 × 1.85 GHz × 64 元素、
单发射 = **5.68 TOPS**）；MBU 分母为 957b chip GM 峰值 **1.4 TB/s**
（skill `ascend950pr.json`；本机 d2d copy 参考 ≈1.44 TB/s）。

## 每输出元素 ALU-eq（m = hc_mult）

输出 `T·m·H` 个元素，逐指令计数（真实流，非逐元素朴素折算）：

| 步骤 | 指令 | 每输出元素 |
| --- | --- | ---: |
| residual bf16→fp32 | Cast ×（每 res 元素 1 次，供 m 个输出流复用） | 1 |
| x bf16→fp32 | Cast ×（每 x 元素 1 次，供 m 个输出流复用） | 1/m |
| `acc += comb_i ⊗ res_i`（行广播乘加） | Axpy × m | m |
| `acc += post ⊗ x`（行广播乘加） | Axpy × 1 | 1 |
| 输出 fp32→bf16 | Cast | 1 |
| **合计** | | **m + 3 + 1/m** |

m=4 → **7.25 ALU-eq/输出元素**（分立 Mul+Add 上界 12.25，×1.69）；
ALU-eq 总量 = (m+3+1/m)·T·m·H = **29·T·H**（m=4）。
算术强度 ≈ 29H / (18H + 80) ≈ **1.61 ALU-eq/IO 字节**。

## a5（957b，实测时长，冷 L2）

| Case | T·m·H | ALU-eq 总量 | MFU（Axpy 口径 / 11.83 TOPS） | MBU（总口径） | MBU（读侧） |
| --- | ---: | ---: | ---: | ---: | ---: |
| glm53flash-decode-256 | 4,194,304 | 30,408,704 | 19.9% | 104.5% | 58.1% |
| glm53flash-verify-1280 | 20,971,520 | 152,043,520 | **29.7%** | 156.2% | 86.8% |
| glm53flash-chunked-prefill-2048 | 33,554,432 | 243,269,632 | 28.5% | 149.4% | 83.1% |
| glm53flash-chunked-prefill-8192 | 134,217,728 | 973,078,528 | 21.7% | 113.8% | 63.3% |
| v41-decode-256 | 5,242,880 | 38,010,880 | 19.3% | 101.3% | 56.3% |
| v41-dspark-verify-1280 | 26,214,400 | 190,054,400 | 25.5% | 133.7% | 74.3% |
| v41-chunked-prefill-2048 | 41,943,040 | 304,087,040 | 24.3% | 127.8% | 71.0% |
| v41-chunked-prefill-8192 | 167,772,160 | 1,216,348,160 | 20.7% | 108.8% | 60.5% |
| v4pro-decode-256 | 7,340,032 | 53,215,232 | 25.2% | 132.1% | 73.4% |
| v4pro-chunked-prefill-2048 | 58,720,256 | 425,721,856 | 25.1% | 131.5% | 73.1% |

- **MFU 19–30%，与双饱和（MTE2 0.9 + VEC 0.85）自洽**：纯读侧访存受限的
  MFU 上限 = 1.61 × 1.4/11.83 ≈ 19.1%（decode-256 即贴线 19.9%）；verify/
  prefill-2048 达 28–30% 是因为写流量被 L2 写回吸收、kernel 窗口内实际只付
  读带宽（读侧 1.16–1.22 TB/s ≈ 83–87% 峰值），等效带宽口径（含写）超过
  chip 峰值，MBU 总口径随之 >100%。
- 大 shape（8192 token）写集超过 L2，仅 128 MiB 部分被吸收，含强制落盘的
  HBM 估计流量 1.24 TB/s = 88.5% 峰值（v41-8192：89.5%；吸收取上界故为
  利用率下界），MFU 回落至 21%（吸收余量收窄，读侧回落到 63%）。
- Roofline 平衡点 11.83/1.4 ≈ 8.4 ALU-eq/B，本算子 1.61 远低于它——向量
  峰值不是瓶颈，VEC 0.56–0.88 的高占用是双发射流水与访存重叠的表现。

## a2（910B1，预估；无实测时长）

ALU-eq 与 a5 相同（数学一致）。tile 差异：m=4 上限 4608——H=4096 整行单块
（同 a5），H=5120 落 2×2560（a5 为整行 5120），H=7168 落 2×3584（同 a5）。
910B1 向量峰值减半（5.68 TOPS）而 HBM 更高（1.8 TB/s，内部给定），
计算侧下界 ≈ 访存侧下界的 0.51，**访存仍是瓶颈**：

| Case | ALU-eq 总量 | 访存侧预估时长 | 计算侧下界 | 预估 MFU |
| --- | ---: | ---: | ---: | ---: |
| glm53flash-decode-256 | 30,408,704 | 10.5 µs | 5.4 µs | 51.0% |
| glm53flash-verify-1280 | 152,043,520 | 52.5 µs | 26.8 µs | 51.0% |
| glm53flash-chunked-prefill-2048 | 243,269,632 | 84.0 µs | 42.8 µs | 51.0% |
| glm53flash-chunked-prefill-8192 | 973,078,528 | 335.9 µs | 171.2 µs | 51.0% |
| v41-decode-256 | 38,010,880 | 13.1 µs | 6.7 µs | 51.0% |
| v41-dspark-verify-1280 | 190,054,400 | 65.6 µs | 33.4 µs | 51.0% |
| v41-chunked-prefill-2048 | 304,087,040 | 104.9 µs | 53.5 µs | 51.0% |
| v41-chunked-prefill-8192 | 1,216,348,160 | 419.8 µs | 214.0 µs | 51.0% |
| v4pro-decode-256 | 53,215,232 | 18.4 µs | 9.4 µs | 51.0% |
| v4pro-chunked-prefill-2048 | 425,721,856 | 146.9 µs | 74.9 µs | 51.0% |

访存受限稳态下 910B1 的 MFU 由 1.61 × 1.8/5.68 ≈ **51.0%** 给出（hc_collapse
同口径 28.5%——mhc_post 算术强度更高使读数进一步抬升），但绝对耗时由带宽
决定。待上板校准点：HBM 实测带宽（此处 1.8 TB/s）与 910B1 launch 地板
（hc_collapse 实测小 shape 地板 ~8–11 µs，decode-256 预估 10.5 µs 已接近，
可能部分落入地板）。

## 口径校验（本机 950PR `kernel_details.csv` 实测）

对 10 个 case 取 `aiv_total_cycles`（30 次 launch 中位；56 核聚合忙周期）：
cycles/输出元素 × 128（双发射满载 = 128 元素-op/周期/核）= 22.1–34.3 等效
ALU-eq/元素，高于模型值 7.25——因为该 kernel 访存受限，墙钟周期由 load
决定（VEC 占用 0.56–0.88），且行广播乘加的发射宽度未必满 64 元素。与
situ 报告中"计算受限 kernel 模型/实测 = 97–101%"形成对照：模型 ALU-eq 是
**有用计算量（MFU 分子）**，不是周期占据；两份报告口径一致、互为补充。

| Case | aiv_total_cycles | cycles/输出元素 | ×128 等效 ALU-eq | 模型 | VEC 占用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| glm53flash-decode-256 | 908,532 | 0.217 | 27.7 | 7.25 | 0.70 |
| glm53flash-verify-1280 | 3,622,953 | 0.173 | 22.1 | 7.25 | 0.88 |
| glm53flash-chunked-prefill-2048 | 6,237,738 | 0.186 | 23.8 | 7.25 | 0.82 |
| glm53flash-chunked-prefill-8192 | 34,158,340 | 0.254 | 32.6 | 7.25 | 0.60 |
| v41-decode-256 | 1,246,697 | 0.238 | 30.4 | 7.25 | 0.64 |
| v41-dspark-verify-1280 | 5,581,424 | 0.213 | 27.3 | 7.25 | 0.71 |
| v41-chunked-prefill-2048 | 9,410,520 | 0.224 | 28.7 | 7.25 | 0.67 |
| v41-chunked-prefill-8192 | 45,004,154 | 0.268 | 34.3 | 7.25 | 0.56 |
| v4pro-decode-256 | 1,368,102 | 0.186 | 23.9 | 7.25 | 0.82 |
| v4pro-chunked-prefill-2048 | 12,589,287 | 0.214 | 27.4 | 7.25 | 0.71 |

自洽性抽查：verify-1280 的 3.62M cycles ≈ 56 核 × 1.65 GHz × 42.7 µs × 92%
平均占用，与 duration/vec_ratio 相符。

## 备注

- 行广播乘加若编译器未融合为 FMA（分立 Mul+Add），ALU-eq 与 MFU ×1.69
  （7.25 → 12.25 每输出元素）。
- 口径参照（ops-transformer 官方 AscendC 实现）：其 classic-AllX 模板
  （`Muls` + n×`Axpy`、x 一次性 cast 复用）与本文 7.25 ALU-eq/元素模型同构；
  其 regbase 主路径按输出流逐行重装载重 cast，为 2m+3 = 11/元素（GM 流量
  相同，仅寄存器指令流更重）。官方同样未用 cube/矩阵乘（K=hc_mult=4）。
- 本仓 a2 Triton 内核的 ALU-eq 口径与上表一致（同一数学）；tiling：小 T 对半
  切 d 填核（地板 256 元素）、tile 受驻留预算 (m+2)×8B/元素 封顶；当
  num_tokens ≥ 核数时 grid 只按 token 均衡连续切分（首 extra 核 base+1 个
  token），h_block 不进 grid、由该核串行处理同 token 的全部连续 h_block。
  模型 shape 的分块结论：4096 整行 / 5120→2×2560 / 7168→2×3584；绝对
  时长需 910B1 上板复核。
- 分立 FMA×2 口径（a5 23.65T / a2 11.37T）作 MFU 分母时分子同步 ×2，
  MFU 不变；MBU 分母换 9589 档（1.6 TB/s）时数值 ×0.875。
- MBU 总口径在写集 ≤ L2（128 MiB）的 case 上含被 L2 吸收的写流量，
  读侧口径与"写强制落盘"口径（大 shape 88.5–89.5% 峰值）是更严格的表述。
- a2 预估假设：HBM 1.8 TB/s、vec_freq=1850（INI 无独立项，取 cube_freq）、
  指令相对权重沿用 950 标定（2201 无标定数据）。
