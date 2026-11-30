# moe_finalize_routing 性能报告

> 算子：`mojo_opset.functions.moe_finalize_routing`
>
> 目标：`npu.a5`（Ascend 950PR），A5 Triton 实现；A2 代码路径通过
> `--mojo-target npu.a2` 在同一物理设备上验证。
>
> 模型场景：Qwen3.8-Flash-Next / Qwen4Exp（hidden 2048、512 experts、
> Top-10）、Qwen3.5-MoE（hidden 2048、Top-8）、DeepSeek-V3（hidden 7168、
> Top-8）、Mixtral-8x7B（hidden 4096、Top-2）、GLM-5.3-Flash（hidden 4096、
> Top-8）、Kimi-K3 MegaMoe（hidden 3584、Top-16）和 DeepSeek-V4
> mix_placement（Top-8+1 shared route），并覆盖 column-major、drop-pad 3D、
> residual、bias、AllGather/All2All unpermute 与 EP expert-mask 路径。
>
> 原始数据：`moe_finalize_routing_perf.tar.gz`（`finalize_a5_l2.json`、
> `finalize_torch_l2.json`、`finalize_asc_l2.json`、`finalize_ours_match_l2.json`、
> `finalize_perf_all17.json`、`finalize_vllm_perf.json`、
> `finalize_shared_route_perf.json`、三表采集日志、
> `finalize_detail_all17.log` 与 `msprof_finalize/`
> PipeUtilization/OpBasicInfo CSV）。

## 1. 测量口径

| 项目 | 值 |
| --- | --- |
| 设备 | Ascend 950PR，56 VectorCore，128 MiB L2 |
| 软件 | CANN 9.2.0、torch 2.13.0、torch_npu 2.13.0、triton 3.6.0 |
| kernel 计时 | `torch_npu.profiler` NPU kernel span，单调用中位，冷 L2 |
| 冷 L2 | 每次调用前读取 192 MiB FP32 buffer 求和，flush 在计时窗口之外 |
| 采样 | warmup 10、repeats 20，中位数 |
| 基线 | `--mojo-implementation torch`，相同输入、同场次冷 L2 |

## 2. 结果

| case | NUM_ROWS×K×H | mode | Triton µs | torch µs | 加速 |
| --- | --- | ---: | ---: | ---: | ---: |
| qwen3.8-flash-next-decode-b1 | 1×10×2048 | 2 | 4.38 | 262.41 | 59.9× |
| qwen3.8-flash-next-decode-b64 | 64×10×2048 | 2 | 5.50 | 259.72 | 47.2× |
| qwen3.8-flash-next-decode-b256 | 256×10×2048 | 2 | 10.26 | 378.20 | 36.9× |
| qwen3.8-flash-next-prefill-2048 | 2048×10×2048 | 2 | 59.47 | 1725.67 | 29.0× |
| qwen3.8-flash-next-prefill-8192 | 8192×10×2048 | 2 | 252.04 | 6607.80 | 26.2× |
| qwen3.5-moe-prefill-8192 | 8192×8×2048 | 2 | 202.42 | 5184.58 | 25.6× |
| deepseek-v3-prefill-2048 | 2048×8×7168 | 2 | 181.63 | 4589.38 | 25.3× |
| qwen3.8-column-major-prefill-8192 | 8192×10×2048 | 0 | 262.02 | 6437.44 | 24.6× |
| qwen3.8-drop-pad-3d-prefill-2048 | 2048×10×2048 | 3 | 58.66 | 1702.06 | 29.0× |
| qwen3.8-residual-decode-b256 | 256×10×2048 | 2 | 14.38 | 256.93 | 17.9× |
| qwen3.8-bias-prefill-2048 | 2048×10×2048 | 2 | 128.70 | 2820.12 | 21.9× |

## 3. 分析

- **公共路径保持 unpermute 性能**：没有 `x1/x2/bias` 和 special expert 时，
  kernel 走专门的 common path，只做 gather + scale + FP32 reduce。Qwen3.8
  row-major prefill 8192 为 **252.0 µs**，与之前的 unpermute 实现同级。
- **column-major 开销很小**：mode 0 prefill 8192 为 262.0 µs，仅比
  row-major 慢约 4%，来自每 route 的行号计算差异。
- **drop-pad 3D 与 row-major 同级**：mode 3 prefill 2048 为 58.7 µs，
  与 mode 2 的 59.5 µs 基本一致；3D 输入被 flatten 后按行 gather。
- **residual 只增加一次行读取**：x1/x2 在 reduce 前预加载，decode B256
  从 10.3 µs 升到 14.4 µs，主要是额外的 residual 读和 host 固定开销。
- **bias 路径明显更重**：每 route 都要加载 `bias[expert]`，prefill 2048
  为 128.7 µs，约为 common path 的 2.2×；这是 V2 融合 epilogue 的固有成本，
  不属于 Qwen 默认无 bias 路径。
- **vs torch 小算子**：kernel 加速 17.9-59.9×。torch 参考需要
  `index_select + broadcast + bias gather + scale + view/sum` 多个 kernel，
  decode 也受 host/launch 支配。

### 3.1 vs AscendC（`torch_npu.npu_moe_finalize_routing`）

同场次、同输入、冷 L2，针对 `drop_pad_mode=0`（AscendC 接口支持的布局）
做相同 shape 对比：

| case | 当前 Triton µs | AscendC µs | kernel 比值 | Triton e2e µs | AscendC e2e µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 column-major decode B1 | 3.81 | 3.73 | 1.02× | 55.74 | 24.28 |
| Qwen3.8 column-major decode B256 | 11.09 | 14.30 | 0.78× | 72.42 | 32.37 |
| Qwen3.8 column-major prefill 8192 | 260.38 | 284.02 | 0.92× | 379.74 | 304.17 |
| Qwen3.8 residual+bias decode B256 | 18.19 | 19.09 | 0.95× | 91.55 | 34.38 |

**Kernel 与 AscendC 基本持平或略快**：decode B1 慢 2%（0.08 µs），
B256 快 22%，prefill 8192 快 8%，residual+bias 快 5%。e2e 仍慢 1.25-2.8×，
原因与上一版一致：mojo 公共 API 走 Python 校验 + `torch.library.custom_op`
dispatcher，而 `npu_moe_finalize_routing` 是 C++ op 直连；kernel span 是
公平的计算性能口径。

## 4. 复现

```sh
# Triton，冷 L2，kernel span
ASCEND_RT_VISIBLE_DEVICES=1 pytest tests/performance/functions/test_moe_finalize_routing.py \
  -q --perf-timers profiler --perf-l2-flush \
  --perf-output /tmp/opencode/finalize_a5_l2.json

# torch 基线
ASCEND_RT_VISIBLE_DEVICES=1 pytest tests/performance/functions/test_moe_finalize_routing.py \
  -q --perf-timers profiler,e2e --perf-l2-flush --mojo-implementation torch \
  --perf-output /tmp/opencode/finalize_torch_l2.json
```

## 5. 全性能矩阵：3 个表格（17 cases，含 vLLM-ascend 新增）

> 17 个用例 = 原 11 个 + vLLM-ascend 新增 6 个。B1/B64 的 span 为
> 5.1/6.6 µs（本表口径），保留为 launch-overhead 回归；其余 15 个
> span 均 >10 µs。

工具：`scripts/moe_finalize_routing_perf_report.py`（表 1 / 表 3）、
`--msprof`（表 2）。口径参考 `~/mojo_opset_x` 的
`gmm_swiglu_quant_perf_report.py`：

- **span**：torch_npu profiler NPU kernel 事件时长，冷 L2 单调用中位；
- **e2e**：冷 L2 synchronized wall，包含 Python/custom_op host 路径；
- **alu-eq**：每个 route 的 FP32 multiply+add（`scales=None` 时只有 add，
  bias 额外 add）与输出 cast/residual add；
- **MFU** = alu-eq / span / **11.8272 TALU-eq/s**
  （56 core × 1.65 GHz × 128 FP32 elem/cycle）；
- **GM bytes**：gather 行读 + output 写 + route/scales/expert/bias 读 +
  residual 读；**MBU** = GM bytes / span / **1.495037 TB/s**（实测
  2 GiB clone r+w 锚点）。
- 单位按本算子实际体量使用 **alu-eq M** 与 **GM MiB**；MBU 可能略大于 1，
  因为写回被 L2 吸收且 GM bytes 为逻辑必需量。

### 表 1：e2e / span / 吞吐 / MFU / MBU（全部 17 个性能 shape）

| Case | alu-eq M | GM MiB | e2e µs | span µs | TALU-eq/s | TB/s | MFU | MBU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3.8-decode-b1 | 0.04 | 0.04 | 64.7 | 5.1 | 0.0 | 0.01 | 0.00 | 0.01 |
| qwen3.8-decode-b64 | 2.75 | 2.75 | 126.7 | 6.6 | 0.4 | 0.44 | 0.04 | 0.29 |
| qwen3.8-decode-b256 | 11.01 | 11.02 | 76.4 | 10.8 | 1.0 | 1.07 | 0.09 | 0.72 |
| qwen3.8-prefill-2048 | 88.08 | 88.16 | 117.4 | 59.8 | 1.5 | 1.55 | 0.12 | 1.03 |
| qwen3.8-prefill-8192 | 352.32 | 352.62 | 304.8 | 251.7 | 1.4 | 1.47 | 0.12 | 0.98 |
| qwen3.5-prefill-8192 | 285.21 | 288.50 | 261.6 | 201.6 | 1.4 | 1.50 | 0.12 | 1.00 |
| deepseek-v3-prefill-2048 | 249.56 | 252.12 | 246.3 | 180.2 | 1.4 | 1.47 | 0.12 | 0.98 |
| qwen3.8-column-major-8192 | 352.32 | 352.62 | 321.7 | 261.9 | 1.3 | 1.41 | 0.11 | 0.94 |
| qwen3.8-drop-pad-3d-2048 | 88.08 | 76.73 | 114.1 | 58.0 | 1.5 | 1.39 | 0.13 | 0.93 |
| qwen3.8-residual-b256 | 12.06 | 13.02 | 86.1 | 14.7 | 0.8 | 0.93 | 0.07 | 0.62 |
| qwen3.8-bias-2048 | 130.02 | 168.23 | 264.2 | 124.5 | 1.0 | 1.42 | 0.09 | 0.95 |
| all2all-pure-unpermute-k1-prefill-8192 | 33.55 | 64.03 | 111.4 | 54.3 | 0.6 | 1.24 | 0.05 | 0.83 |
| kimi-k3-mega-moe-top16-prefill-2048 | 242.22 | 238.25 | 261.2 | 199.4 | 1.2 | 1.25 | 0.10 | 0.84 |
| glm5.3-flash-top8-prefill-2048 | 142.61 | 144.09 | 152.6 | 99.0 | 1.4 | 1.53 | 0.12 | 1.02 |
| mixtral-8x7b-top2-prefill-8192 | 167.77 | 192.12 | 198.6 | 114.1 | 1.5 | 1.77 | 0.12 | 1.18 |
| qwen3.8-expert-mask-top8-prefill-8192 | 285.21 | 251.93 | 285.0 | 193.1 | 1.5 | 1.37 | 0.12 | 0.91 |
| deepseek-v4-mix-placement-top8plus1-prefill-2048 | 278.92 | 280.14 | 267.3 | 210.5 | 1.3 | 1.40 | 0.11 | 0.93 |

### 表 2：msprof 流水占用（AIV sub_block 均值）

`vec`=vector ALU，`scalar`=标量控制/地址，`mte2`=GM→UB 读，`mte3`=UB→GM 写。

| Case | dur µs | vec | scalar | mte2 | mte3 |
|---|---:|---:|---:|---:|---:|
| qwen3.8-decode-b1 | 4.6 | 0.02 | 0.95 | 0.20 | 0.05 |
| qwen3.8-decode-b64 | 6.3 | 0.14 | 0.86 | 0.40 | 0.10 |
| qwen3.8-decode-b256 | 9.7 | 0.25 | 0.62 | 0.69 | 0.12 |
| qwen3.8-prefill-2048 | 59.4 | 0.30 | 0.54 | 0.96 | 0.14 |
| qwen3.8-prefill-8192 | 250.7 | 0.27 | 0.52 | 0.99 | 0.13 |
| qwen3.5-prefill-8192 | 202.6 | 0.26 | 0.54 | 0.99 | 0.16 |
| deepseek-v3-prefill-2048 | 181.6 | 0.33 | 0.25 | 0.83 | 0.10 |
| qwen3.8-column-major-8192 | 259.7 | 0.26 | 0.92 | 0.99 | 0.13 |
| qwen3.8-drop-pad-3d-2048 | 58.2 | 0.34 | 0.47 | 0.78 | 0.15 |
| qwen3.8-residual-b256 | 14.1 | 0.65 | 0.69 | 0.66 | 0.09 |
| qwen3.8-bias-2048 | 126.3 | 0.58 | 0.95 | 0.85 | 0.07 |
| all2all-pure-unpermute-k1-prefill-8192 | 52.5 | 0.00 | 0.21 | 0.94 | 0.63 |
| kimi-k3-mega-moe-top16-prefill-2048 | 199.5 | 0.36 | 0.24 | 0.71 | 0.04 |
| glm5.3-flash-top8-prefill-2048 | 96.4 | 0.24 | 0.26 | 0.77 | 0.09 |
| mixtral-8x7b-top2-prefill-8192 | 112.0 | 0.24 | 0.28 | 0.94 | 0.32 |
| qwen3.8-expert-mask-top8-prefill-8192 | 194.4 | 0.30 | 0.45 | 0.82 | 0.17 |
| deepseek-v4-mix-placement-top8plus1-prefill-2048 | 207.8 | 0.34 | 0.25 | 0.81 | 0.08 |

读法：

- prefill 大档 **MTE2 0.71-0.99**，仍是 GM 读带宽瓶颈；vec 只有
  0.24-0.36，当前不是 ALU 受限。
- All2All 纯 unpermute K=1 是 **vec 0.00 / MTE3 0.63 / MTE2 0.94**：
  没有 scales 乘法，退化为纯 gather+copy，写回占比明显高于其它档。
- decode B1 是 **scalar 0.95 / MTE2 0.20**，launch/地址走查主导；B256
  后 mte2 升至 0.69，进入带宽爬坡。
- column-major 的 scalar 0.92 明显高于 row-major（0.27），对应每 route
  多一次 `k*R + row` 行号计算；kernel 只慢约 4%，仍是带宽主导。
- residual 档 vec 0.65、scalar 0.69；bias 档 vec 0.58、scalar 0.95，
  bias 行地址/读取是新的 scalar 侧成本。
- Kimi Top-16 / Mixtral Top-2 / GLM Top-8 / shared-route 档均为
  MTE2 0.71-0.94 的带宽形态；expert-mask 档 scalar 0.45，来自 `-1`
  route 掩码与零权重处理。

### 表 3：vs AscendC `torch_npu.npu_moe_finalize_routing`

AscendC 接口只接受 `drop_pad_mode=0`，因此所有可比的 row-major 性能 shape
都在**等价 mode0 输入**上重新构造后对比。两类无法等价构造的用例标 N/A：
drop-pad 3D，以及 mode 2 的 `-1` expert-mask route（AscendC mode0 不支持）。

| Case | Triton µs | AscendC µs | Triton/AscendC |
|---|---:|---:|---:|
| qwen3.8-decode-b1 | 5.0 | 4.5 | 1.12× |
| qwen3.8-decode-b64 | 8.8 | 8.9 | 0.99× |
| qwen3.8-decode-b256 | 12.3 | 13.7 | 0.90× |
| qwen3.8-prefill-2048 | 66.3 | 77.3 | 0.86× |
| qwen3.8-prefill-8192 | 261.4 | 283.7 | 0.92× |
| qwen3.5-prefill-8192 | 210.9 | 235.1 | 0.90× |
| deepseek-v3-prefill-2048 | 181.4 | 201.9 | 0.90× |
| qwen3.8-column-major-8192 | 266.8 | 295.5 | 0.90× |
| qwen3.8-drop-pad-3d-2048 | — | — | N/A（3D drop-pad） |
| qwen3.8-residual-b256 | 16.6 | 14.9 | 1.11× |
| qwen3.8-bias-2048 | 98.2 | 94.5 | 1.04× |
| all2all-pure-unpermute-k1-prefill-8192 | 55.4 | 36.3 | 1.53× |
| kimi-k3-mega-moe-top16-prefill-2048 | 201.7 | 248.1 | 0.81× |
| glm5.3-flash-top8-prefill-2048 | 107.0 | 103.8 | 1.03× |
| mixtral-8x7b-top2-prefill-8192 | 113.7 | 129.8 | 0.88× |
| qwen3.8-expert-mask-top8-prefill-8192 | — | — | N/A（mode0 不支持 -1） |
| deepseek-v4-mix-placement-top8plus1-prefill-2048 | 210.1 | 216.2 | 0.97× |

读法：15 个可比的数值档中，14 个在 **0.81-1.12×**；Kimi Top-16 最快
（0.81×），Mixtral Top-2 0.88×，GLM 1.03×，shared-route 0.97×。
唯一明显落后的是 All2All 纯 unpermute K=1：55.4 vs 36.3 µs（1.53×），
因为无 scales 的 common kernel 仍走 route 循环/地址走查，而 AscendC
在该档接近纯 copy；这是后续可专门优化的方向。e2e 仍受 mojo public API
的 Python/custom-op dispatch 固定成本影响（见 §3.1）。

## 6. vLLM-ascend 新增场景映射

完整替换判断与新精度用例见 `moe_finalize_routing_vllm_scenarios.md`；
性能数据已并入 §5 三表。

| Case | R,K,H | 对应 vLLM 场景 |
| --- | --- | --- |
| `all2all-pure-unpermute-k1-prefill-8192` | 8192,1,2048 | All2AllV `_combine_preprocess`（无 probs） |
| `kimi-k3-mega-moe-top16-prefill-2048` | 2048,16,3584 | MegaMoe / Kimi-K3 |
| `glm5.3-flash-top8-prefill-2048` | 2048,8,4096 | GLM-5.3-Flash |
| `mixtral-8x7b-top2-prefill-8192` | 8192,2,4096 | Mixtral-8x7B |
| `qwen3.8-expert-mask-top8-prefill-8192` | 8192,8,2048 | AllGather + EP `expert_map` |
| `deepseek-v4-mix-placement-top8plus1-prefill-2048` | 2048,9,7168 | DeepSeek-V4 shared route |

## 7. MBU / ALU-eq 复核明细

MBU 复核公式（与表 1 同口径）：

```text
MBU = GM total bytes / (span_us * 1e-6) / 1.495037e12
```

- `GM total` 只计逻辑必需量：有效 route 的 `expanded_x` 读、输出写、
  route 读、scales 读（`scales=None` 时为 0）、bias/expert 读、residual 读。
- `scales` 字节数按真实 dtype 计算：FP32=4 B，BF16=2 B。
- `-1` route 不读 `expanded_x`/bias，因此 `valid` 为去掉丢弃槽后的行数。

### 7.1 每 case 数据量（字节）

| Case | valid | expanded B | output B | route B | scales B | expert B | bias B | residual B | GM total B | GM MiB | span µs | MBU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3.8-decode-b1 | 10 | 40960 | 4096 | 40 | 40 | 0 | 0 | 0 | 45136 | 0.0430 | 5.1 | 0.006 |
| qwen3.8-decode-b64 | 640 | 2621440 | 262144 | 2560 | 2560 | 0 | 0 | 0 | 2888704 | 2.7549 | 6.6 | 0.293 |
| qwen3.8-decode-b256 | 2560 | 10485760 | 1048576 | 10240 | 10240 | 0 | 0 | 0 | 11554816 | 11.0195 | 10.8 | 0.716 |
| qwen3.8-prefill-2048 | 20480 | 83886080 | 8388608 | 81920 | 81920 | 0 | 0 | 0 | 92438528 | 88.1562 | 59.8 | 1.034 |
| qwen3.8-prefill-8192 | 81920 | 335544320 | 33554432 | 327680 | 327680 | 0 | 0 | 0 | 369754112 | 352.6250 | 251.7 | 0.983 |
| qwen3.5-prefill-8192 | 65536 | 268435456 | 33554432 | 262144 | 262144 | 0 | 0 | 0 | 302514176 | 288.5000 | 201.6 | 1.004 |
| deepseek-v3-prefill-2048 | 16384 | 234881024 | 29360128 | 65536 | 65536 | 0 | 0 | 0 | 264372224 | 252.1250 | 180.2 | 0.981 |
| qwen3.8-column-major-8192 | 81920 | 335544320 | 33554432 | 327680 | 327680 | 0 | 0 | 0 | 369754112 | 352.6250 | 261.9 | 0.944 |
| qwen3.8-drop-pad-3d-2048 | 17554 | 71901184 | 8388608 | 81920 | 81920 | 0 | 0 | 0 | 80453632 | 76.7266 | 58.0 | 0.928 |
| qwen3.8-residual-b256 | 2560 | 10485760 | 1048576 | 10240 | 10240 | 0 | 0 | 2097152 | 13651968 | 13.0195 | 14.7 | 0.621 |
| qwen3.8-bias-2048 | 20480 | 83886080 | 8388608 | 81920 | 81920 | 81920 | 83886080 | 0 | 176406528 | 168.2344 | 124.5 | 0.948 |
| all2all-pure-unpermute-k1-prefill-8192 | 8192 | 33554432 | 33554432 | 32768 | 0 | 0 | 0 | 0 | 67141632 | 64.0312 | 54.3 | 0.827 |
| kimi-k3-mega-moe-top16-prefill-2048 | 32768 | 234881024 | 14680064 | 131072 | 131072 | 0 | 0 | 0 | 249823232 | 238.2500 | 199.4 | 0.838 |
| glm5.3-flash-top8-prefill-2048 | 16384 | 134217728 | 16777216 | 65536 | 32768 | 0 | 0 | 0 | 151093248 | 144.0938 | 99.0 | 1.021 |
| mixtral-8x7b-top2-prefill-8192 | 16384 | 134217728 | 67108864 | 65536 | 65536 | 0 | 0 | 0 | 201457664 | 192.1250 | 114.1 | 1.181 |
| qwen3.8-expert-mask-top8-prefill-8192 | 56173 | 230084608 | 33554432 | 262144 | 262144 | 0 | 0 | 0 | 264163328 | 251.9258 | 193.1 | 0.915 |
| deepseek-v4-mix-placement-top8plus1-prefill-2048 | 18432 | 264241152 | 29360128 | 73728 | 73728 | 0 | 0 | 0 | 293748736 | 280.1406 | 210.5 | 0.933 |

### 7.2 每 case ALU-eq（M 量级）

| Case | alu-eq count | alu-eq M | span µs | TALU-eq/s | MFU |
|---|---:|---:|---:|---:|---:|
| qwen3.8-decode-b1 | 43008 | 0.043008 | 5.1 | 0.008 | 0.001 |
| qwen3.8-decode-b64 | 2752512 | 2.752512 | 6.6 | 0.417 | 0.035 |
| qwen3.8-decode-b256 | 11010048 | 11.010048 | 10.8 | 1.019 | 0.086 |
| qwen3.8-prefill-2048 | 88080384 | 88.080384 | 59.8 | 1.473 | 0.125 |
| qwen3.8-prefill-8192 | 352321536 | 352.321536 | 251.7 | 1.400 | 0.118 |
| qwen3.5-prefill-8192 | 285212672 | 285.212672 | 201.6 | 1.415 | 0.120 |
| deepseek-v3-prefill-2048 | 249561088 | 249.561088 | 180.2 | 1.385 | 0.117 |
| qwen3.8-column-major-8192 | 352321536 | 352.321536 | 261.9 | 1.345 | 0.114 |
| qwen3.8-drop-pad-3d-2048 | 88080384 | 88.080384 | 58.0 | 1.519 | 0.128 |
| qwen3.8-residual-b256 | 12058624 | 12.058624 | 14.7 | 0.820 | 0.069 |
| qwen3.8-bias-2048 | 130023424 | 130.023424 | 124.5 | 1.044 | 0.088 |
| all2all-pure-unpermute-k1-prefill-8192 | 33554432 | 33.554432 | 54.3 | 0.618 | 0.052 |
| kimi-k3-mega-moe-top16-prefill-2048 | 242221056 | 242.221056 | 199.4 | 1.215 | 0.103 |
| glm5.3-flash-top8-prefill-2048 | 142606336 | 142.606336 | 99.0 | 1.440 | 0.122 |
| mixtral-8x7b-top2-prefill-8192 | 167772160 | 167.772160 | 114.1 | 1.470 | 0.124 |
| qwen3.8-expert-mask-top8-prefill-8192 | 285212672 | 285.212672 | 193.1 | 1.477 | 0.125 |
| deepseek-v4-mix-placement-top8plus1-prefill-2048 | 278921216 | 278.921216 | 210.5 | 1.325 | 0.112 |
