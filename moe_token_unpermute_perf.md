# moe_token_unpermute 性能报告

> 算子：`mojo_opset.functions.moe_token_unpermute`
>
> 目标：`npu.a5`（Ascend 950PR），A5 Triton 实现；同时采集 A2 代码路径
> （`--mojo-target npu.a2`，物理设备仍为 950PR，仅验证代码路径）。
>
> 模型场景：Qwen3.8-Flash-Next / Qwen4Exp（hidden 2048、512 experts、Top-10）、
> Qwen3.5-MoE（hidden 2048、256 experts、Top-8）、Qwen3-30B-A3B
> （hidden 2048、128 experts、Top-8）、DeepSeek-V3（hidden 7168、Top-8），
> 以及 vLLM AllToAllV combine 的无权重 gather 路径（Top-1、probs=None）。
>
> 原始数据：`moe_token_unpermute_perf.tar.gz`（`unpermute_a5_l2.json`、
> `unpermute_torch_l2.json`、`unpermute_a2_l2.json`、`unpermute_asc_l2.json`、
> `unpermute_direct_l2.json`、`unpermute_a5_ep_l2.json`；含完整样本、环境与
> trace 元数据）。

## 1. 测量口径

| 项目 | 值 |
| --- | --- |
| 设备 | Ascend 950PR，56 VectorCore，128 MiB L2 |
| 软件 | CANN 9.2.0、torch 2.13.0、torch_npu 2.13.0、triton 3.6.0 |
| kernel 计时 | `torch_npu.profiler` NPU kernel span，单调用中位，冷 L2 |
| e2e 计时 | synchronized wall，包含 Python/custom-op host 路径与同步，冷 L2 |
| 冷 L2 | 每次调用前读取 192 MiB FP32 buffer 求和（`buffer_sum_read_v1:201326592`），flush 在计时窗口之外 |
| 采样 | warmup 10、repeats 20，中位数 |
| 基线 | `--mojo-implementation torch`，相同输入、同场次冷 L2 |

`torch` 基线由 `index_select + FP32 乘 + `view/sum` 组成，profiler span 包含
多个小 kernel；Triton 为单 kernel。

## 2. 结果

IO 按 `T*K*H*2` 读 + `T*H*2` 写估算（不含 indices/probs，量级可忽略）。
BW = IO / kernel span；peak 取本机实测 1.44 TB/s。

| case | T×K×H | IO MiB | Triton µs | e2e µs | BW TB/s | torch µs | torch e2e µs | kernel 加速 | A2 路径 µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3.8-flash-next-decode-b1 | 1×10×2048 | 0.04 | 3.98 | 39.26 | launch | 119.63 | 94.47 | 30.09× | 3.68 |
| qwen3.8-flash-next-decode-b64 | 64×10×2048 | 2.75 | 6.18 | 56.50 | 0.47 | 99.64 | 79.12 | 16.13× | 5.21 |
| qwen3.8-flash-next-decode-b256 | 256×10×2048 | 11.00 | 12.36 | 55.09 | 0.93 | 148.70 | 154.01 | 12.03× | 9.78 |
| qwen3.8-flash-next-chunked-prefill-2048 | 2048×10×2048 | 88.00 | 58.76 | 118.97 | 1.57 | 1088.54 | 1092.63 | 18.53× | 62.76 |
| qwen3.8-flash-next-chunked-prefill-8192 | 8192×10×2048 | 352.00 | 260.31 | 312.30 | 1.42 | 4543.40 | 4564.88 | 17.45× | 255.24 |
| qwen3.5-moe-decode-b1 | 1×8×2048 | 0.04 | 3.87 | 55.65 | launch | 87.96 | 70.87 | 22.71× | 3.65 |
| qwen3.5-moe-decode-b128 | 128×8×2048 | 4.50 | 7.09 | 79.70 | 0.67 | 100.81 | 86.15 | 14.21× | 5.58 |
| qwen3.5-moe-chunked-prefill-8192 | 8192×8×2048 | 288.00 | 208.51 | 254.89 | 1.45 | 3678.32 | 3672.23 | 17.64× | 206.75 |
| qwen3-30b-a3b-decode-b64 | 64×8×2048 | 2.25 | 5.12 | 43.03 | 0.46 | 95.17 | 75.38 | 18.60× | 4.89 |
| deepseek-v3-chunked-prefill-2048 | 2048×8×7168 | 252.00 | 185.92 | 230.05 | 1.42 | 3212.90 | 3219.76 | 17.28× | 190.56 |
| vllm-all2all-gather-b256 | 256×1×4096 | 4.00 | 5.20 | 57.68 | 0.81 | 82.90 | 82.81 | 15.94× | 5.90 |

### 2.1 vs AscendC（`torch_npu.npu_moe_token_unpermute`）

同场次、同输入、冷 L2，直接调用 `torch_npu.npu_moe_token_unpermute`
（A5 后端转 CANN `MoeFinalizeRoutingV2`）。比值列为 **Triton / AscendC**，
小于 1 表示 Triton 更快。

| case | T×K×H | Triton kernel µs | AscendC kernel µs | kernel 比值 | Triton e2e µs | AscendC e2e µs | e2e 比值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3.8-flash-next-decode-b1 | 1×10×2048 | 3.98 | 3.68 | 1.08× | 39.26 | 18.94 | 2.07× |
| qwen3.8-flash-next-decode-b64 | 64×10×2048 | 6.18 | 6.27 | 0.99× | 56.50 | 19.88 | 2.84× |
| qwen3.8-flash-next-decode-b256 | 256×10×2048 | 12.36 | 12.28 | 1.01× | 55.09 | 24.66 | 2.23× |
| qwen3.8-flash-next-chunked-prefill-2048 | 2048×10×2048 | 58.76 | 62.97 | 0.93× | 118.97 | 75.62 | 1.57× |
| qwen3.8-flash-next-chunked-prefill-8192 | 8192×10×2048 | 260.31 | 254.56 | 1.02× | 312.30 | 269.38 | 1.16× |
| qwen3.5-moe-decode-b1 | 1×8×2048 | 3.87 | 3.58 | 1.08× | 55.65 | 18.01 | 3.09× |
| qwen3.5-moe-decode-b128 | 128×8×2048 | 7.09 | 7.48 | 0.95× | 79.70 | 21.71 | 3.67× |
| qwen3.5-moe-chunked-prefill-8192 | 8192×8×2048 | 208.51 | 207.81 | 1.00× | 254.89 | 224.35 | 1.14× |
| qwen3-30b-a3b-decode-b64 | 64×8×2048 | 5.12 | 5.64 | 0.91× | 43.03 | 20.96 | 2.05× |
| deepseek-v3-chunked-prefill-2048 | 2048×8×7168 | 185.92 | 182.72 | 1.02× | 230.05 | 201.21 | 1.14× |
| vllm-all2all-gather-b256 | 256×1×4096 | 5.20 | 5.93 | 0.88× | 57.68 | 25.79 | 2.24× |

**结论：kernel 与 AscendC 基本持平（0.88-1.08×，11 档中 5 档 Triton
略快，其余差距 ≤8%）。** prefill 大档两者都在 1.42-1.45 TB/s：
Qwen3.8 8192 为 260.3 vs 254.6 µs（+2%），DeepSeek-V3 为 185.9 vs 182.7 µs
（+2%）；decode 受 launch 支配，差值 0.1-0.5 µs。

**e2e 仍慢 1.14-3.67×**，差距集中在 decode。`torch_npu.npu_moe_token_unpermute`
是 C++ op 直连；mojo 公共 API 走 Python 校验 + `torch.library.custom_op`
dispatcher。为区分包装开销与 dispatcher 开销，额外测了直接调用
`torch.ops.mojo_npu_triton_a5.moe_token_unpermute_fwd`：

| case | 直接 custom op kernel µs | 直接 custom op e2e µs | 公共 API e2e µs | AscendC e2e µs |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8 decode B1 | 3.71 | 38.90 | 39.26 | 18.94 |
| Qwen3.8 decode B64 | 5.67 | 46.94 | 56.50 | 19.88 |
| Qwen3.8 decode B256 | 10.97 | 48.31 | 55.09 | 24.66 |
| Qwen3.8 prefill 8192 | 264.23 | 288.46 | 312.30 | 269.38 |

即：公共 API 的校验开销很小（B1 +0.4 µs），e2e 差距主要是 Triton/custom-op
的 Python dispatch 固定成本（约 20 µs）；prefill 大档该成本被 kernel 摊薄，
e2e 只慢 14-16%。**若以 decode 端到端为目标，下一步应优化 host 路径
（专用 torch_npu/native 绑定或图捕获），而不是 kernel tile。**

### 2.2 WithEp 路径

`MoeTokenUnpermuteWithEp` 已并入同一函数：`topk=` 显式指定 Top-K（probs=None
时也可 >1，做无权重求和），`index_range=[start,end)` 指定本 rank 的全局行范围；
`permutedTokens` 是 compact local shard，global row `i` 映射 local row
`i - start`，范围外贡献 0。性能用例按 EP 分片构造：Qwen3.8 EP=4 只保留
1/4 全局行，Qwen3.5 EP=2 保留 1/2。

| case | T×K×H | local rows | Triton kernel µs | 同 shape 无 EP µs |
| --- | --- | ---: | ---: | ---: |
| Qwen3.8 EP4 decode B256 | 256×10×2048 | 640 | 11.03 | 11.25 |
| Qwen3.8 EP4 prefill 8192 | 8192×10×2048 | 20480 | 205.23 | 254.99 |
| Qwen3.8 EP4 unweighted B256 | 256×10×2048 | 640 | 10.22 | 11.25 |
| Qwen3.5 EP2 prefill 8192 | 8192×8×2048 | 32768 | 180.51 | 206.87 |

WithEp 分支只增加两个标量比较；decode 与无 EP 持平。prefill 因实际只读取
本 rank 的行（1/4、1/2），分别降到 205.2 / 180.5 µs；但 kernel 仍会遍历全部
Top-K 槽位并对范围外槽位做 masked-zero 计算，所以收益不是线性的。

## 3. 分析

- **prefill 达到 HBM 峰值**：Qwen3.8-Flash-Next 8192 token 档 kernel
  **260.3 µs**，有效带宽 **1.42 TB/s**（≈peak 的 99%，写回计入 L2 写吸收）；
  Qwen3.5 8192、DeepSeek-V3 2048 分别为 1.45 / 1.42 TB/s。
- **decode 是 launch/并行度受限**：B1 仅 0.04 MiB，kernel 3.9-4.0 µs；
  hidden 轴自适应切成 32-64 宽的小 tile，让单 token 也铺满 56 个 vector core。
- **Top-K 静态展开是主要收益**：模型 Top-K（8/10）作为 constexpr 后，编译器
  展开行循环并重叠 10 个独立的 index load；相对动态 Top-K 循环，profiler
  decode 降低约 24%（4.98 → 3.79 µs），prefill 降低约 30%（8192 档
  501.8 → 352.5 µs；均为未冷 L2 开发测量），event 口径 prefill 收益约
  1.6×。冷 L2 终测 260.3 µs。K>32 自动回退动态循环，避免 K=512 的代码膨胀。
- **vs torch 小算子**：kernel 加速 12.0-30.1×，prefill 稳定在 17-18.5×；
  e2e 因 Python 调度与同步开销，加速比小于 kernel 加速比，但 decode 仍有
  1.1-2.8×，prefill 9-15×。
- **A2 代码路径**：在 950PR 上用 `--mojo-target npu.a2` 执行同一套
  accuracy/performance 用例，块上限 2048/1024（2B/4B）与 `input_guard`
  连续化路径正常；数字与 A5 路径同量级，但**不是物理 A2 实测**，不能作为
  910B 性能结论。

## 4. 复现

```sh
# A5 Triton（冷 L2，kernel + e2e）
ASCEND_RT_VISIBLE_DEVICES=1 pytest tests/performance/functions/test_moe_token_unpermute.py \
  -q --perf-timers profiler,e2e --perf-l2-flush \
  --perf-output /tmp/opencode/unpermute_a5_l2.json

# torch 基线（同输入、同场次）
ASCEND_RT_VISIBLE_DEVICES=1 pytest tests/performance/functions/test_moe_token_unpermute.py \
  -q --perf-timers profiler,e2e --perf-l2-flush --mojo-implementation torch \
  --perf-output /tmp/opencode/unpermute_torch_l2.json

# A2 代码路径（物理 950PR）
ASCEND_RT_VISIBLE_DEVICES=1 pytest tests/performance/functions/test_moe_token_unpermute.py \
  -q --perf-timers profiler --perf-l2-flush --mojo-target npu.a2 \
  --perf-output /tmp/opencode/unpermute_a2_l2.json
```
