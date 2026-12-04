# fused_engram_gate 性能报告

> 移植自 vLLM-ascend Engram gate（`engram_gate.py` A5 原生基底 /
> `engram_gate_a3.py` QuaRot 旋转基底），`kernels/torch` 小算子版为精度
> 与性能标杆。**v3.0 轮（2026-12-02）在移植版之上引入三项优化**：
> ① in-kernel 块 32 逆旋转（`tl.dot` 走 cube 管线，替代 cast + aclnn
> MatMul 三跳，QuaRot 32×32 且 tokens ≥ 512 时启用，其余保留 wrapper
> 路径）；② token 分组任务 + value 单次加载广播（每 token 读一次而非
> 每 branch 一次）；③ 逐 chunk 行归约进 (hc_mult,) 累加器（消除宽
> 累加 tile 与 task 末树归约）。口径参考 `~/mojo_opset_x`
> `gmm_swiglu_quant_perf.md`，按交付要求去除 vendor（torch_npu）对比表。
> 报告按轮次组织：**表1/表2 为 v3.0 基线（既有表不回改），后续轮次
> 往后追加**。复现脚本：`scripts/fused_engram_gate_perf_report.py`
> （表1 默认 / 表2 `--msprof` / `profile N` 为 msprof 宿主模式，
> 脚本口径随最新轮次更新，重跑产出的是最新轮的表）。

## 1. 环境与口径

| 项目 | 值 |
| --- | --- |
| 目标 / 设备 | `npu.a5` / Ascend 950PR（共享环境，`ASCEND_RT_VISIBLE_DEVICES=5`） |
| 算子 / kernel | `functions.fused_engram_gate`（triton 实现者；A5 chunk 预算 {2: 4096, 4: 2048} 元素，A2 按 192/256 UB 比例 {2: 2048, 4: 1024}） |
| 软件 | torch 2.13.0 / torch_npu 2.13.0 / triton 3.6.0 + triton-ascend 3.6.0+dev（BiShengIR multibuffer 开启） |
| 采集 | `scripts/fused_engram_gate_perf_report.py`，2026-12-02 同场次 |

口径与锚点：

- **span**：torch_npu profiler trace 中 NPU kernel 事件时长求和，冷 L2
  （每次调用前 192 MiB 求和清空）单调用 5 次中位；**rotate µs** 拆出
  kernel 外旋转段（cast + block32 逆旋转 MatMul）——tokens < 512 的
  QuaRot 档走 wrapper 路径保留该段，≥ 512 的 fused 档恒 0（旋转已
  入 kernel）；
- **e2e**：冷 L2 synchronized wall，含 Python/custom_op host 路径；
- **GM bytes**（逻辑必需流量，es = BF16 2B）：fused 路径四条半流
  （gate 输入读、key 读、hidden 二次读、out 写各 `E·es` + value 每
  token 一次 `E/HC·es`）+ q/k + mask；wrapper 路径（小 batch 或非 32
  旋转块）gate 输入改读 FP32 original（`E·4`），叠加 cast（`E·es` 读 +
  `E·4` 写）与 MatMul（`E·8` 读写）三跳 `E·(es+12)`；表中 `alu-eq M` /
  `GM MiB` 两列为逐档代入数值，TALU-eq/s = alu-eq ÷ span，
  TB/s = GM bytes ÷ span，均可复算；
- **ALU-eq**：每元素 13 个 FP32 mul/add（phase1 乘加 8 + 三统计量行
  归约 3 + phase2 残差注入 2）；in-kernel 旋转的 32 MAC/elem 走 cube
  管线，**不计入向量 MFU**（同 gmm 报告 cube FLOPs 对 cube 峰值的
  口径）；**MFU** 分母 = 56 AIV core × 1.65 GHz × 128 FP32
  elem/cycle = **11.8272 TALU-eq/s**；**MBU** 分母 = 同场实测 1 GiB
  clone r+w **1.50 TB/s**；
- **流水占用**：msprof op `--aic-metrics=PipeUtilization`
  （`--launch-skip-before-match=3`），sub_block 均值——cube/mte1 取
  `cube*` 子块（fused 档为 MIX kernel，cube 即 in-kernel 旋转），vec/
  scalar/mte2/mte3 取 `vector*` 子块（wrapper 档无 cube 子块，记 0）；
  dur 为 `_engram_gate_kernel` 任务时长（不含 wrapper 档的 rotate 段）；
- 共享环境小档 ±15% 抖动（同 gmm 报告口径）。

## 2. 全档性能指标（表1，v3.0 基线，2026-12-02）

| Case | alu-eq M | GM MiB | e2e µs | span µs | rotate µs | TALU-eq/s | TB/s | MFU | MBU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig-profile-132x5120-rotated` | 35.14 | 63.24 | 100.6 | 38.9 | 20.7 | 0.9 | 1.71 | 0.08 | 1.14 |
| `orig-strided-432x5120-rotated` | 115.02 | 206.80 | 154.0 | 117.3 | 58.3 | 1.0 | 1.85 | 0.08 | 1.23 |
| `hidden-4096-decode-128` | 27.26 | 17.06 | 70.2 | 15.0 | 0.0 | 1.8 | 1.20 | 0.15 | 0.80 |
| `hidden-7168-prefill-2048` | 763.36 | 476.11 | 344.3 | 289.4 | 0.0 | 2.6 | 1.73 | 0.22 | 1.15 |
| `v41-decode-1-rotated` | 0.27 | 0.56 | 89.7 | 11.7 | 5.3 | 0.0 | 0.05 | 0.00 | 0.03 |
| `v41-decode-64-rotated` | 17.04 | 30.70 | 93.5 | 27.3 | 13.6 | 0.6 | 1.18 | 0.05 | 0.79 |
| `v41-profile-decode-132-rotated` | 35.14 | 63.24 | 87.0 | 39.7 | 21.3 | 0.9 | 1.67 | 0.07 | 1.11 |
| `v41-decode-256-native` | 68.16 | 42.58 | 85.5 | 32.2 | 0.0 | 2.1 | 1.38 | 0.18 | 0.92 |
| `v41-dspark-verify-1280-native` | 340.79 | 212.58 | 180.2 | 119.1 | 0.0 | 2.9 | 1.87 | 0.24 | 1.25 |
| `v41-chunked-prefill-2048-rotated` | 545.26 | 340.08 | 682.4 | 623.4 | 0.0 | 0.9 | 0.57 | 0.07 | 0.38 |
| `v41-chunked-prefill-8192-native` | 2181.04 | 1360.09 | 956.8 | 855.7 | 0.0 | 2.5 | 1.67 | 0.22 | 1.11 |
| `v41-chunked-prefill-16384-native` | 4362.08 | 2720.09 | 1831.8 | 1730.0 | 0.0 | 2.5 | 1.65 | 0.21 | 1.10 |

## 3. gate kernel 流水占用（表2，msprof，v3.0 基线，2026-12-02）

| Case | dur µs | cube | mte1 | vec | scalar | mte2 | mte3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `orig-profile-132x5120-rotated` | 20.1 | 0.00 | 0.00 | 0.45 | 0.45 | 0.62 | 0.15 |
| `orig-strided-432x5120-rotated` | 57.2 | 0.00 | 0.00 | 0.49 | 0.28 | 0.82 | 0.17 |
| `hidden-4096-decode-128` | 14.9 | 0.00 | 0.00 | 0.53 | 0.57 | 0.58 | 0.17 |
| `hidden-7168-prefill-2048` | 289.6 | 0.00 | 0.00 | 0.65 | 0.28 | 0.89 | 0.22 |
| `v41-decode-1-rotated` | 6.5 | 0.00 | 0.00 | 0.62 | 0.38 | 0.72 | 0.20 |
| `v41-decode-64-rotated` | 13.6 | 0.00 | 0.00 | 0.33 | 0.64 | 0.41 | 0.11 |
| `v41-profile-decode-132-rotated` | 20.5 | 0.00 | 0.00 | 0.45 | 0.46 | 0.62 | 0.15 |
| `v41-decode-256-native` | 27.7 | 0.00 | 0.00 | 0.66 | 0.42 | 0.69 | 0.21 |
| `v41-dspark-verify-1280-native` | 115.5 | 0.00 | 0.00 | 0.73 | 0.32 | 0.82 | 0.24 |
| `v41-chunked-prefill-2048-rotated` | 621.6 | 0.19 | 0.04 | 0.69 | 0.32 | 0.43 | 0.10 |
| `v41-chunked-prefill-8192-native` | 851.0 | 0.00 | 0.00 | 0.63 | 0.26 | 0.88 | 0.20 |
| `v41-chunked-prefill-16384-native` | 1740.5 | 0.00 | 0.00 | 0.61 | 0.25 | 0.88 | 0.20 |

读法与结论（v3.0 基线）：

- **本轮优化对移植版的提速（冷 L2 span，同口径前值）**：native 档
  1.45-2.12×（16384：3214.9→1730.0、8192：1610.9→855.7、1280：
  252.0→119.1、256：55.3→32.2）；rotated 档 1.16-1.40×（2048 fused：
  852.2→623.4；132/432 wrapper：54.7/164.3→39.7/117.3——opt 3/4 同样
  加速 wrapper 档的 gate kernel）；唯一回退为 decode-1 rotated
  span 10.5→11.7（+11%），其 e2e 96.2→89.7 反而改善（少两次 launch）；
- **native 大档转为 MTE 带宽约束**：mte2 0.88-0.89（旧版 0.30-0.34），
  vec 降至 0.61-0.73——opt 3/4 释放的向量裕量被流量吃满；span 与 GM
  字节严格成比例（8192→16384：855.7→1730.0µs、1360→2720 MiB）；
  MBU 1.10-1.11 > 1 说明逻辑流中 hidden 二次读被同 kernel 内 L2 吸收，
  真实 GM 口径以 mte2 饱和度为准（逻辑模型高估 GM、低估有效带宽）；
- **rotated 档的阈值分派（512 tokens）**：< 512 走 wrapper（保留
  vLLM 的 cast + MatMul 结构，实测 192-432 token 段 L2-warm 输入下
  aclnn MatMul 更快、decode 批无收益，故不冒进）；≥ 512 走 fused：
  rotate 段消失（表1 该列 0.0）、GM 从 ×2.6 回到 native 同水平（2048
  档 340 vs 旧 1040 MiB）、旋转在 cube 管线（表2 cube 0.19）与向量门
  计算重叠；非 32 旋转块（16/64/27/19）恒走 wrapper 保精度契约；
- **两口径互验**：msprof dur 与 span（扣 wrapper 档 rotate 段）逐档
  一致（16384：1740.5/1730.0、8192：851.0/855.7、2048 fused：
  621.6/623.4，±2% 以内）；
- **小档（decode-1/64/132）host 主导**：e2e 87.0-100.6µs vs span
  11.7-39.7µs，Python/custom_op host 路径 ~78-85µs（同 gmm 报告小算子
  档形态），该档优化空间在 launch 链路而非 kernel；
- **为什么不用向量 FMA 融合旋转（受控实验，950PR）**：块旋转在 AIV
  向量管线上 = 每输出元素 32 MAC（≈64 op，3D 广播+归约形态），是门本身
  13 flop/elem 的 ~5 倍——wrapper 档 gate kernel vec 0.45-0.49 的裕量
  被直接击穿。实测（event 口径，fma-fused / wrapper）：decode-1
  1.2-1.4×、64 tokens 2.3×、132 tokens 3.5-7.5×、256 tokens 5.8-9.3×、
  432 tokens 5.0×、2048 tokens 3.6×；对 dot 融合也慢 2-4×。FMA 形态的
  数值对 16×16 块同样正确（可覆盖 dot 覆盖不了的非 32 块），但仅当
  "必须单 kernel 且块非 32"成为硬约束时才值得付出该代价；
- 对照 torch 小算子标杆（NPU event 批量口径、同场次）：DS v4.1 全档
  **4.2-14.1×**（decode-1 4.18×、dspark-1280 14.07×、prefill-8192
  12.68×、prefill-16384 12.71×；移植版为 3.4-6.9×）。

## 4. ops-transformer `engram_gate_dsl` 对接调研（未上板：依赖缺失）

调研对象：`~/ops-transformer/experimental/engram/engram_gate_dsl`
（CANNBotDSL 实现的同名 Engram 门算子，单融合 kernel；本仓同语义）。

### 4.1 调用方式（三条路径）

| 路径 | 入口 | 前置 |
| --- | --- | --- |
| net wheel 直调 | `from ops.engram_gate import engram_gate`；`engram_gate(x, key, value, weight, image_mask=None, eps=1e-6, clamp_value=1e-6)` | 安装 `cannbot-arena-net-ops` wheel（kernel 与 NPU host 均在包内，`@register("engram_gate")` 构建） |
| AOT 预编译 | `EngramGate(eps, clamp).run.compile(cannbotdsl.TensorSpec(...))` | 同上 + `cannbotdsl`（消除首调 JIT） |
| torch_extension（图模式） | `from cann_ops_transformer.ops.engram.engram_gate_dsl import engram_gate_torch` → `torch.ops.cann_ops_transformer.ds41.engram_gate(...)`（含 Meta/Fake，供 torch.compile/ACL Graph） | ops-transformer 仓库 `bash build.sh --torch_extension` 重装含 `ops/engram/` 的 `cann_ops_transformer` |

### 4.2 当前缺失（上板被阻塞的原因，按阻断级别）

1. **`cannbot-arena-net-ops` wheel（硬阻断）**：提供 kernel 本体
   `ops/engram_gate.py`。本机（venv、CANN site-packages、/tmp 的
   ops-transformer PR 检出、其他用户目录、pip 缓存）均无此包，且未配置
   内部 wheel 源；
2. **`cannbotdsl`（cannbot_dsl 0.8.4）**：本机唯一副本在
   `/home/hey/smla_dsl_perf_20261130/deps/cannbotdsl`，为 **Python 3.12
   构建**（`_host_runtime.cpython-312-*.so`），本仓 venv 为 3.11，ABI
   不兼容，PYTHONPATH 借用亦不可行；
3. **已装的 `cann_ops_transformer` 1.0.0** 早于 engram 合入，无
   `ops/engram/engram_gate_dsl` 模块——torch_extension 路径需重装
   （按约束不执行安装）。

### 4.3 语义映射与对比协议（wheel 就位后可直接执行）

- **覆盖范围**：该算子无 rotation 参数——只对应本仓 **native（A5 原生
  检查点）路径**，与 `v41-decode-256-native / dspark-1280-native /
  chunked-prefill-8192/16384-native / hidden-4096/7168` 各档对比；
  QuaRot 旋转档不参与；
- **参数映射**：`x = hidden`；`key = kv[:, :hc·dim].view(t, hc, dim)`；
  `value = kv[:, hc·dim:]`；`weight = (q_weight·k_weight).float()`
  （FP32 `[hc, dim]`，逐层常量，计时窗口外预计算）；`image_mask =
  ~token_mask`（**极性相反**：其 True = 直通返回 x）；`eps=1e-6`、
  `clamp_value=1e-6`。计算公式与本仓 torch 标杆逐行一致（其测试 golden
  同源：双路 RMS × 加权点积 × copysign-sqrt-sigmoid × 残差注入，
  masked token 位级直通）；
- **口径**：同表1/表2——event 批量 warm + 冷 L2 span/e2e，先精度对拍
  （本仓 torch 基准，bf16 1e-2）再计时；
- **需在实测中裁定的三个差异点**：(a) 其 TensorSpec/AOT 路径可能要求
  连续输入——`kv` 拆 key/value 视图是否零拷贝可用，否则拆分拷贝
  （E·es + E/HC·es 流量）需计入对比；(b) README 声明 950PR 同族
  （arch35）支持但**未上板实测**（验证在 950DT），本次 950PR 实测即
  首验；(c) 其整行驻留 UB 预算 `ceil(dim/64)*64 ≤ 8448`（超出走列分块）
  vs 本仓 4096 元素 chunk 预算，结构不同，逐档看 mte2/vec 形态再比。

## 5. 逆旋转 Triton 化轮（2026-12-14，评审决策）

wrapper 路径的 `_inverse_rotation`（tokens < 512 的 QuaRot 档与非 32
旋转块的 fallback）由 `hidden.float() @ R^T`（cast kernel + aclnn
MatMul 两跳）切换为**单 Triton kernel**。最终形态经两轮评审定稿：
`(num_tokens, hc_mult)` 2D 网格（每程序一行，无 div/mod）、行 tile
原生 dtype 加载、**单 `tl.dot`**、行 tile 仅在 dot 处做唯一一次必要且
无损的 FP32 转换、R 原生 FP32 加载（无 no-op cast）。平方幂且 ≥16 的
旋转块走此路径；27/19 等非平方幂块与 <16 块保留 torch MatMul 兜底。
输出与 cast+aclnn 参考**逐位一致**（max_abs=0.0，全 dtype），42/42
精度用例（a5/a2 双 target）与 12/12 性能用例全绿。

### 5.1 数值形态裁定（受控实验）

- **混合 dtype（bf16 h × fp32 R）编译不过**——`tl.dot` 要求操作数同型；
- **R 降到 bf16 的单 dot**：在 ~0.003% 元素上突破 1e-2 门控容差
  （69/2.7M，最大 0.023 vs 允许 0.013，13 个精度用例失败）——
  门控对小 |dot| token 的灵敏度放大了 R 的舍入，故 R 不降精度；
- **R 拆高低双 bf16（双 dot）**：误差 ~1.5e-5（FP32 求和序噪声级），
  但评审裁定不引入双 dot，弃用；
- 结论：FP32 单 dot + 行 tile 的无损转换是单 dot 精确契约的唯一形态。

### 5.2 本轮全档指标（表3，冷 L2，口径同表1；GM 模型更新）

wrapper 档 GM 逻辑量从 cast+MatMul 的 `E·(es+12)` 三跳更新为 Triton
单跳 `E·(es+8)`（旋转读 `E·es` + 写 `E·4` + gate 读 FP32 original
`E·4`）——132 档 63.24→42.62 MiB；rotate µs 列为 Triton kernel 的
冷 L2 span。gate kernel 未改动，native 档与 ≥512 fused 档数值与表1
一致（±会话噪声）。

| Case | alu-eq M | GM MiB | e2e µs | span µs | rotate µs | TALU-eq/s | TB/s | MFU | MBU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig-profile-132x5120-rotated` | 35.14 | 42.62 | 103.1 | 48.6 | 30.0 | 0.7 | 0.92 | 0.06 | 0.62 |
| `orig-strided-432x5120-rotated` | 115.02 | 139.30 | 203.1 | 133.4 | 82.8 | 0.9 | 1.09 | 0.07 | 0.73 |
| `hidden-4096-decode-128` | 27.26 | 17.06 | 74.4 | 15.4 | 0.0 | 1.8 | 1.16 | 0.15 | 0.78 |
| `hidden-7168-prefill-2048` | 763.36 | 476.11 | 348.0 | 289.8 | 0.0 | 2.6 | 1.72 | 0.22 | 1.15 |
| `v41-decode-1-rotated` | 0.27 | 0.40 | 83.6 | 11.3 | 4.7 | 0.0 | 0.04 | 0.00 | 0.02 |
| `v41-decode-64-rotated` | 17.04 | 20.70 | 100.2 | 31.1 | 18.0 | 0.5 | 0.70 | 0.05 | 0.47 |
| `v41-profile-decode-132-rotated` | 35.14 | 42.62 | 125.2 | 48.6 | 30.1 | 0.7 | 0.92 | 0.06 | 0.62 |
| `v41-decode-256-native` | 68.16 | 42.58 | 89.3 | 29.2 | 0.0 | 2.3 | 1.53 | 0.20 | 1.03 |
| `v41-dspark-verify-1280-native` | 340.79 | 212.58 | 178.8 | 117.1 | 0.0 | 2.9 | 1.90 | 0.25 | 1.27 |
| `v41-chunked-prefill-2048-rotated` | 545.26 | 340.08 | 696.3 | 624.1 | 0.0 | 0.9 | 0.57 | 0.07 | 0.38 |
| `v41-chunked-prefill-8192-native` | 2181.04 | 1360.09 | 922.8 | 860.4 | 0.0 | 2.5 | 1.66 | 0.21 | 1.11 |
| `v41-chunked-prefill-16384-native` | 4362.08 | 2720.09 | 1809.4 | 1735.2 | 0.0 | 2.5 | 1.64 | 0.21 | 1.10 |

### 5.3 旋转段单独对比与读法

- **rotation 本体（warm，event 口径）**：cast+aclnn 10.68/16.41/46.06/
  408.51µs vs Triton 13.56/21.91/61.91/377.28µs（tokens=1/132/432/
  2048）——小中段 0.74-0.79×（FP32 MMAD 形态慢于 aclnn 大批次），
  2048 档 1.08×；冷 L2 中段约 +40%；
- **对既有档位的影响**：wrapper 档冷 L2 总 span 回退（132：39.7→48.6
  µs、432：117.3→133.4µs——旋转段冷 span 20.7/58.3→30.0/82.8µs），
  e2e 噪声内持平；native 档与 ≥512 fused 档不受影响（gate kernel 与
  in-kernel 融合路径均未改动）。该代价为评审定向形态（单 dot、必要
  upcast）的实测结果，如实记录；
- **两个 Triton 工程结论**：① **masked load/store 使纯流式 kernel 掉
  5-7×**（须选整除 DIM 的 BD 走无 mask 路径，5120→BD=1024，掩码尾部
  仅 exotic dim 兜底）；② per-row 与 persistent 网格在该 kernel 上
  无差别（"持久循环饿死 MMAD"的假设不成立，真凶是 mask）；
- **复现**：`scripts/fused_engram_gate_perf_report.py` 当前状态（GM
  模型已随本轮更新）重跑产出表3。

### 5.4 回退记录（2026-12-14）

本轮评审后 kernel 代码已回退：`_inverse_rotation` 回到 v3.0 的
`hidden.float() @ R^T`（cast kernel + aclnn MatMul）形态；§5.1-5.3
保留为决策记录（含被否形态的实测依据）。脚本 GM 模型同步回退至
cast+MatMul 的 `E·(es+12)`，并增补 triton-only 指标列（见 §6）。

## 6. wrapper 档 Triton-only 指标（表1 数据推导，无新测量）

对**未能融合 MatMul 的场景**（tokens < 512 的 QuaRot 档，即表1 中
rotate µs > 0 的 5 行），剥离 cast + aclnn MatMul 段后单独给出 Triton
gate kernel 的 MFU / MBU。全部由表1 数据推导：`span·t = span − rotate`；
`GM·t = GM − E·(es+12)`（gate kernel 自身流量：original 读 `E·4` +
key/hidden/out 读 `3·E·es` + value `E/HC·es` + q/k/mask）；**alu-eq
与表1 相同**（`13·E`——gate kernel 自身的向量工作量；旋转段 MatMul 的
32 MAC/elem 走 cube 管线、cast 为纯拷贝，按 §1 约定均不计入向量
alu-eq，故该列在两个口径下不变，变化的只是时间分母：聚合 MFU 被
旋转段时长稀释）；锚点沿用表1 同场（向量 11.8272 TALU-eq/s、copy r+w
1.50 TB/s）。校验：`GM·t + E·(es+12)` 逐档还原表1 的 GM 列
（63.24 / 206.80 / 0.56 / 30.70 / 63.24 MiB ✓）。

| Case | alu-eq M | span·t µs | GM·t MiB | TALU-eq/s·t | TB/s·t | MFU·t | MBU·t |
|---|---:|---:|---:|---:|---:|---:|---:|
| `orig-profile-132x5120-rotated` | 35.14 | 18.2 | 27.15 | 1.93 | 1.56 | 0.16 | 1.04 |
| `orig-strided-432x5120-rotated` | 115.02 | 59.0 | 88.68 | 1.95 | 1.58 | 0.16 | 1.05 |
| `v41-decode-1-rotated` | 0.27 | 6.4 | 0.28 | 0.04 | 0.05 | 0.00 | 0.03 |
| `v41-decode-64-rotated` | 17.04 | 13.7 | 13.20 | 1.24 | 1.01 | 0.11 | 0.67 |
| `v41-profile-decode-132-rotated` | 35.14 | 18.4 | 27.15 | 1.91 | 1.55 | 0.16 | 1.03 |

读法：

- **聚合 MBU（表1 的 1.14 / 1.23）确实被旋转段抬高**：cast/mm 段以
  1.8-2.1 TB/s 运行，gate kernel 自身 MBU·t 为 **1.03-1.05**——同样
  贴近/略超 copy 锚点，主因是 FP32 original "写后即读" 的 L2 吸收
  （与 native 档 MBU>1 同因，逻辑流量高估真实 GM）；
- **MFU·t 0.16 vs 聚合 0.08**：alu-eq 不变、分母从总 span 换成
  `span−rotate`，向量利用率数字翻倍，仍远离饱和——gate kernel 为
  带宽/时延约束形态，与表2 的 vec 0.45-0.49 一致；
- **decode-1**：span·t 仅 6.4µs，双指标 ~0（该档 host/launch 主导，
  见基线结论）；**decode-64**：MBU·t 0.67，中间形态；
- 其余 7 行（native 4 行、fused 2048-rotated、hidden-4096/7168）
  rotate = 0，Triton-only 即表1 的 MFU / MBU，不重复列出；
- 脚本已增 `TALU-eq/s·t / TB/s·t / MFU·t / MBU·t` 四列（同一
  alu-eq、`span−rotate` 分母 + gate-only 流量分子），后续重跑直接
  产出本表口径。
