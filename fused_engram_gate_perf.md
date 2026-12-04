# fused_engram_gate 性能报告

> 移植自 vLLM-ascend Engram gate（`engram_gate.py` A5 原生基底 /
> `engram_gate_a3.py` QuaRot 旋转基底），`kernels/torch` 小算子版为精度
> 与性能标杆。**本轮（2026-12-02）在移植版之上引入三项优化**：
> ① in-kernel 块 32 逆旋转（`tl.dot` 走 cube 管线，替代 cast + aclnn
> MatMul 三跳，QuaRot 32×32 且 tokens ≥ 512 时启用，其余保留 wrapper
> 路径）；② token 分组任务 + value 单次加载广播（每 token 读一次而非
> 每 branch 一次）；③ 逐 chunk 行归约进 (hc_mult,) 累加器（消除宽
> 累加 tile 与 task 末树归约）。口径参考 `~/mojo_opset_x`
> `gmm_swiglu_quant_perf.md`，按交付要求去除 vendor（torch_npu）对比表，
> 保留性能指标与流水占用两张表。复现脚本：
> `scripts/fused_engram_gate_perf_report.py`（表1 默认 / 表2 `--msprof` /
> `profile N` 为 msprof 宿主模式）。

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

## 2. 全档性能指标（表1）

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

## 3. gate kernel 流水占用（表2，msprof）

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

读法与结论：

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
