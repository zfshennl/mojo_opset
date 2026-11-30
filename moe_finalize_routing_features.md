# moe_finalize_routing 特性覆盖与参考实现差异

> 参考：`/home/shenzhaofeng/ops-transformer/moe/moe_finalize_routing_v2`
> （同目录同时包含 aclnnV2/V3/V4 与 `cann_ops_transformer.moe_finalize_routing`
> Python 扩展）。本文说明当前 Triton 实现覆盖了哪些特性、还有哪些差异。

## 1. 特性覆盖

| 特性 | 参考 V2 aclnn | 参考 V4 / torchapi | 当前 `moe_finalize_routing` |
| --- | --- | --- | --- |
| `x1` / `x2` 共享专家残差 | ✅ | ✅ | ✅ |
| `bias[expert_idx]` | ✅ | ✅ | ✅ |
| `scales` 加权 | ✅ | ✅ | ✅ |
| `scales=None` + `k` 无权重求和 | ✅ | ✅ | ✅ |
| `drop_pad_mode=0/2` 2D drop-less | ✅ | ✅ | ✅ |
| `drop_pad_mode=1/3` 3D `[E,C,H]` drop-pad | ✅ | ✅ | ✅ |
| column-major / row-major row map | ✅ | ✅ | ✅ |
| `-1` 丢弃槽位 | ✅（mode 1/3） | ✅ | ✅（所有 mode；vLLM EP `expert_map` 会在 mode 2 产生 `-1`） |
| zero expert range | — | ✅ | ✅ |
| copy expert range | — | ✅ | ✅ |
| constant expert range | — | ✅ | ✅ |
| `x` / `alpha1` / `alpha2` / `v` | — | ✅ | ✅ |
| 非连续输入 | ✅ | ✅ | ✅（A5 stride；A2 `input_guard`） |
| FP16 / BF16 / FP32 | ✅ | ✅ | ✅ |
| `scales` 与 `expanded_x` 混合 dtype | 部分平台 | ✅ | ✅ |
| autograd / backward | ✅（受限） | ✅（受限） | ❌ inference-only |
| HiFloat4 / Ascend960 | — | ✅ | ❌ 未实现 |
| 310P 专用限制 | ✅ | ✅ | ❌ 不声明 310P |

当前实现以 V4/torchapi 的完整 forward 语义为目标，因此 V2 aclnn 的超集
也已经覆盖；未实现的主要是反向和 HiFloat4/960 专用 dtype。

## 2. 与 V2 aclnn 的接口差异

- 当前 API 直接采用 `cann_ops_transformer.moe_finalize_routing` 的参数顺序
  和命名，额外保留 `implementation=` 选择 mojo 实现。
- V2 aclnn 的 `expert_idx` 只用于 `bias` 索引；当前实现同时用于 bias 和
  V4 special expert 判断。
- V2 aclnn 的 `scales=None` 时输出 shape 由 `expanded_row_idx.numel()/k`
  推导；当前实现一致。
- V2 aclnn 的 `drop_pad_mode` 只支持 0/1 的平台限制（如自动反向）不影响
  当前 forward；当前 forward 支持 0-3。
- 参考 V2 的 autograd 只支持 `drop_pad_mode` 0/1、且不支持 V4 extras；
  当前实现没有 autograd，训练场景需要后续单独补 backward。

## 3. 语义细节

### 3.1 公式

```text
expert = expert_idx[row, k]

if expert in zero_expert_range:
    skip
elif expert in copy_expert_range:
    value = x[row]
elif expert in constant_expert_range:
    value = alpha1[expert - const_start] * x[row]
          + alpha2[expert - const_start] * v
else:
    value = expanded_x[expanded_row_idx[row, k]]

out[row] = x1[row] + x2[row]
         + sum_k scales[row, k] * (value + bias[expert])
```

### 3.2 `drop_pad_mode`

| mode | 布局 | expanded_x | 行号语义 |
| --- | --- | --- | --- |
| 0 | column-major `idx[k*R + row]` | 2D `[R*K, H]` | `[0, R*K-1]` |
| 1 | column-major | 3D `[E, C, H]` | `[-1, E*C-1]`，`-1` 丢弃 |
| 2 | row-major `idx[row*K + k]` | 2D `[R*K, H]` | `[0, R*K-1]` |
| 3 | row-major | 3D `[E, C, H]` | `[-1, E*C-1]`，`-1` 丢弃 |

### 3.3 精度

- 所有路径使用 FP32 累加，最后一次舍入到 `expanded_x.dtype`。
- invalid 行、zero expert、无效 `expert_idx` 的 route 不参与 scale/bias。
- `scales` 为 0 时仍按参考公式乘法（不做额外的 zero 跳过）。

## 4. 性能形态

- **common path**（无 residual/bias/special）使用专用 kernel，保持原
  unpermute 的 gather+scale+reduce 性能：Qwen3.8 prefill 8192 约 252 µs。
- **general path** 用 `constexpr` 开关加载 x1/x2/bias/expert/special，未使用
  的分支不生成代码。
- bias 每个 route 多一次 `bias[expert]` 行读；special expert 只影响命中的
  route，但编译期会增加 branch/mask 代码。
- column-major 与 row-major 只差行号计算，性能差距约 4%。
- drop-pad 3D 先 flatten，再与 2D 共用 tile；性能与 mode 2 同级。
- vLLM-ascend 补充场景（冷 L2 kernel span）：All2All 纯 unpermute
  K=1 54.3 µs、Kimi-K3 Top-16 199.4 µs、GLM-5.3 Top-8 99.0 µs、
  Mixtral Top-2 114.1 µs、EP expert-map 193.1 µs、DeepSeek-V4 shared
  route Top-8+1 210.5 µs；6/6 均 >10 µs。详见
  `moe_finalize_routing_vllm_scenarios.md`。

## 5. 后续可补

1. **Backward / autograd**：`MoeFinalizeRoutingV2Grad` 支持受限的
   `drop_pad_mode` 0/1 和常规 expert 路径，需要新增 scatter + dprobs 两类
   kernel。
2. **HiFloat4 / Ascend960**：参考 V2 在 CANN >= 9.3 注册 HiFloat4 变体；
   当前只覆盖 FP16/BF16/FP32。
3. **310P**：参考实现有 310P 专用约束（H 128 对齐、无 BF16 等）；当前
   不声明 310P 支持，因此 vLLM-ascend 的 `_310p/fused_moe` unpermute
   路径不在可替换范围内。

## 6. A2 BLOCK_H 扫描开关

A2 common path 当前保留原逐 route 标量 metadata load + 1D 行 load 逻辑。
近期 A2 真机实验表明：

- 批次 idx/prob + `get_element`：qwen3.8-prefill-8192 337 µs，慢于原路径；
- `extract_slice` 单元素子块：A2 编译失败；
- 回退批次路径（原逻辑）：291 µs，优于修改前 303 µs。

因此批次 metadata 路径已撤回，仅保留一个不影响默认行为的 BLOCK_H 扫描开关：

```sh
export MOJO_A2_FINALIZE_BLOCK_H=512|1024|2048|4096
# 0 或不设置：保持 dtype 默认（BF16 2048、FP32 1024）
```

950PR target-switch 到 `npu.a2` 的扫描（仅回归保护，不代表物理 910B）：

| case | 默认 BLOCK_H | BLOCK_H=4096 |
| --- | ---: | ---: |
| Kimi-K3 Top-16 prefill 2048 | 208.3 | 207.2 |
| GLM-5.3 Top-8 prefill 2048 | 112.5 | **103.1** |
| Mixtral-8x7B Top-2 prefill 8192 | 134.4 | **118.2** |
| Qwen3.8 prefill 8192 | 257.4 | 260.3 |
| Qwen3.8 decode B256 | 11.1 | 11.9 |

BLOCK_H=4096 对 GLM/Mixtral 有 8-12% 改善，对 Kimi Top-16 基本无变化。
建议在物理 A2 上对 Kimi/GLM 两个低 MBU 场景分别扫 512/1024/2048/4096，
确认 4096 是否同样改善；若有效再考虑把 BF16 默认上限提高到 4096。
