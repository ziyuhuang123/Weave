# Weave 成本模型自动选参与调优指南（Cost Model v3）

---

## 1. 核心结论

**Weave 的运行参数不是按全局 Token 数 `S` 分桶黑盒搜索出来的，而是由“一次性实测硬件常数（L0） + 每个已编译 variant 的实测算子成本（L1） + 本步实时路由特征（L2）”在线直接算出来的。**

传统的按 `S` 分桶静态配置之所以不够，是因为在同一个全局 Token 数 `S` 下，路由分布的偏斜度与跨卡命中率会大幅改变活跃专家数、GEMM 的 M-tile 总数（即专家权重从 HBM 流式读取的遍数）以及暴露在关键路径上的跨卡流量，从而直接翻转最优的 GEMM 分块元组与通信配置。这些差异只能从当步路由特征在线算出，无法靠 `S` 分桶表预先静态指定。

一个**有已发布回执、可逐步复算**的完整算例见 [cost-model.md](cost-model.md)：H20 EP8 `qwen3.8-2.4t`、`S=1024`、`zipf:1.5` 路由下，瓶颈 rank 5 拿到 2029 行（八卡均值 1280），单个专家独占 972 行；模型选中 `h32x64`，预测 1424.970 µs、实测 1518.96 µs，该格实测最优臂为 `h64+comm` 1490.72 µs（regret 1.89%，平局噪声带内，照实列出），相对编译默认 2050.464 µs 为 0.741×。

---

## 2. 三层输入（L0 硬件常数 → L1 算子成本 → L2 每步路由特征）

整套成本模型（`weave_moe/mega/costmodel.py`）将物理机制解耦为职责清晰的三层输入：

### 2.1 L0：硬件常数（`weave_moe/mega/hwprobe.py`，每种 GPU × EP 测一次，与模型无关）

`hwprobe.py`（命令行 `weave-moe hwprobe`）自动调用 `nvcc` 编译微基准 `weave_moe/mega/hwprobe/mb.cu`（MI308X 上使用 `mb.hip`），在目标 GPU 组上直接实测底层存储与跨卡互连原语，归约为 `HwProfile`（schema `weave_costmodel_hw/v1`）：

| 字段 | 测量原语（`mb.cu`） | 单位 | 物理含义与用途 |
|---|---|---|---|
| `b_hbm_gbps` | `hbm_read`（每 SM 16 warp × 4 KiB 在途，扫 SM 数取峰值） | GB/s | 全卡流式 HBM 读带宽，直接决定单专家一遍权重读取的物理时间下界 $t_{w,\min} = W_e / B_{\text{hbm}}$ |
| `b_copy_gbps` | `copy`（`fan=1`，计读 + 写总字节） | GB/s | 本地 HBM→HBM 拷贝带宽（片外重排 / 去重扇出的带宽上界） |
| `l_peer_us` | `lat`（L2 驻留跨卡指针追逐链第二遍） | µs | 跨卡依赖读单跳延迟 |
| `l_flag_us` | `flag`（`st.release.sys` → `ld.acquire.sys` 往返除 2 中位数） | µs | 跨卡系统级屏障 / 信号单程延迟 |
| `b_w_gbps` | `p2p_read`（32 SM × 1 warp 延迟受限区吞吐 / 32） | GB/s / warp | 单 warp 跨卡拉取带宽随每 warp 在途字节 $q \in \{512, 1024, 2048, 4096, 8192\}$ 的变化 |
| `b_in_gbps` | `a2a_read`（全卡并发互拉，按 `(warps/SM, active_SMs)` 归约） | GB/s | 单卡入向（Dispatch 拉取）带宽曲线 $B_{\text{in}}(D, w)$，给出远端拉取下界 $\text{row}_{\text{in}} / B_{\text{in}}$ |
| `b_out_gbps` | `a2a_write`（全卡并发 posted-store，同口径归约） | GB/s | 单卡出向（FC2 Scatter 写回）带宽曲线 $B_{\text{out}}(K, w)$ |

> **关键物理事实（读写不对称）**：跨卡拉取（load）受 Little 定律“在途字节 / 跨卡延迟”约束，需要大量并发 warp 与足够的单 warp 在途字节 $q$ 才能打满链路；而跨卡写回（posted store）无需等待返回，少量 SM 即可打满出向带宽。

#### 三款 NVIDIA 硬件实测 L0 常数对照

| 指标 | SM103 EP4（`sm_103a`，148 SM）¹ | SM103 EP1（`sm_103a`，148 SM）² | SM100 EP2（`sm_100a`，152 SM）³ | H20 EP4（`sm_90a`，78 SM）⁴ |
|---|---:|---:|---:|---:|
| `b_hbm_gbps` (GB/s) | **6602.99** | **6620.16** | **6848.67** | **2663.41**⁵ |
| `b_copy_gbps` (GB/s) | **6121.38** | **6195.67** | **6397.86** | **3076.62** |
| `l_peer_us` (µs) | **1.5322** | NaN（单卡） | **1.8018** | **0.8121** |
| `l_flag_us` (µs) | **2.5434** | NaN（单卡） | **2.1388** | **1.3567** |
| `b_w` @ `512 / 1024 B` (GB/s) | `0.5291 / 0.5528` | – | `0.5116 / 0.5244` | `1.0700 / 0.8844` |
| `b_w` @ `2048 / 4096 / 8192 B` (GB/s) | **`1.0950` / `1.1075` / `1.1138`** | – | **`1.0459` / `1.0537` / `1.0566`** | `1.1094 / 1.1144 /` **`2.1791`** |
| 全 SM `B_in` @ `w=2 / 4 / 8` (GB/s) | `298.67 /` **`554.76`** `/ 639.79`⁶ | – | `307.75 /` **`583.55`** `/ 643.62`⁷ | `166.59 /` **`286.30`** `/ 304.50`⁸ |
| 全 SM `B_out` @ `w=2 / 4 / 8` (GB/s) | `690.95 /` **`696.73`** `/ 698.07` | – | `695.31 /` **`699.01`** `/ 699.79` | `341.10 /` **`342.37`** `/ 344.34`⁹ |

*数据来源注释*：
- ¹ `tests/fixtures/hw_b300_ep4.json`（由 `tests/fixtures/b300_{pass1,sweep}.jsonl` 经 `hwprobe.reduce` 归约）。
  **这一列随仓库发布**，`python scripts/verify_docs_numbers.py` 会逐项复算（含脚注 ⁶）。
- ² SM103 单卡（EP1）实测 `hwprobe` 输出（25 行）。**原始输出未随仓库发布。**
- ³ SM100 双卡（EP2，CC 10.0，152 SM）实测 `hwprobe` 输出（442 行）。**原始输出未随仓库发布。**
- ⁴ H20 四卡（EP4，CC 9.0，78 SM）实测 `hwprobe` 经 `hwprobe.reduce` 归约。**归约结果未随仓库发布。**

> **可复算范围**：上表只有第一列（SM103 EP4）及其脚注 ⁶ 有随仓库发布的回执。
> 第二、三、四列与脚注 ⁵ ⁷ ⁸ ⁹ 是当时实测的记录值，仓库里没有对应文件，因此
> `scripts/verify_docs_numbers.py` 不校验它们，也无法从干净 clone 复算。
> 要在自己的硬件上重新得到这些常数，跑 `weave-moe hwprobe --ep <EP>`。
> 随仓库发布的 H20 **EP8** L0 常数是另一组测量，见
> [`results/costmodel/h20_ep8/hw_h20_ep8.json`](../results/costmodel/h20_ep8/hw_h20_ep8.json)
> 与 [cost-model.md](cost-model.md)，那一组是被校验的。
- ⁵ H20 在每 SM 16 warp × 4 KiB（64 KiB/SM）在途字节下读带宽为 `2663.41 GB/s`，尚未完全触及 HBM 物理峰值（`copy` 读写合计达 `3076.62 GB/s`）。
- ⁶ SM103 EP4 在 128 SM、`w=8` 时 `B_in` 达 `915.09 GB/s`（148 SM 全开时静态切分存在慢 SM 拖尾，回落至 `639.79 GB/s`）。
- ⁷ SM100 EP2 在 128 SM 时 `B_in(w=4)=596.75 GB/s`、`B_in(w=8)=1685.64 GB/s`。
- ⁸ H20 EP4 若固定 `U=4`，`B_in(64, w=4)=257.07 GB/s`、`B_in(78, w=4)=254.20 GB/s`（64 SM 即已饱和）；全 `U` 取优时 64 SM `w=8` 峰值为 `331.42 GB/s`。
- ⁹ H20 EP4 在 64 SM `w=4` 时 `B_out=357.76 GB/s`，且仅用 16 SM × 8 warp 即达 `354.44 GB/s`。

---

### 2.2 L1：每个 Variant 的算子成本系数（`weave_moe/mega/costmodel_calibrate.py`）

针对特定模型形状 `(E, K, H, I, mma_type)` 与 EP 并行度，标定器在受控合成路由上测量每个候选 variant $v$ 的真实 Kernel 耗时。统一使用 `--design roofline` 拟合单一的非负 p-norm roofline 公式（`rank_cost_us`，跨 EP 组取瓶颈最慢卡 $\max_j$）：

$$\text{comp}_j = \tau_v \cdot \text{experts}_j + \tau_{x1,v}(k_{1,j} - \text{experts}_j) + \tau_{x2,v}(k_{2,j} - \text{experts}_j) + \text{flat}_v \cdot \text{flat\_val}_j$$

$$\text{comm}_j = \gamma_v \cdot \text{rows}_j + \psi_v \cdot u_{\text{in},j} + \text{dup}_v \cdot \max(0, r_{\text{in},j} - u_{\text{in},j}) + \text{imbal}_v \cdot \max(0, \text{rows}_j - \overline{\text{rows}})$$

$$T_v = T_{0,v} + \max_{j} \Big[ \text{mx}_j \big( (\text{comp}_j/\text{mx}_j)^{p} + (\text{comm}_j/\text{mx}_j)^{p} \big)^{1/p} + \text{hot}_v \cdot \text{hot\_rows}_j \Big], \quad \text{mx}_j = \max(\text{comp}_j, \text{comm}_j)$$

其中 `overlap_inv_p` $= 1/p$。$1/p \ge 0.999$ 退化为相加，$1/p \le 0.02$ 退化为取 $\max$（完全重叠），
中间值表达部分重叠。逐项系数定义与一个完整数值算例见 [cost-model.md](cost-model.md)。

#### 各项系数的物理含义与 L0 下界对照

| 系数 | 单位 | 物理含义 | L0 物理下界 / 参照 |
|---|---|---|---|
| $T_0$ | µs | 与路由工作量无关的每步固定成本（Kernel 启动、Grid 同步屏障、尾部 Combine 底噪） | 小负载空转下限 |
| $\tau$ | µs / 活跃专家 | 活跃专家**首个 M-tile** 成本：GEMM1 + GEMM2 各从 HBM 流式读一遍该专家权重 + 首块 MMA | **下界** $t_{w,\min} = W_e / B_{\text{hbm}}$（Blackwell FP4+UE8M0：$W_e = 3HI(0.5 + 1/32)$）。小专家受流水填充下限主导，实测可明显高于该下界。 |
| $\tau_{x1}, \tau_{x2}$ | µs / 后续块 | 同一专家第 2 个及后续 GEMM1 / GEMM2 M-tile 的边际成本（权重部分驻留 L2 Cache，故小于 $\tau$） | 当 `BM1 == BM2` 时 $k_1 \equiv k_2$，$\tau_{x2}$ 自动并入 $\tau_{x1}$（即 `tau_extra_us`）。 |
| $\gamma$ | µs / 行 | 每条本地路由 slot 行的激活搬运、量化/反量化与尾声开销 | 随 `H` 增大而增大 |
| $\psi, \text{dup}, \text{imbal}$ | µs / 远端行 | 去重远端 token $u_{\text{in}}$、重复 slot $\max(0, r_{\text{in}}-u_{\text{in}})$ 与超出均值负载 $\max(0, \text{rows}-\overline{\text{rows}})$ 的**暴露（exposed）**通信成本 | L0 裸链路参照为 $\text{row}_{\text{in}} / B_{\text{in}}(D,w) + \text{row}_{\text{out}} / B_{\text{out}}$。通信被本地 GEMM 完全掩盖时趋近 0，在关键路径上时趋近 L0 参照值。 |
| $\text{hot}$ | µs / 行 | 最热本地专家每行的额外暴露惩罚 | 仅在该专家成为串行瓶颈时非零 |

各系数的**实测取值**逐 variant 写在已发布的
[`results/costmodel/h20_ep8/op_*.json`](../results/costmodel/h20_ep8/) 中（含 `fit` 残差统计）；
一个把全部系数代入、逐步算到最终预测值的完整算例见 [cost-model.md](cost-model.md)。

#### 标定路由设计（正交可辨识，绝不使用验证/生产路由）

1. **单卡/本地分集 `grid_topk(E, K, world, a, r)`**：令每卡恰好激活 $a$ 个专家、每个活跃专家精确收到 $r$ 行。通过改变活跃专家档位（全满 $a_{\text{hi}}$、`0.5·a_hi`、`0.25·a_hi`）将 $T_0$ 与专家项分离；通过扫描 $r \in \{1, 2, 4, \dots, 512\}$ 跨越各候选 `BM` 的整除边界，将首块 $\tau$、后续块 $\tau_x$ 与每行 $\gamma$ 分离。
2. **多卡通信分集 `grid_topk_comm(E, K, world, a, tokens_per_rank, k_remote)`（`--design comm`）**：每卡 $a$ 个活跃专家、每卡 $T$ 个输入 token，每个 token 精确将 $k_{\text{remote}}$ 个 slot 发往其他 rank、其余 $K - k_{\text{remote}}$ 个留在本卡，各活跃专家行数近似相等。此时每卡总行数 $\text{rows} = T \cdot K$ 与 `k_remote` 无关，而 $r_{\text{in}} = T \cdot k_{\text{remote}}$，且 $k_{\text{remote}} = 0 \Rightarrow u_{\text{in}} = 0$，从而在不改变本地 GEMM 工作量的前提下独立测量暴露通信成本 $\pi, \psi$。
3. **自条件化加权拟合（`fit_variant_features`）**：采用相对误差权重 $w_i = 1 / y_i^2$（使小 `S` 与大 `S` 具有同等相对权重），并在加权空间执行贪心 Gram-Schmidt 正交化，自动剔除全零或数值共线的列（例如 EP1 下自动剔除 `pi`、`psi`；对称元组自动剔除 `tau_x2`，记录于 `fit.dropped`）。每个候选在标定前先过编译与 FP32 参考余弦门（`cos > 0.99`）。

---

### 2.3 L2：每步路由特征（在线精确统计）

每步推理根据当前 `topk_idx` 对每个 rank $j \in [0, \text{EP})$ 提取 7 个标量/短字典特征：

| 特征名 | 定义 | 对应成本项 |
|---|---|---|
| `experts` | 本 rank 本地专家中命中行数 $m_e > 0$ 的活跃专家数 | $\tau \cdot \text{experts}$ |
| `k1`, `k2` | $\sum_{e} \lceil m_e / \text{BM}_1 \rceil$、$\sum_{e} \lceil m_e / \text{BM}_2 \rceil$（本地 GEMM1 / GEMM2 的 M-tile 总数） | $\tau_{x1}(k_1 - \text{experts}) + \tau_{x2}(k_2 - \text{experts})$ |
| `rows` | $\sum_{e} m_e$（本 rank 本地专家处理的 slot 总行数） | $\gamma \cdot \text{rows}$ |
| `r_in` | 本 rank 从其他 rank 收到的远端 slot 总数（不去重时需拉取的行数，也等于 FC2 需跨卡写回的行数） | $\pi \cdot r_{\text{in}}$ |
| `u_in` | 去重后命中本 rank 的唯一远端 `(src_rank, token)` 对数 | $\psi \cdot u_{\text{in}}$ |
| `hot_rows` | 本 rank 最热本地专家的行数 $\max_e m_e$ | $\text{hot} \cdot \text{hot\_rows}$ |

重复远端 slot 数 $\max(0, r_{\text{in}} - u_{\text{in}})$ 由上表两项导出，对应 $\text{dup}$ 项。

---

## 3. 选择空间：完整 GEMM 元组 + 通信配置均随路由变化

在默认的 `--design roofline`（以及 `--design comm`）下，`OpProfile.base_env` 置为空 `{}`，候选空间中的每一个 **variant** 都是一个自包含的“计算 + 通信”完整配置；`--design grid` 则会把 `HwProfile.hardware_env` 的结果写入 `base_env`，由所有 variant 共享。

$$\text{variant} = \underbrace{\texttt{WEAVE\_GEMM1\_CONFIG}}_{\text{BM}_1:\text{STORE}_1:\text{BK}_1:\text{STAGES}_1:\text{EPI}_1} + \underbrace{\texttt{WEAVE\_GEMM2\_CONFIG}}_{\text{BM}_2:\text{STORE}_2:\text{BK}_2:\text{STAGES}_2:\text{EPI}_2} + \underbrace{\text{通信旋钮组合}}_{\texttt{REG\_PULL / SCATTER / DISPATCH\_SMS / WARPS / V\_HEAD}}$$

1. **GEMM1 / GEMM2 完整元组与实测扩展候选集**：
   - **Blackwell（SM100 / SM103）**：`fp8xfp4` 候选集为 `bm16..bm240` 梯子加上 L0 派生的 `+rp` 变体与实测扩展组合 `BLACKWELL_KNOB_COMBOS`（如 `bm256`、`bm64+bk256`、`bm128+rp1024`、`bm192+rp2048+d128`、`bm240+epi4+rp2048+d128`；解耦 `BM1 != BM2`、8-warp 通信与 `READY_GROUP_SIZE > 0` 因正确性修复尚未落地而排除，`DEDUP_MODE=1` 经实测保持默认 `0`）；`fp4xfp4` 与 `bf16` 使用各自后端梯子加 L0 派生 `+d` / `+rp` 变体。
   - **Hopper（SM90）**：`h_split` 加 5 档 `BM` 梯子（`h16`、`h32`、`h32x64`、`h64`、`h128`）加 17 个实测扩展组合（共 23 个候选）。其中 `h16` 已进候选集并通过静态合法性门，但还没有实测回执：随包发布的 manifest（`results/costmodel/knobs_h20/variants_h20_ep8.json`，22 个已实测变体）与 6 份 H20 profile 都不含它，重新标定测到 `h16` 之前它不会被选中。
   - **CDNA3（MI308X EP8）**：10 个预编译 `.co` 候选（固定分块 `a16/a32/a64/f64*` 与贪心自适应 `auto*`），配合 `adaptive_plan` 与 `switch_margin` 切换保护。
2. **通信配置也是按步路由选择的候选（而非只由硬件静态决定）**：
   - 候选集同时包含不同通信通路变体（`+rp` 寄存器拉取宽度、`+d` 活跃 Dispatch SM 子集、Hopper 侧 `+comm` / `+hbm` 等）。
   - **物理原因**：是否值得分配更多寄存器给 `REG_PULL_BYTES`、切换异步 `comm_only + smem` Scatter、或腾出部分 SM 提前起算 GEMM1（`DISPATCH_ACTIVE_SMS`），不仅取决于硬件拓扑，更取决于**本步实际有多少远端流量（`r_in`、`u_in`）以及这些流量是否暴露在本地 GEMM 之外**。不同配置拟合出不同的系数，在线 `argmin` 自然会在高本地计算偏斜与高跨卡流量场景之间切换最优通信配置。

### 实测案例：同一 `S`、不同路由选出不同 variant

以下全部取自 H20 EP8 已发布的逐格验证回执
[`results/costmodel/h20_ep8/`](../results/costmodel/h20_ep8/)（`val_<model>_ep8.json` 的
`cells[].model.pick`），可由 `python scripts/verify_docs_numbers.py` 复算所在格的预测与选参。
**同一个 `S` 下，仅路由分布不同，选中的 variant 就不同**：

| 模型 | `S` | `uniform / concentrated / spread` | `skew / zipf:1.0 / zipf:1.5` |
|---|---:|---|---|
| `minimax-m3` | 256 | `h32x64+comm` | `h32x64` |
| `qwen3.8-2.4t` | 256 | `h32x64+comm` | `skew / zipf:1.5` → `h32x64`，`zipf:1.0` 仍为 `h32x64+comm` |
| `qwen3.5-122b` | 256 | `h32x64` | `skew` → `h32x64+comm`，`zipf:1.0 / zipf:1.5` 仍为 `h32x64` |
| `qwen3.5-35b` | 16384 | `uniform / spread` → `h64`，`concentrated` → `h64+comm` | `h64+comm` |
| `dskv4-flash` | 16384 | `h64+comm` | `skew / zipf:1.0` → `h64+comm`，`zipf:1.5` → `h_split` |

注意 `qwen3.8-2.4t` 在 `S=1024` 上六种路由**都**选 `h32x64`、在 `S=4096` 上**都**选
`h32x64+comm`：路由自适应并不意味着每格都翻转，而是只在成本曲线确实交叉时才翻转。按 `S` 分桶的
静态表无法表达上表中任何一种翻转。

多卡（EP>=2）下通信配置同样是候选：`--design comm` 会为每个通信变体单独拟合 $(\pi, \psi)$ 项，
使低跨卡流量路由与高跨卡流量路由在同一 `S` 下可以选到不同的通信通路。

---

## 4. 运行时流程、CUDA Graph 行为与选择器开销

### 4.1 在线调用链路

统一覆盖全部四种精度（`fp8xfp4`、`fp4xfp4`、`fp8xfp8`、`bf16`），绝不改写 `os.environ`：

```text
weave_mega_moe(y, l1_weights, l2_weights, sym_buffer, site=layer_id, config=None)
  └─► selector.RuntimeSelector.select(sym_buffer, num_tokens, mma_type, site=site, config=config)
        ├─► [Eager] periodic.PeriodicEngine.select(...)（weave_moe/mega/periodic.py:267 调用点）
        │     • 每 RECOMPUTE_N=16 步才重算一次（periodic.py:40）。非重算步直接返回缓存的
        │       Selection：零特征提取、零 collective、零 D2H、零代价模型算术
        │     • 重算步、且经 weave_mega_moe 调用（defer_sample=True）时，select() 不做任何
        │       kernel 前 GPU 操作；record_sample() 在 MegaMoE 之后跑 _C.extract_routing_vec
        │       （此时 topk_idx 无竞争），并在该步最后一个 site 之后把全部 site 的**一次**
        │       批量 all_reduce + 非阻塞 D2H 放到专用 CUDA side stream（主流水零气泡）
        │     • 直接调用 selector.select（defer_sample=False）时在 select() 内同步提取，
        │       并在重算步第一个 site 上批量 all_reduce + 异步 D2H
        │     • 特征缓冲是 BatchedFeaturePipeline(sym_buffer)（features.py:369，capacity=256 行
        │       × (E + 2*world) 的 GPU int32 + 等长 pinned CPU），按 buffer 复用、定长
        │     • 0-token 空闲卡照常参与同一次 all_reduce，零失步
        │     • decode（全局一致 num_global_tokens <= DECODE_GLOBAL_TOKENS=128，periodic.py:41）
        │       走缓存的确定性固定配置：零提取、零 collective、零 pipeline 分配
        │     • 近似平局（相对 margin < PIN_MARGIN=0.01）或单变体 profile 按 token 桶固定
        ├─► [CUDA Graph Capture 模式] 复用捕获前为 (sym_buffer, site) 固定的配置（零 collective）
        └─► costmodel.select_table_vec ──► _C.select_variant_from_vec（统一 C++ CoeffTable 选择器；
              未编译扩展时用逐位等价的 flat-table Python 回退）──► argmin_v T_v
              └─► 返回不可变 WeaveConfig，作为 WeaveLaunchConfig 直接传入 C++
```

### 4.2 周期批量特征流水与 CUDA Graph 行为

- **定长内存与周期重算（`RECOMPUTE_N=16`）**：每个 buffer 复用一个 `BatchedFeaturePipeline`
  （`capacity=256` 行 × `E + 2*world` 的 GPU int32 缓冲 + 等长 pinned CPU 缓冲，
  `features.py:384-385`），显存与主存不随步数或变长 `num_tokens` 增长；写入索引超过 capacity
  会直接报错而不是静默覆盖（`features.py:406-407`）。即使某些 rank 当步收到 `0` 个 token，
  所有 rank 仍以相同次数执行 `dist.all_reduce`，保证跨卡选参严格一致。
  `WEAVE_COSTMODEL_LAG`（默认 `1`）仍被读取：它参与 profile 缓存 key 与跨卡 agreement digest
  （`selector.py:194,216`）并传给 `PeriodicEngine.select`（`selector.py:269`）；
  `WEAVE_COSTMODEL_SYNC=1` 时 `effective_lag` 归 `0`（`config.py:372-373`）。
- **CUDA Graph 捕获与重放**：当 `torch.cuda.is_current_stream_capturing()` 为真时，选择器绝不发
  collective，直接复用该 `(sym_buffer, site)` 在 eager 预热阶段固定的配置（`source="graph_pinned"`），
  或通过 `selector.pin(buf, cfg, site=...)` 显式固定。
  **CUDA Graph 重放阶段完全在设备端执行，Host 选择开销为 0 µs。**

### 4.3 选择器开销：两条消除同步的路径都已落地

成本评估本身走统一的 `costmodel.select_table_vec`：编译了扩展时是 C++
`_C.select_variant_from_vec`，否则是逐位等价的 flat-table Python 回退（`costmodel.py:674,965`）。
开销主要来自等待当前流完成 `topk_idx` 统计的同步拷回。两条消除同步的路径**均已实现**，不是待办：

1. **周期批量 + side-stream 异步拷回（`RECOMPUTE_N=16`）**：利用相邻步路由统计高度相关的性质，
   只在重算步提取特征，并把全部 site 的**一次**批量 `all_reduce` + 非阻塞 D2H 放到专用 CUDA
   side stream；非重算步直接返回缓存结果，主流水上零气泡。经 `weave_mega_moe` 调用时提取发生在
   MegaMoE 之后（`record_sample`），因此不在 kernel 前插入任何 GPU 操作。
   `WEAVE_COSTMODEL_SYNC=1`（等价于 `effective_lag=0`）可切回当步同步路径。
2. **设备端 `CTA0` 在线选档（已落地）**：对无需重编译 envelope 的参数，由 Kernel 内 CTA0 依据
   JIT 注入的 L0/L1 实测系数求值，并通过 release/acquire epoch rail 发布给全部 CTA，
   CUDA Graph 重放内亦可逐帧自适应。见
   [`weave_cost_model.cuh`](../weave_moe/include/deep_gemm/scheduler/weave_cost_model.cuh) 与
   [`weave_policy_runtime.cuh`](../weave_moe/include/deep_gemm/scheduler/weave_policy_runtime.cuh)，
   以及 [architecture.md](architecture.md)。

**在本机实测开销**（本仓库未随附该测量的逐格回执，因此不在此引用具体 µs 数值）：

```bash
python tests/bench_selector_overhead.py
```

它分别报告缓存命中、版本失效与纯 Python 选参三条路径的耗时，请在自己的硬件上运行并记录结果。

---

## 5. 端到端验证结果

### 5.1 各硬件 × EP × 模型验证汇总表

验证工具 `tests/bench_costmodel_e2e.py` 在 6 种分布迥异的测试路由（`uniform, skew, zipf:1.0, zipf:1.5, concentrated, spread`）上使用同一组回文窗口同时实测全部候选 variant 与默认基线，检验精度（`cos > 0.99`）与在线选择器一致性：

本仓库随附的逐格验证回执是 **H20 EP8** 的 6 个模型 × 24 格
（[`results/costmodel/h20_ep8/val_*_ep8.json`](../results/costmodel/h20_ep8/)）。
下表由 `python scripts/verify_docs_numbers.py` 从逐格数据复算：

| 硬件 | EP | 模型 | 格数 | `geomean(模型/oracle)` | 最大 regret | `geomean(模型/编译默认)` |
|---|---:|---|---:|---:|---:|---:|
| NVIDIA H20 (SM90) | 8 | `qwen3.8-2.4t` | 24 | 1.0046 | 5.69% | 0.8279 |
| NVIDIA H20 (SM90) | 8 | `qwen3.5-35b` | 24 | 1.0052 | 3.43% | 0.8825 |
| NVIDIA H20 (SM90) | 8 | `qwen3.5-122b` | 24 | 1.0008 | 1.33% | 0.8804 |
| NVIDIA H20 (SM90) | 8 | `qwen3.5-397b` | 24 | 1.0119 | 19.37% | 0.8416 |
| NVIDIA H20 (SM90) | 8 | `minimax-m3` | 24 | 1.0029 | 2.72% | 0.8936 |
| NVIDIA H20 (SM90) | 8 | `dskv4-flash` | 24 | 1.0040 | 3.54% | 0.9078 |

`oracle` 是该格**实测最快的臂**，因此 `模型/oracle ≥ 1`，等于 1 表示选中了最优臂。
六个模型相对编译默认都快（比值 < 1）。每格还记录 `predicted_rel_err`、`spearman`、
`accuracy_cos` 与 `selector_wiring`，可直接查阅。参考网格的 19.37% 最大 regret 来自单格
`qwen3.5-397b` S=256 `zipf:1.5`（选 `h64+comm` 273.936 us，oracle `h32x64` 229.488 us），照实列出。

**留出集（发布门槛）**：另有 6 模型 × 9 格（S ∈ {2048, 6144, 12288} × zipf ∈ {0.7, 1.2, 2.0}，
标定时从未出现）的回执 `val_holdout_<model>_ep8.json`：六个模型全部通过
`geomean(模型/编译默认) ≤ 1.02` 且 `最大 regret ≤ 5%`（实测 geomean 0.89480–0.94892、
最大 regret 0.15%–4.90%）。参考网格只作参考，不作达标判定；两组数字分开报告。

> 另有 SM103 EP4 `fp8xfp4` 留出/参考回执（[`results/costmodel/knobs_b300/`](../results/costmodel/knobs_b300/)）、
> SM103 EP4 `fp4xfp4` 与 `bf16` 原生回执（[`results/costmodel/b300_ep4_fp4/`](../results/costmodel/b300_ep4_fp4/)）
> 以及 MI308X EP8 回执（[`results/costmodel/knobs_amd/`](../results/costmodel/knobs_amd/)）。
> 在自己的硬件上重跑：`python tests/bench_costmodel_e2e.py`。

### 5.2 多卡跨硬件变体对照说明

在多卡（EP>=2）部署下，`weave-moe calibrate`（`costmodel_calibrate.py --design roofline`）联合标定
计算分块与通信变体，并与 L0 裸链路下界 $\text{row}_{\text{in}} / B_{\text{in}}$ 对照验证；详见
[TUNABLE_PARAMETERS.md](TUNABLE_PARAMETERS.md) 第 8–11 节。

---

## 6. 使用方法与开关优先级

### 6.1 标准三步流程

```bash
# 1) L0 硬件微基准探针（每台机器 × 目标 EP 并行度运行一次；测量本身约 15–30 秒，
#    不含首次 mb.cu 编译——B300 EP4 含编译的整轮实测墙钟 2 min 18 s，见 docs/cost-model.md）
weave-moe hwprobe --ep 4 --raw hw_raw_ep4.jsonl
# 默认保存至 ~/.cache/weave_moe/costmodel/hw__<hw_id>.json（亦可用 --out 指定路径）

# 2) L1 算子成本标定（每个模型形状 × EP 运行一次，约 1–5 分钟）
weave-moe calibrate --model qwen3.8-2.4t --ep 4 --precision fp8xfp4 \
    --hw-profile ~/.cache/weave_moe/costmodel/hw__<hw_id>.json --buffer-s 16384
# 默认保存至 ~/.cache/weave_moe/costmodel/op__<hw_id>__E<E>_K<K>_H<H>_I<I>_S<shared>_<mma>.json
```

```python
# 3) 在线推理自动生效（内置或本机 profile 自动发现，无需修改业务调用代码）
from weave_moe import weave_mega_moe
weave_mega_moe(y, l1_weights, l2_weights, sym_buffer, site=layer_id)
```

> *环境提示*：若部分容器环境导入 `weave_moe` 时提示 `undefined symbol: nvrtc...`，启动前设置 `LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so` 即可。

### 6.2 环境变量开关与运行时优先级

`RuntimeSelector.select`（`weave_moe/mega/selector.py`）在进程启动时读取一次环境快照（运行期绝不改写 `os.environ`），每次调用按以下优先级决策：

1. **显式调用级 `config=WeaveConfig(...)`**（`Selection.source = "explicit"`）：直接传给 C++，跳过自动选参。
2. **启动环境中的手动调参变量（`WEAVE_*`）**（`Selection.source = "manual"`）：只要进程启动时存在任意非空调参变量（如 `WEAVE_GEMM1_CONFIG`、`WEAVE_GEMM2_CONFIG`、`WEAVE_REG_PULL_BYTES`、`WEAVE_SCATTER_OWNER`、`WEAVE_DISPATCH_ACTIVE_SMS` 等），选择器立即让路，**手动指定始终优先**。
   - 注：控制类变量 `WEAVE_PRECISION_MODE`、`WEAVE_COSTMODEL`、`WEAVE_COSTMODEL_DIR`、`WEAVE_COSTMODEL_FILE`、`WEAVE_COSTMODEL_LAG`、`WEAVE_JIT_*`、`WEAVE_REPO_ROOT` 已列入 `NON_TUNING_ENV`，不会误触发手动覆盖。
3. **关闭代价模型（`WEAVE_COSTMODEL=0`）**（`Selection.source = "disabled"`）：跳过自动选参，使用编译期默认配置。
4. **成本模型在线选参（默认 `WEAVE_COSTMODEL=1`）**（`Selection.source = "costmodel"`）：
   - 按 `WEAVE_COSTMODEL_FILE` → `WEAVE_COSTMODEL_DIR`（默认 `~/.cache/weave_moe/costmodel`）→ 包内预置 `weave_moe/mega/profiles/` 顺序查找匹配的 `OpProfile`（严格校验 `hw_id` 与模型维度，不匹配或文件损坏时仅告警一次并安全回退）。
   - 由 `PeriodicEngine` 每 `RECOMPUTE_N=16` 步批量提取一次全规约路由特征，调用
     `costmodel.select_table_vec`（编译了扩展时走 C++ `_C.select_variant_from_vec`，否则走逐位
     等价的 flat-table Python 回退）选出变体，返回不可变 `WeaveConfig`；非重算步直接返回缓存结果。
     `costmodel.select_matrix` / `select_features` 仍是离线分析与回执复算用的参考 API。
   - **实测 kernel 时间表优先于拟合公式**：`weave_moe/mega/measured/` 里若有该 plan 的实测表，就用查询 token 档上各变体的原始 kernel 耗时直接决定（`Selection.source = "measured"`；decode 固定配置路径为 `"measured_decode"`；还没有采样但传了全局 token 提示时为 `"measured_nosample"`；表判定保留编译默认时为 `"measured_default"`），不涉及公式外推。只有没有实测表可用时才走拟合的 `costmodel` / `hwmodel` 排序。
   - **decode 尺寸的步走固定配置路径**：全局一致的 `num_global_tokens <= 128`（`DECODE_GLOBAL_TOKENS`）时，每个 token 桶用一份缓存配置，零特征提取、零 collective、零流水线分配，也不推进重算步计数（`Selection.source = "decode_fixed"`；由实测表决定时为 `"measured_decode"`）。decode 直方图一行都没有时保留编译默认，不在标定域外外推拟合排序。
5. **论文式硬件模型（`Selection.source = "hwmodel"`）**：该形状没有逐模型标定、但存在对应 `(hw_id, precision, kernel_base)` 的硬件模型部署文档时，`weave_moe/mega/hwmodel.py` 只用硬件量（留出法拟合，绝不逐模型）预测每个合法候选，并受同一个「残差推导的编译默认守卫」约束：某形状的留出集判决若输给 `compiled_default`，该形状被 distrust，直接保留编译默认、完全不做路由采样。公式在 C++ `_C.select_hwmodel_from_vec` 里跑，与 Python 参考逐位相同。详见 [cost-model.md](cost-model.md#paper-style-hardware-model-no-per-model-calibration)。
6. **编译默认回退（`Selection.source = "compiled_default"`）**：无匹配 profile 也无硬件模型文档，或前 `WEAVE_COSTMODEL_LAG` 步预热期间使用编译默认配置（不再存在旧版分桶表与硬编码冷启动表）。
7. **CUDA Graph 捕获（`Selection.source = "graph_pinned"`）**：不发 collective，复用 `(sym_buffer, site)` 捕获前固定的配置。

---

## 7. 已知局限与注意事项

1. **大块高在极小每专家行数下的非线性，会抬高该 variant 的拟合残差**：
   - 机制：当每个活跃专家只有几行时，大 `BM` 的 tile 几乎全是 padding，耗时由流水填充与固定开销主导，
     而不是随 `k_tiles` 线性增长；行数越过一个 `BM` 边界后耗时反而可能下降。单个 variant 的全量程
     拟合因此会在小 `r` 端出现较大残差。这不影响小 `S` 决策（小 `S` 下最优恒为小块高），但会在
     块高切换的边界格点带来少量 regret。
   - 已发布回执中的拟合残差（H20 EP8 六个模型的全部 variant，`fit.rms_rel`）：**0.67%–6.92%**；
     最差的一档是 `qwen3.8-2.4t` 的 `h_split`（`rms_rel = 6.92%`，`max_abs_rel = 19.56%`）。
     逐 variant 的 `fit.n / rms_rel / max_abs_rel / dropped` 都写在
     [`results/costmodel/h20_ep8/op_*.json`](../results/costmodel/h20_ep8/) 里，可直接查阅。
   - 拆分首块 HBM 权重流（$\tau$）与后续块 L2 命中（$\tau_{x1}$）是必要的：未拆分时会在小块高上
     拟合出负 $\gamma$。当前拟合施加非负约束，系数均为物理正值。
2. **GPU 计时噪声与平局拐点**：
   - 尽管标定与验证均采用 CUDA Graph 重放、L2 清刷及多轮回文窗口取中位数，相邻块高（如 `g96` vs `g128`、`g192` vs `g240`）在切换拐点处的真实性能差往往很小，落在测量与预测噪声带内，因此平局附近可能选中次优邻档。已发布 H20 EP8 参考网格回执上，这一损失体现为 `geomean(模型/oracle)` 1.0008–1.0119、单格最大 regret 19.37%（`qwen3.5-397b` S=256 `zipf:1.5`，见 5.1）；留出集（发布门槛）上六模型最大 regret 0.15%–4.90%，全部 ≤5% 达标。
3. **跨驱动 / 预览版 PyTorch 下的设备名与 `hw_id` 规范化**：
   - `HardwareFingerprint`、`query_fingerprint` 与 `hwprobe` 会自动规范化原始驱动设备名（去除尾部空格、忽略 CUDA 环境下非 `gfx*` 的 `gcnArchName` 字段，并将未识别设备字符串映射为公开产品/架构名），确保生成的 `hw_id`（如 `sm103_nvidia_b300_148sm_ep4`、`sm100_nvidia_b200_152sm_ep2`、`sm90_nvidia_h20_78sm_ep8`、`gfx942_amd_instinct_mi308x_80cu_ep8`）与 `source.device` 字段始终保持公开、稳定与跨驱动一致。
4. **同步特征路径的流同步开销**：
   - 设 `WEAVE_COSTMODEL_SYNC=1`（等价于 `effective_lag=0`）时，当步读取全规约特征会触发一次流同步，对单层仅百余微秒的小模型（如 `qwen3.5-35b`）在纯 eager 模式下占比偏高。**默认的周期批量 + side-stream 异步路径已消除当步同步**（见 4.3）：非重算步直接返回缓存选参，重算步的提取与批量 `all_reduce`/D2H 也不在主流水关键路径上；代价是特征最多滞后 `RECOMPUTE_N=16` 步。生产部署也可启用 CUDA Graph，使重放期 Host 开销为 0。具体 µs 数值请用 `tests/bench_selector_overhead.py` 在本机实测。
5. **小专家数形状的多卡标定需保证多档活跃专家数 `a`**：
   - 当 $E / \text{world}$ 较小且 `rows/expert` 被全部候选 `BM` 整除时（例如 `qwen3.5-35b` EP2 下 $E/\text{world}=128$，若仅取单一 $a=128$，则 `experts` 与常数项共线、`k_tiles` 与 `rows` 共线，`fit_variant_features` 会将 $\tau$ 当作共线列置零），标定网格必须同时包含至少两个不同的合法活跃专家数（如 $a \in \{125, 128\}$），并将 `k_remote` 上限裁剪至 $\le K$。
6. **AMD MI308X（`gfx942` / CDNA3）成本模型运行时适配注意事项**：
   - **旋钮均为编译期宏，按内容哈希索引预编译 `.co`**：MI308X 的 EP8（`build_one.sh`）与 EP16（`build_port.py`）把全部 `WEAVE_*` 编译成 `-D` 宏，一组参数对应一个内容寻址的 `P.co` 镜像；运行时由 `weave_moe/mega/amd_co.py` 与 `amd_ep8.py` 按 `WeaveConfig` 索引并加载对应 `.co` 镜像。
   - **参数合法集存在入口差异**：`WEAVE_REG_PULL_BYTES=8192` **仅在 EP16 合法**，EP8 构建器只接受 `{0, 1024, 2048, 4096}`（传 `8192` 会直接报错退出）；同时 EP8 中由 `WEAVE_GEMM1_CONFIG` / `WEAVE_GEMM2_CONFIG` 指定的块高为上限（cap），固定 BM 标定需关闭自适应块高模式。
   - **运行时组件与探针**：MI308X EP8 端到端运行走仓内 `weave_moe/mega/amd_ep8.py` 与 `weave_moe/mega/hwprobe/mb.hip`（6 个参考模型的 EP8 标定 profile 已内置于 `weave_moe/mega/profiles/`）。
