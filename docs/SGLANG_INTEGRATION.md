# Weave 接入 SGLang 调研与架构设计文档

- **SGLang 调研基线**：官方 `main` 分支 Commit `4f705e351be792885ae82ac7689d2ef67d04aa10`（2026-12-01）
- **Weave 基线**：本仓库 `weave-moe` `0.1.0` 的公开 API（`weave_moe` 顶层门面）
- **目标平台**：NVIDIA B300（SM103，EP4）、NVIDIA H20（SM90，EP8）、AMD MI308X（CDNA3 `gfx942`，EP8）

---

## 第一部分：SGLang MoE 架构调研（基于官方 `main`）

### 1.1 `python/sglang/srt/layers/moe/` 核心抽象与后端接入机制

#### 1.1.1 `MoeA2ABackend`、`MoeRunnerBackend` 与运行时状态发布
1. **枚举与注册表**：
   - `MoeA2ABackend` 定义于 `python/sglang/srt/layers/moe/utils.py:36-110`，负责标识跨卡专家并行（EP）通信方式，内置选项包括 `NONE ("none")`、`DEEPEP ("deepep")`、`DEEPEP_V2 ("deepep_v2")`、`FLASHINFER ("flashinfer_nvlink_one_sided")`、`MEGAMOE ("megamoe")`、`FLASHINFER_MEGAMOE ("flashinfer_megamoe")`、`MOONCAKE`、`NIXL`、`MORI`、`PPLX`、`ASCEND_FUSEEP`、`ASCEND_OPS` 及 `CUSTOMIZED`。
   - `MoeRunnerBackend` 定义于 `python/sglang/srt/layers/moe/utils.py:271-294`（谓词方法位于 `_MoeRunnerBackendPredicates`，`utils.py:189-269`），标识单卡专家计算内核，内置 `AUTO`、`DEEP_GEMM`、`TRITON`、`FLASHINFER_TRTLLM`、`FLASHINFER_TRTLLM_ROUTED`、`FLASHINFER_CUTLASS`、`FLASHINFER_CUTEDSL`、`FLASHINFER_MXFP4`、`FLASHINFER_MEGAMOE`、`CUTLASS`、`MARLIN`、`AITER` 等。
   - 外部扩展注册接口：`register_moe_runner_backend_name` 与 `resolve_moe_runner_backend`（`utils.py:307-335`）允许在不修改枚举源码的前提下注册外部 `RegisteredMoeRunnerBackend`（`utils.py:296-304`）。
2. **进程级配置发布**：
   - Scheduler 或 Benchmark 子进程初始化时调用 `initialize_moe_config()`（`utils.py:556-599`），从已解析的只读配置包 `get_exec().moe`、`get_exec().overlap`、`get_spec()` 读取结果并写入进程内 `get_flags().moe`；推理与建层代码统一通过 `get_moe_a2a_backend()`（`utils.py:601-605`）和 `get_moe_runner_backend()`（`utils.py:608-612`）查询当前生效后端。

#### 1.1.2 `get_moe_impl_class` 与三段式 `FusedMoE` 执行流
1. **层实现类路由 `get_moe_impl_class`**：
   - 定义于 `python/sglang/srt/layers/moe/ep_moe/layer.py:300-324`。各模型稀疏块（如 `Qwen3MoeSparseMoeBlock`，`python/sglang/srt/models/qwen3_moe.py:260-269`；`DeepseekV2MoE`，`python/sglang/srt/models/deepseek_v2.py:771-786`）均通过该函数实例化 `self.experts`：
     - 若平台为 out-of-tree 插件且提供了自定义执行器，优先返回 `current_platform.get_moe_expert_executor_cls(context)`（`ep_moe/layer.py:306-309`）；
     - 若 `a2a_backend` 为 `deepep` / `deepep_v2` / `mooncake` / `nixl` / `mori`(v1) / `pplx`，返回 `DeepEPMoE`（`ep_moe/layer.py:315-323`）；
     - 其余所有情况（含 `none`、`megamoe`、`flashinfer_megamoe`、`flashinfer_nvlink_one_sided`、`mori_epv2`）返回基类 `FusedMoE`（`ep_moe/layer.py:311-312, 324`）。
   - 值得注意的是，在现代 SGLang 中，`DeepEPMoE.__init__`（`ep_moe/layer.py:99-150`）对 `deepep_v2`、`aiter`、启用 JIT DeepGEMM 的 `Fp8Config`、`mxfp4` 以及 BF16 `deep_gemm` 均会将 `self.deprecate_flag = True`，此时 `DeepEPMoE.forward_impl` 与 `run_moe_core` 直接转发至父类 `FusedMoE` 的标准三段式流程（`ep_moe/layer.py:228-232, 245-246`），仅对 Breakable CUDA Graph 包装一层 `eager_on_graph(True)` 节点（`ep_moe/layer.py:166-207`）。
2. **`FusedMoE` 三段式流水线（`dispatch -> run_moe_core -> combine`）**：
   - 定义于 `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:350-1950`：
     - **阶段 1（Dispatch）**：`FusedMoE.forward_impl`（`layer.py:1756-1771`）调用 `_dispatch_with_pre_quant`（`layer.py:1795-1814`）进而执行 `self.dispatcher.dispatch(hidden_states, topk_output)`，输出满足 `DispatchOutput` 协议的对象（`token_dispatcher/base.py:198-206`）。
     - **阶段 2（Expert Compute）**：`FusedMoE.run_moe_core`（`layer.py:1836-1841`）调用 `self.quant_method.apply(layer=self, dispatch_output=dispatch_output)`，由量化方法构造 `MoeQuantInfo` 并交由 `MoeRunner.run(dispatch_output, quant_info)`（`moe_runner/runner.py:192-266`）完成计算，返回 `CombineInput`（`token_dispatcher/base.py:294-302`）。
     - **阶段 3（Combine & Reduction）**：`FusedMoE.forward_impl`（`layer.py:1780-1793`）调用 `self.dispatcher.combine(combine_input)`；若 `self.reduce_results` 为真（常规模型设为 `False`，归约交由 `layer_boundary` 统一管理），再执行 TP `all_reduce`。
3. **`MoeRunner` 的两条内部执行路径**：
   - 定义于 `python/sglang/srt/layers/moe/moe_runner/runner.py:52-267` 与 `moe_runner/base.py:122-349`：
     - **融合算子池路径（`FusedOpPool`）**：通过 `@register_fused_func(a2a_backend_name, runner_backend_name)`（`moe_runner/base.py:161-185, 281-299`）注册。当 `(a2a_backend, runner_backend)` 命中池中函数且未启用 LoRA 时，`MoeRunner.run` 直接调用 `self.fused_func(dispatch_output, quant_info, self.config)` 返回 `CombineInput`（`moe_runner/runner.py:165-178, 195-196`），跳过前后置 permute。
     - **分离式 Core 路径（`PermuteMethodPool` + `MoeRunnerCore`）**：未命中融合算子时，依次执行 `pre_permute_func(dispatch_output, ...)` -> `runner_core.run(runner_input, ...)` -> `post_permute_func(runner_output, ...)`（`moe_runner/runner.py:236-266`），实现任意 Dispatcher 格式（`standard` / `deepep_normal` / `deepep_ll` / `deepep_v2` / `flashinfer`）与任意计算内核（`triton` / `deep_gemm` / `aiter` 等）的正交组合。

#### 1.1.3 DeepEP、DeepEP + DeepGEMM 以及现有融合 MegaMoE 的接入剖析
1. **DeepEP Dispatcher 接入**：
   - `create_moe_dispatcher`（`fused_moe_triton/layer.py:211-253`）在 `a2a_backend.is_deepep()` 时构造 `MaybeTboDeepEPDispatcher`（包装 `DeepEPDispatcher`，实现在 `token_dispatcher/deepep.py:181-1166`），通信组取 `get_parallel().tp_group.device_group`（`fused_moe_triton/layer.py:173-182`）。
   - `DeepEPBuffer.get_deepep_buffer`（`token_dispatcher/deepep.py:203-305`）按进程在 `get_resources().buffers["deepep_ep_state"]` 上分配单例 `deep_ep.Buffer`（自动处理 NVLink 与 RDMA/MNNVL fabric 缓冲区提示）。
   - `DeepEPMode`（`layers/moe/utils.py:344-372`）在 `auto` 模式下依据 `get_is_extend_in_batch()` 动态切换：Prefill/Extend 批次走 `DeepEPMode.NORMAL`（变长 All-to-All，输出 `DeepEPNormalDispatchOutput`，含 `num_recv_tokens_per_expert: List[int]`，`deepep.py:115-127`）；Decode 批次走 `DeepEPMode.LOW_LATENCY`（固定上限 IBGDA/NVLink 低延迟模式，输出 `DeepEPLLDispatchOutput`，含 `masked_m` 与 `expected_m`，`deepep.py:129-142`）。
2. **DeepEP + DeepGEMM 组合方式**：
   - 当 `moe_a2a_backend=deepep` 且 `moe_runner_backend=auto`（或显式 `deep_gemm`）时，`Fp8MoEMethod.is_deepgemm_moe_runner_backend_enabled`（`quantization/fp8.py:1678-1700`）与 `_resolve_moe_runner_backend`（`fp8.py:3240-3246`）自动选定 `MoeRunnerBackend.DEEP_GEMM` 并构造 `DeepGemmRunnerCore`（`moe_runner/deep_gemm.py:352-409`）。
   - 在 `moe_runner/deep_gemm.py` 中注册了针对 `DEEPEP_NORMAL` 与 `DEEPEP_LL` 的 pre/post permute 适配器：
     - `DEEPEP_NORMAL`（Prefill）：将按专家接收的激活对齐填充为 M-contiguous 布局（`use_masked_gemm=False`），调用 `deep_gemm_wrapper` 下的 `m_grouped_fp8_gemm_nt_contiguous` / `m_grouped_fp8_fp4_gemm_nt_contiguous` -> `silu_and_mul_contig_post_quant` -> `m_grouped_fp8_gemm_nt_contiguous`（`deep_gemm.py:410-550`），输出包装为 `DeepEPNormalCombineInput` 交回 `DeepEPDispatcher.combine`；
     - `DEEPEP_LL`（Decode）：保持 `[E_local, max_M, H]` 掩码张量布局（`use_masked_gemm=True`），直接调用可被 CUDA Graph 捕获的 `m_grouped_fp8_gemm_nt_masked` -> `silu_and_mul_masked_post_quant` -> `m_grouped_fp8_gemm_nt_masked`（`deep_gemm.py:399-408`），输出包装为 `DeepEPLLCombineInput` 交回 `DeepEPDispatcher.combine`。
3. **SGLang 现有两套融合 MegaMoE 接入对比**：
   - **`megamoe`（`layers/moe/mega_moe.py:1-944`、`mega_moe_sm90.py:1-149`）**：强耦合于具体模型类（`DeepseekV2MoE`、`Qwen3MoeSparseMoeBlock:323-324, 378-420`），在模型 `forward` 中绕开 `FusedMoE` 直接调用 `sgl-deep-gemm` 的 `deep_gemm.fp8_fp4_mega_moe` / `deep_gemm.fp8_mega_moe`。缺点是每支持一个新模型家族都需侵入修改 `models/*.py`。
   - **`flashinfer_megamoe`（`layers/moe/flashinfer_megamoe.py:1-753`）**：采用**模型无关（Model-Agnostic）**设计：`create_moe_dispatcher` 返回直通 `StandardDispatcher`（`fused_moe_triton/layer.py:219-233`），`_keeps_global_expert_ids` 保留全局专家 ID（`token_dispatcher/standard.py:96-105`），通过 `@register_fused_func("flashinfer_megamoe", "flashinfer_megamoe")`（`flashinfer_megamoe.py:662`）在标准 `FusedMoE.run_moe_core` 内调用融合大核，并令 `post_experts_output_is_complete` 返回 `True`（`layers/moe/utils.py:880`）省去层后归约，无需逐模型改写 `forward`。

---

### 1.2 Server Args 开关声明与解析机制

1. **CLI 字段声明**：
   - SGLang 将 `ServerArgs` 拆分为 `arg_groups/fields/` 下的 `msgspec.Struct` 子命名空间：
     - `--moe-a2a-backend` 与 `--moe-runner-backend` 定义于 `ExecMoe`（`python/sglang/srt/arg_groups/fields/exec_.py:972-1035`）；
     - 投机解码对应的 `--speculative-moe-a2a-backend` 与 `--speculative-moe-runner-backend` 定义于 `SpecConfig`（`python/sglang/srt/arg_groups/fields/spec.py:204-230`）；
     - 公共候选列表 `MOE_RUNNER_BACKEND_CHOICES` 与 `MXFP8_MOE_RUNNER_BACKEND_CHOICES` 位于 `python/sglang/srt/arg_groups/choices.py:203-235`；字段展平顺序登记在 `python/sglang/srt/arg_groups/field_order.py:281, 302`。
   - 运行时环境变量统一在 `python/sglang/srt/environ.py` 的 `Envs` 类中以类型安全描述符（`EnvBool` / `EnvInt` / `EnvStr`）声明。
2. **多阶段参数决议（Resolution Pipeline）**：
   - 在 `ServerArgs.__post_init__` 期间，通过 `resolving_view` / `declare_resolution` / `run_post_process_pass` 执行确定性推导：
     - `_A2A_EP_SPANNING_BACKENDS` 与 `_a2a_ep_size`（`python/sglang/srt/arg_groups/overrides.py:1951-1994`）：凡属于跨卡 A2A 的后端，自动将 `ep_size` 设为 `tp_size`；
     - `_a2a_fusion_adjustments` 与 `_moe_runner_fusion_disable`（`overrides.py:1905-1947`）：对不支持共享专家融合的后端自动置 `disable_shared_experts_fusion=True`；
     - `_speculative_moe_runner_default`（`overrides.py:2006-2030`）：处理主模型与 MTP/EAGLE 草稿模型之间的 MoE 后端继承或隔离；
     - `handle_moe_kernel_config` 与 `handle_a2a_moe`（`python/sglang/srt/arg_groups/moe_hook.py:69-178, 373-714`）及 `handle_mega_moe`（`python/sglang/srt/arg_groups/mega_moe_hook.py:25-100, 404-421`）：完成硬件架构校验、`moe_runner_backend` 联动决议（如 `auto -> flashinfer_megamoe / deep_gemm`）、单机 NVSHMEM 环境变量安全默认值（`moe_hook.py:438-453`）以及预填充/解码 Token 容量预算校验（`mega_moe_hook.py:251-402`）。

---

### 1.3 权重加载与 `process_weights_after_loading`

1. **参数创建与分片加载**：
   - `FusedMoE.__init__`（`fused_moe_triton/layer.py:453-479`）计算本 rank 负责的本地路由专家数 `_num_local_routed = _num_global_routed // storage_ep_size` 与每分区中间维 `intermediate_size_per_partition = intermediate_size // moe_tp_size`（当 `ep_size == tp_size` 时 `moe_tp_size == 1`）。
   - 调用 `self.quant_method.create_weights(...)`（`layer.py:608-621`）在层上注册 `w13_weight`、`w2_weight` 及对应的 scale 参数，并挂载 `FusedMoE.weight_loader` 或 `weight_loader_fused`（`layer.py:784-1705`）。
   - 加载器根据全局 `expert_id` 过滤非本 EP rank 专家，并按 `shard_id ∈ {"w1", "w3", "w2"}` 将 `gate_proj (w1)` 与 `up_proj (w3)` 拼入 `w13_weight`：默认顺序为 `[Gate, Up]`，仅当 `quant_method.load_up_proj_weight_first == True`（如 TRT-LLM / FlashInfer CUTLASS 布局，`layer.py:884-894`、`quantization/modelopt_quant.py:3253-3261`）时交换为 `[Up, Gate]`。
2. **加载后权重变换 `process_weights_after_loading`**：
   - 模型权重拷贝完成后，`model_loader/loader.py`（如 `:939, 1145, 1353, 1584, 1702, 2560, 3207, 3499`）对每个含 `quant_method` 的子模块调用 `quant_method.process_weights_after_loading(module)`：
     - **`Fp8MoEMethod`**（`python/sglang/srt/layers/quantization/fp8.py:1631-3065`）：
       - Block-FP8（通常 `weight_block_size = [128, 128]`）：加载 `float8_e4m3fn` 权重 `[E_local, 2I, H]` / `[E_local, H, I]` 与 `float32` `w13_weight_scale_inv [E_local, 2I/128, H/128]` / `w2_weight_scale_inv [E_local, H/128, I/128]`；在 `:2568-2589` 若使用 DeepGEMM runner 则调用 `requant_block_scale_ue8m0_for_deepgemm` 将 scale 重采样为 UE8M0 打包整数；在 ROCm `gfx942` 上则通过 `normalize_e4m3fn_to_e4m3fnuz`（`:2428-2450`）转为 `float8_e4m3fnuz`；
       - MXFP8（`use_mxfp8=True`，`[1, 32]`）：加载或在线量化为 `float8_e4m3fn` 权重 + `uint8` UE8M0 scale（`:2401-2422, 2617-2891`）；
       - FP4 专家（`is_fp4_expert=True`）：加载打包 `int8` E2M1 权重 + per-32 scale（`:1809-1827, 1899-1925, 2505-2558`）。
     - **`ModelOptNvFp4FusedMoEMethod`**（`python/sglang/srt/layers/quantization/modelopt_quant.py:2449-3252`）：
       - 持有 `uint8` 打包 E2M1 权重 `[E_local, 2I, H/2]` / `[E_local, H, I/2]`、`float8_e4m3fn` per-16 block scale `w13_weight_scale` / `w2_weight_scale`、每专家全局二级缩放 `w13_weight_scale_2` / `w2_weight_scale_2` 及静态输入缩放 `w13_input_scale` / `w2_input_scale`；
       - 在 `:2967-2988` 预计算 `g1_alphas`、`g1_alphas_up`、`g2_alphas`、`w13_input_scale_quant (1 / w13_input_scale)` 与 `w2_input_scale_quant (1 / w2_input_scale)`。
     - **`Mxfp4MoEMethod`**（`python/sglang/srt/layers/quantization/mxfp4.py:349-701`）：
       - 持有 `uint8` E2M1x2 权重与 `uint8` E8M0 per-32 scale；在 `:642-700` 对 DeepGEMM/MegaMoE 路径将 `uint8` 视图转为 `int8` 并经 `transform_sf_into_required_layout` 生成 TMA 对齐的打包 UE8M0 `int32` scale。
     - **`UnquantizedFusedMoEMethod`**（`python/sglang/srt/layers/quantization/unquant.py:1339-1531`）：
       - 持有连续 `bfloat16`（或 `float16`）张量 `w13_weight [E_local, 2I, H]` 与 `w2_weight [E_local, H, I]`。
3. **KV Cache 划分前的静态缓冲区预分配**：
   - `ModelRunner.initialize_model`（`python/sglang/srt/model_executor/model_runner.py:867`）在全部权重后处理完毕、KV Cache 容量测算之前调用 `allocate_mega_moe_buffers(self.model)`，确保跨卡对称通信缓冲区计入模型固定显存开销，避免运行期挤占 KV Cache 触发 OOM。

---

### 1.4 CUDA Graph 捕获机制

1. **捕获生命周期与顺序**：
   - `ModelRunner.init_cuda_graphs`（`python/sglang/srt/model_executor/model_runner.py:1328-1381`）调用 `capture_cuda_graphs`（`python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py:411-473`）：
     1. 先构造 `EagerRunner(model_runner, run_warmup=...)`（`cuda_graph_setup.py:436`），在非捕图态运行一次 warmup forward，完成 JIT 编译与持久化工作区初始化；
     2. 按配置执行 `capture_prefill_graph`（`cuda_graph_setup.py:444-446, 495-620`）：默认 `disabled`（直接路由至 `eager_runner`），可选 `breakable` 或 `tc_piecewise`；`arg_groups/cuda_graph_hook.py:223-234` 维护了允许 `breakable` prefill 图的 `moe_a2a_backend` 校验列表；
     3. 执行 `capture_decode_graph` -> 构造 `DecodeCudaGraphRunner`（`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:278-500`）。
2. **Decode 分桶录制与重放约束**：
   - `DecodeCudaGraphRunner` 生成递减捕获批大小列表 `self.capture_bs`（如 `[1, 2, 4, 8, 16, 24, 32, ...]`，`decode_cuda_graph_runner.py:440-445`），每个 `bs` 切片同一组固定设备地址的输入输出静态张量并在捕获流中进入 `with torch.cuda.graph(...)`。
   - 捕获期间 `torch.cuda.is_current_stream_capturing()` 与 `get_is_capture_mode()` 为真：
     - **严禁任何 Host-Device 同步**（如 `.item()`、`.tolist()`、布尔索引或 `.all()` 断言，参见 `flashinfer_megamoe.py:80-120` 对 `pack_ue8m0_to_int` 的补丁说明）；
     - **严禁首次触发阻塞式 `symm_mem.rendezvous` 或进程组 `barrier`**（必须在 warmup 或 `initialize_model` 阶段提前建好对称内存）；
     - 捕获进图的 Kernel 指针、Grid/Block 维度、共享内存大小及 TMA TensorMap 均被固化，重放时按当前批大小向上取整到最近的 `capture_bs` 桶并在设备端直接重放。
   - 对于 `tc_piecewise` 图模式，`FusedMoE.forward`（`fused_moe_triton/layer.py:1717-1750`）通过注册自定义算子 `moe_forward_piecewise_cuda_graph_impl`（`layer.py:2008-2052`）将 MoE 层切出图分段或整体入图。

---

### 1.5 TBO / DP-Attention 与 EP 的关系

1. **并行维度与进程组拓扑（`parallel_state.py:2972-3060`）**：
   - 全局 TP 组宽度 `tp_size` 在 Attention 与 MoE 两侧拥有相互独立的分解：
     - Attention 侧：`attn_dp_size × attn_cp_size × attn_tp_size = tp_size`；
     - MoE 侧：`moe_dp_size × moe_ep_size × moe_tp_size = tp_size`。
   - 当选用 `_A2A_EP_SPANNING_BACKENDS` 中的任一后端时（`arg_groups/overrides.py:1951-1994`），`ep_size` 被自动设为 `tp_size`，故 `moe_ep_size = tp_size, moe_tp_size = 1, moe_dp_size = 1`，此时 `_MOE_EP` 直接复用 `_TP` 组（`parallel_state.py:3008-3009`）。
2. **`layer_boundary` 下的 DP-Attention 与纯 TP+EP 数据流统一性**：
   - `is_moe_input_scattered_across_dp_ranks()`（`layers/moe/utils.py:819-825`）在 `not get_moe_a2a_backend().is_none()` 时恒为 `True`，使 `layer_boundary/factories.py:122-130` 的 `_ffn_on_rank_rows(sparse=True, ...)` 为 `True`：
     - **开启 `--enable-dp-attention`（如 `--tp 4 --dp 4 --enable-dp-attention`）**：`attn_tp_size = 1, attn_dp_size = 4, moe_ep_size = 4`。每个 rank 在 Attention 和 MoE 入口均只持有自己的 DP 分片 token `S_rank`。注意：**Prefill/Extend 阶段不同 DP rank 的 `S_rank` 可以互不相同，空闲 rank 甚至为 `0`（`ForwardMode.IDLE`）**；而在 Decode CUDA Graph 阶段，`require_mlp_tp_gather()`（`layers/dp_attention.py:1369-1433`）为 MegaMoE 类后端返回 `True`（仅启用 DP 计数同步与 `max(global_num_tokens)` 统一图分桶，并不真正 gather 激活，见 `:1401-1414`），从而保证所有 EP rank 始终重放同一规格的 Decode CUDA Graph。
     - **未开启 `--enable-dp-attention`（纯 TP+EP，如 `--tp 4`）**：`attn_dp_size = 1, attn_tp_size = 4, moe_ep_size = 4`。SGLang 默认将批大小对齐到 `attn_tp_size` 的整数倍（`layer_boundary/layout.py:87-96`）；`attn_boundary.finish` 与 `ffn_boundary.prepare` 自动把 Attention 的部分和通过 `ATTN_TP` `reduce-scatter` 切分为每卡等长的 `S / 4` 本地 token 送入 MoE；MoE 经跨卡 A2A Combine 直接产出完整的本地分片 `[S / 4, H]`（只要 `post_experts_output_is_complete` 返回 `True`，`layers/moe/utils.py:859-880` 即跳过一切层后 EP/TP `all_reduce`），下一层 Attention 入口再执行 `ATTN_TP` `all-gather`。
3. **TBO（Two-Batch Overlap）与融合大核的关系**：
   - TBO（`python/sglang/srt/batch_overlap/two_batch_overlap.py:1-260`）通过模型层暴露的钩子 `op_dispatch_a -> op_dispatch_b -> op_experts -> op_combine_a -> op_combine_b`（如 `models/qwen3_moe.py:445-483`）将单步拆成两个子批次，在两条 CUDA Stream 上交错执行批次 A 的 DeepEP 通信与批次 B 的 GEMM 计算。
   - Weave 与 `megamoe`、`deepep_v2` 相同：单 Kernel 内部已经在 SM/Warp 空间与时间维度上把跨卡拉取（Dispatch）、GEMM1、GEMM2 与跨卡写回归约（Scatter/Combine）流水重叠，无需拆成两个子批即可掩盖通信延迟，也不暴露 `dispatch_a/combine_a` 异步句柄；因此在参数校验阶段与 `--enable-two-batch-overlap` / `--enable-single-batch-overlap` 互斥（对齐 `arg_groups/mega_moe_hook.py:34-40` 与 `moe_hook.py:518-523`）。

---

## 第二部分：Weave 接入 SGLang 总体设计

### 2.1 包名冲突消解与独立打包方案（`weave_moe`）

Weave 源自 DeepGEMM 分支演进，而 SGLang 自身强依赖官方/定制 `deep_gemm`（`sgl-deep-gemm` / `sgl_kernel`）用于 MLA Indexer、Dense FP8 Linear 以及 DeepEP 分离式 Grouped GEMM。为实现 **同一 Python 进程内 `import deep_gemm` 与 `import weave_moe` 100% 零冲突共存**，设计如下四层隔离：

| 隔离维度 | 原 Weave 实现 | 独立打包后（`weave_moe`） | 共存保障机制 |
|---|---|---|---|
| **PyPI 发行版与顶层包名** | `deep_gemm` | 发行版 `weave-moe`（`0.1.0`），模块名 `weave_moe` | `pyproject.toml` / `setup.py` `name='weave-moe'`，源码目录由 `deep_gemm/` 迁移为 `weave_moe/`，全部内部导入改为 `weave_moe.*` |
| **C++ PyBind11 扩展** | `deep_gemm._C` | `weave_moe._C` | Python `dlopen` 默认使用 `RTLD_LOCAL`，`weave_moe._C.so` 与 `deep_gemm._C.so` 的 `deep_gemm::*` / `deep_jit::*` C++ 符号表完全隔离；ROCm/CPU 环境惰性加载 `_C` 绝不阻塞导入 |
| **NVRTC / NVCC JIT 头文件路径** | `<pkg>/deep_gemm/include` | `<pkg>/weave_moe/include` | `weave_moe/__init__.py` 调用 `_C.init(pkg_dir, cuda_home)`；`csrc/runtime/jit.hpp` 将 `-I <pkg>/weave_moe/include` 传给独立 `nvcc` 子进程，与外部 `deep_gemm/include` 完全隔离 |
| **磁盘缓存与环境变量命名空间** | 前缀 `"DG"`（`~/.deep_gemm/cache`，`DG_JIT_CACHE_DIR`） | 前缀 **`"WEAVE_JIT"`**，统一默认缓存根目录 **`~/.cache/weave_moe/`**（`jit/`、`amd_co/`、`costmodel/`） | 在 `weave_moe/__init__.py` 初始化 `_C.init` 前默认注入 `WEAVE_JIT_CACHE_DIR = ~/.cache/weave_moe/jit`，彻底杜绝与 SGLang `deep_gemm` 混用 cubin 缓存 |

**随包分发的完整资产清单（`setup.py` `package_data` + `CustomBuildPy`）**：
- `weave_moe/include/deep_gemm/**/*`（SM100/SM103、SM90、MI308X 全部 `.cuh` / `.hip` / `.py` / `.sh` 及 AMD EP8 runtime/IPC C++ 源码）
- `weave_moe/include/cute/**/*` 与 `weave_moe/include/cutlass/**/*`（编译/构建 wheel 时从 `third-party/cutlass/include` 拷入）
- `weave_moe/csrc/**/*`、`weave_moe/mega/hwprobe/*.{cu,hip}`（供 L0 `hwprobe` 与诊断工具离线/在线编译）
- ROCm 兼容：在 `setup.py` 中自动检测 `torch.version.hip`：CUDA 环境编译 `weave_moe._C` 扩展；ROCm 环境跳过 CUDA `_C` 构建，由 `weave_moe/__init__.py` 提供延迟占位模块并启用 `Gfx942Ep8Buffer` + `AMDEP8Runtime`。

---

### 2.2 SGLang 接入点设计：模型无关的直通 Dispatcher + Fused Runner

#### 2.2.1 形态选择与架构图
Weave 将 **Dispatch + GEMM1 + SwiGLU + GEMM2 + Combine** 融合在单个持久化大核内，因此不能只当半边的 `BaseDispatcher`，也不能只当消费本地重排激活的普通 `MoeRunnerCore`。对比 SGLang 现有的两种形态（逐模型硬编码的 `megamoe` vs 模型无关的 `flashinfer_megamoe`），我们选择 **“模型无关直通 `StandardDispatcher` + `@register_fused_func('weave', 'weave')`”** 架构：

```mermaid
flowchart LR
    A["DecoderLayer (Qwen3 / DeepSeek / MiniMax / ...)"] --> B["ffn_boundary.prepare<br/>(DP 本地分片 / 纯 TP 自动 Reduce-Scatter)"]
    B --> C["Router Gate + TopK<br/>输出全局专家 ID (0..E-1)"]
    C --> D["FusedMoE.forward_impl"]
    subgraph FusedMoE["FusedMoE (标准三段式接口，零模型文件侵入)"]
        D --> E["StandardDispatcher.dispatch<br/>(skip_local_expert_mapping=True 直通)"]
        E --> F["FusedOpPool: ('weave', 'weave')<br/>1. 激活量化写入 SymmBuffer<br/>2. Cost Model L2/静态选参<br/>3. Weave 融合大核 (Dispatch+GEMM1+GEMM2+Combine)"]
        F --> G["StandardDispatcher.combine<br/>(零拷贝直通返回 y)"]
    end
    G --> H["ffn_boundary.finish<br/>(post_experts_output_is_complete=True，跳过 All-Reduce)"]
```

#### 2.2.2 具体接入触点清单
1. **命令行开关（默认关闭，不影响现有任何路径）**：
   - `MoeA2ABackend`（`layers/moe/utils.py`）新增 `WEAVE = "weave"` 及 `.is_weave()`；
   - `MoeRunnerBackend`（`layers/moe/utils.py`）新增 `WEAVE = "weave"` 及 `.is_weave()`；
   - `ExecMoe.moe_a2a_backend`（`arg_groups/fields/exec_.py`）与 `MOE_RUNNER_BACKEND_CHOICES` / `MXFP8_MOE_RUNNER_BACKEND_CHOICES`（`arg_groups/choices.py`）加入 `"weave"`；
   - 支持双向联动与别名：用户只需传 `--moe-a2a-backend weave`（当 `--moe-runner-backend` 为默认 `auto` 时自动解析为 `"weave"`），或传 `--moe-runner-backend weave`（当 `--moe-a2a-backend` 为 `none` 时自动联动开启 `moe_a2a_backend="weave"`）。
   - `environ.py` 新增可选控制环境变量：
     - `SGLANG_WEAVE_MAX_TOKENS_PER_RANK`（默认 `0`，自动按 `chunked_prefill_size` 与 `cuda_graph_max_bs` 推导）；
     - `SGLANG_WEAVE_PRECISION`（默认 `"auto"`，跟随模型量化配置自动选择 `fp8xfp4` / `fp4xfp4` / `fp8xfp8` / `bf16`，亦可强制指定如 `fp8xfp4` 将 FP8 专家权重量化为 MXFP4）；
     - `SGLANG_WEAVE_DECODE_BACKEND`（`"weave"` 默认 | `"fallback"` 解码回退常规路径）；
     - `SGLANG_WEAVE_STRICT`（默认 `False`，不支持的层平滑回退并告警；设为 `True` 则直接抛异常）。
2. **并行拓扑与层边界对接**：
   - `_A2A_EP_SPANNING_BACKENDS`（`arg_groups/overrides.py:1951`）加入 `"weave"`，自动令 `ep_size = tp_size`；
   - `_a2a_fusion_adjustments`（`overrides.py:1939`）在 `"weave"` 下默认设 `disable_shared_experts_fusion = True`（独立共享专家如 DeepSeek-V3/V4 走各自的高效复制线性层并在层末相加），避免全局专家槽位与 EPLB 冲突；
   - `_default_speculative_a2a_backend` / `_default_speculative_moe_runner_backend`（`layers/moe/utils.py:540-554`）与 `_speculative_moe_runner_default`（`overrides.py:2023`）：草稿模型默认回退至 `"none"` / `"auto"`，防止未量化 MTP 层误入量化配置；
   - `create_moe_dispatcher`（`fused_moe_triton/layer.py:216`）与 `_keeps_global_expert_ids`（`token_dispatcher/standard.py:96`）加入 `is_weave()`；
   - `post_experts_output_is_complete`（`layers/moe/utils.py:880`）加入 `or a2a.is_weave()`；
   - `require_mlp_tp_gather`（`layers/dp_attention.py:1410`）加入 `or moe_a2a_backend.is_weave()`，确保 DP-attention 下 Decode CUDA Graph 所有 EP rank 严格锁定同一 `bs` 桶；
   - `cuda_graph_hook.py:226` 白名单加入 `"weave"`。
3. **核心模块集中封装**：
   - 新建 `python/sglang/srt/layers/moe/weave_moe_backend.py`，集中管理：对称内存池化与预分配、四种量化方法的权重加载后转换、输入激活量化打包、CUDA Graph / Eager 分支调度、Cost Model 查找告警以及单层不支持回退，使对 SGLang 既有文件的改动保持在极小、清晰的钩子调用（符合上游 PR 规范）。

---

### 2.3 权重格式转换与显存占用分析

设本 rank 负责的本地路由专家数为 $E_r = E / \text{EP}$，隐藏维为 $H$，专家中间维为 $I$。所有转换均在 `process_weights_after_loading(layer)` 内按专家或分批流式完成，并通过 `copy_or_rebind_param` **原位替换原权重张量**，转换完成后释放临时张量，做到**零双份常驻权重**。

| SGLang 源权重格式（QuantMethod） | 目标硬件 | Weave 目标精度与 Buffer | 加载时具体转换步骤 | 常驻权重+Scale 显存（每专家） | 相对源格式显存变化 |
|---|---|---|---|---:|---:|
| **Block-FP8 `(128, 128)` / MXFP8 `(1, 32)`**<br>`Fp8MoEMethod`<br>(`w13`: `e4m3fn [E_r, 2I, H]`, `scale_inv`: `fp32 [E_r, 2I/128, H/128]` 或 `u8 [E_r, 2I, H/32]`) | **B300 (SM10x)**<br>默认无损模式 | `fp8xfp4` 后端（FP8-E4M3 权重子模式）<br>`SymmBuffer(mma_type='fp8xfp8')` | 1. 若为 `(128,128)` FP32 scale：按 `(1, 32)` 块重算 `amax / 448` 向上取整为 2 的幂次 UE8M0（`ceil_to_ue8m0`）并重缩放 FP8 权重（保持数值精确）；若已为 MXFP8 UE8M0 则直接转 FP32 2 的幂次；<br>2. 调用 `weave_moe.transform_sf_into_required_layout(..., recipe=(1, 32))` 打包为 TMA 对齐 MN-major `int32`；<br>3. 调用 `weave_moe.transform_weights_for_mega_moe` 对 `w13` 做 `gran=8` `[Gate, Up]` 交错并对 `w13_sf, w2_sf` 做 UTCCP `4×32` 转置。 | $3HI \times 1\text{ B} + \frac{3HI}{32}\text{ B} = \mathbf{3.09375\,HI}$ | **+3.1%**（仅 `(1,32)` UE8M0 scale 增量，精度 `cos > 0.999`） |
| **Block-FP8 -> MXFP4（可选压缩）** 或 **原生 MXFP4**<br>`Mxfp4MoEMethod` / `Fp8MoEMethod(is_fp4_expert=True)` | **B300 (SM10x)** | `fp8xfp4` 后端（E2M1 权重）<br>`SymmBuffer(mma_type='fp8xfp4')` | 1. 原生 MXFP4：`uint8` E2M1x2 `.view(int8)`，`uint8` E8M0 `(<<23).view(fp32)`；若从 FP8/BF16 转则反量化后调用 `per_token_cast_to_fp4(..., use_ue8m0=True, gran_k=32)`；<br>2. `transform_sf_into_required_layout(..., recipe=(1, 32))` + `transform_weights_for_mega_moe`（`gran=8` 交错 + UTCCP 转置）。 | $3HI \times 0.5\text{ B} + \frac{3HI}{32}\text{ B} = \mathbf{1.59375\,HI}$ | 原生 MXFP4：**0%**<br>自 FP8 转换：**-46.9%** |
| **ModelOpt NVFP4**<br>`ModelOptNvFp4FusedMoEMethod`<br>(`w13`: `u8 [E_r, 2I, H/2]`, `scale`: `e4m3fn [E_r, 2I, H/16]`, `g1/g2_alphas`) | **B300 (SM10x)** | `fp4xfp4`（NVFP4）<br>`SymmBuffer(mma_type='fp4xfp4')` | 1. `load_up_proj_weight_first=False` 保持 `[Gate, Up]` 逻辑行序，权重 `.view(int8)`；<br>2. 将 `[E_r, N, K/16]` 的 `e4m3fn` scale `.view(int32)` 得 `[E_r, N, K/64]`，转为 MN-major stride `(N*(K//64), 1, N)`；<br>3. `transform_weights_for_mega_moe` 做 `gran=8` 交错 + UTCCP `4×32` 转置；<br>4. 保存 `l1_alphas = stack([g1_alphas, g1_alphas_up], dim=1) [E_r, 2]`、`l2_alphas = g2_alphas [E_r]`、`a2_scales = w2_input_scale_quant.expand(E_r) [E_r]`。 | $3HI \times 0.5\text{ B} + \frac{3HI}{16}\text{ B} = \mathbf{1.6875\,HI}$ | **0%**（与 ModelOpt NVFP4 完全等大） |
| **未量化 BF16**<br>`UnquantizedFusedMoEMethod`<br>(`w13`: `bf16 [E_r, 2I, H]`, `w2`: `bf16 [E_r, H, I]`) | **B300 (SM10x)** | `bf16`<br>`SymmBuffer(mma_type='bf16xbf16')` | 调用 `weave_moe.transform_weights_for_mega_moe(w13, w2)`：逐专家对 `w13` 执行 `gran=8` Gate/Up 行交错，`w2` 保持原张量不变。 | $3HI \times 2\text{ B} = \mathbf{6.0\,HI}$ | **0%** |
| **Block-FP8 `(128, 128)`**（或 BF16 在线分块量化为 FP8）<br>`Fp8MoEMethod` | **H20 (SM90)** | `fp8xfp8`<br>`SM90SymmBuffer` | 保持 FP32 `(128, 128)` scale 原样不动（WGMMA 直接读取自然 MN-major 布局，无需 UTCCP 转置）；调用 `transform_weights_for_mega_moe_sm90` 仅对 `w13` 做 `gran=8` 交错。 | $3HI \times 1\text{ B} + \frac{3HI}{16384}\times 4\text{ B} \approx \mathbf{3.0007\,HI}$ | **0%** |
| **Block-FP8 `(128, 128)` (`e4m3fnuz`)**<br>`Fp8MoEMethod` | **MI308X (`gfx942`)** | `fp8xfp8`<br>`Gfx942Ep8Buffer` | SGLang 加载后已将 `e4m3fn` 归一化为 `float8_e4m3fnuz` + `fp32 [E_r, N/128, K/128]` scale；`AMDEP8Runtime` 执行 CK `shuffle_weight_16x16` 预洗牌并缓存。 | $\approx \mathbf{3.0007\,HI}$ | **0%** |

**运行期输入激活准备（Pre-Dispatch Quantization，CUDA Graph 捕获安全）**：
- **SM10x `fp8xfp4`**：对 `hidden_states [T, H]` 按 `gran_k=32` 执行无同步 `per_token_cast_to_fp8(..., use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)` 直接写入 `buf.x[:T]` 与 `buf.x_sf[:T]`（或复用 CUDA/Triton 融合量化核消除中间张量分配）；`topk_ids.to(int64)` 写入 `buf.topk_idx[:T]`，`topk_weights.to(fp32) * rsf` 写入 `buf.topk_weights[:T]`。
- **SM10x `fp4xfp4`（NVFP4）**：将 `hidden_states * w13_input_scale_quant` 按 `gran_k=16` 量化为打包 E2M1 `uint8` + 打包 E4M3 `int32` 写入 `buf.x[:T]`、`buf.x_sf[:T]`。
- **SM10x `bf16`**：直接 `buf.x[:T].copy_(hidden_states)`。
- **SM90 `fp8xfp8`**：按 `gran_k=128` 量化为 `float8_e4m3fn` + `float32` scale（复用 `sglang_per_token_group_quant_fp8` 或无同步 PyTorch 算子）写入 `buf.x[:T]`、`buf.x_sf[:T]`。
- **MI308X `fp8xfp8` EP8**：按 `gran_k=128` 量化为 `float8_e4m3fnuz` + `float32` scale 写入 `buf.x[:T]`、`buf.x_sf[:T]`，`topk_ids.to(int32)` 写入 `buf.topk_idx[:T]`。

---

### 2.4 对称内存 / 通信 Buffer 分配与进程组对接

1. **进程组对接**：
   - 直接获取 `ep_group = get_parallel().moe_ep_group.device_group`（`torch.distributed.ProcessGroup`）。
   - 单卡 `EP == 1` 时，`SymmBuffer` / `SM90SymmBuffer` 内部自动退化为普通 `torch.empty`（无 `symm_mem` 开销，`weave_moe/mega/__init__.py:69-75`）；
   - 多卡 `EP > 1` 时，NVIDIA 平台调用 `torch.distributed._symmetric_memory.empty` + `symm_mem.rendezvous(buffer, group=ep_group)` 建立 NVLink P2P 对称地址表 `handle.buffer_ptrs`；MI308X EP8 平台通过 `libep8_ipc_driver.so` 的 `MaxIpcArena` 交换 HIP IPC 句柄。
2. **跨层单池共享（Layer-Shared Buffer Pool）**：
   - 在同一 Transformer 前向中，各 MoE 层严格串行执行，且每步 Kernel 出口均带有跨卡完成屏障。
   - 因此，我们以键 `(id(ep_group), E, max_tokens_per_rank, K, H, I, buf_mma_type, activation)` 在进程级字典 `_WEAVE_BUFFER_POOL` 中缓存缓冲区：**全模型几十层 MoE 共享唯一一个 `SymmBuffer` 实例**。
   - 以 Qwen2-57B-A14B（`E=64, K=8, H=3584, I=2560`）EP4、`max_tokens_per_rank=4096` 为例，28 层 MoE 共用一个 `SymmBuffer`。
3. **预分配时机与容量计算**：
   - 在 `ModelRunner.initialize_model`（`model_runner.py:867`）中紧随 `allocate_mega_moe_buffers(self.model)` 调用 `allocate_weave_moe_buffers(self.model)`：
     - 遍历模型中所有启用 Weave 的 `FusedMoE` 层，在 KV Cache 测算和 CUDA Graph 捕获**之前**完成 `SymmBuffer` 分配、`zero_()`、`ep_group.barrier()` 与 `torch.cuda.synchronize()`；
     - `max_tokens_per_rank` 直接取 SGLang 已发布的调度上界 `cutedsl_moe_max_num_tokens()`（= `max(max_prefill_tokens, decode_graph_max_bs * tokens_per_req)`，与 `flashinfer_megamoe` 同源），或由 `SGLANG_WEAVE_MAX_TOKENS_PER_RANK` 覆盖；`SymmBuffer` 内部再向上对齐到内核粒度。读不到就报错，不猜。
     - **运行期超容量不分块、不回退**：launch 处 `assert num_tokens <= cap` 并提示调小 `--chunked-prefill-size` / `--max-prefill-tokens`。分块会让各 rank 的 kernel 启动次数不一致而挂死。
4. **并行形态要求**：`--attention-data-parallel-size == --tp-size`（attention DP + expert EP）。kernel 把每个 token 的结果合回源 rank，且 `post_experts_output_is_complete()` 为 True 会跳过 post-experts all-reduce；TP attention 下各 rank 持有相同 token，结果会是部分和。该约束在 `handle_a2a_moe` 里断言，与 `flashinfer_megamoe` 一致。

---

### 2.5 CUDA Graph 兼容与在线选参协同方案

Decode 阶段运行在 CUDA Graph 内，捕获时 Kernel 函数指针、Grid/Block 配置、共享内存布局与 TMA 描述符均被固化，不可能在图重放期间由 Host 动态重编或切换 cubin。我们采用 **“Prefill 在线按路由动态选参 + Decode 按批大小分桶静态模型选参 + 图内 CTA-0 设备端微调 + 可选解码回退”** 的完整分层设计：

1. **Prefill / Extend（Eager 模式 —— L2 在线按步路由选参）**：
   - Prefill 走 `EagerRunner`，`torch.cuda.is_current_stream_capturing() == False`。
   - SGLang 调用 `weave_mega_moe(..., site=layer.layer_id, num_global_tokens=<全局 token 总数>)`。统一运行时（`weave_moe/mega/selector.py`）使用周期批量选参（`periodic.PeriodicEngine` + `features.BatchedFeaturePipeline`）+ 跨卡先一致协议（`agreement.agree`）+ 显式不可变 `WeaveConfig`：
     - 每 `RECOMPUTE_N=16` 步（`periodic.py:40`）各 rank 通过**一次**批量 `dist.all_reduce(SUM)` 交换全部 site 的路由特征，在统一的 `costmodel.select_table_vec`（C++ `CoeffTable` 选择器，未编译扩展时为逐位等价的 flat-table Python 回退）上得到**逐字相同**的编译变体，并以 `WeaveConfig` 显式传入 C++，运行期绝不读写 `os.environ`。非重算步直接返回缓存的 `Selection`：零提取、零 collective、零 D2H。
     - **`num_global_tokens`（全局 token 总数，各卡同值）必须传**：它把最近一次路由采样按当前步 token 数立即缩放，token 数变化当步生效。不传时选参沿用采样那一步的 token 规模，最多滞后 16 步（一个采样周期）；多卡 cost-model 路径在本卡 token 数与采样步相差超过 20% 时会警告一次。DP-Attention 下各卡本地 token 数不同，**绝不能拿本卡 token 数当全局值传**（各卡会选出不同变体，首次调用的跨卡一致性核对会报错）；各卡本地数确实相同时可传 `tokens_uniform=True`，按「本卡 × 卡数」推导全局值并进入同一核对。
   - **按调用点隔离**：`RuntimeSelector` 通过 `WeakKeyDictionary` 按 `(sym_buffer, site)` 隔离各层状态，多层共用一个对称 buffer 时互不串扰，且随 buffer 回收自动释放。
   - **DP-Attention 不等长与空闲卡（0 token）保护**：
     - 当 `attn_dp_size > 1` 时，不同 EP rank 在同一 Prefill 步可能拥有不同的本地 `num_tokens`（含 `0`）：
       1. `BaseSymmBuffer.stage_inputs()` 在 `t == 0` 时仍执行 0 行 `copy_` 推进 `topk_idx._version`，防止基于版本号的调用方出现空闲卡版本冻结；
       2. `RuntimeSelector` + `PeriodicEngine` / `BatchedFeaturePipeline`（`weave_moe/mega/{selector,periodic,features}.py` + `csrc/apis/routing_features.hpp`）不依赖 `topk_idx._version` 缓存也不按形状捕图，`num_tokens == 0` 的空闲卡会清零本地直方图并**无条件参与 `agreement.agree` 与重算步的批量 `dist.all_reduce(SUM)`**（重算步按步号计数触发，每 `RECOMPUTE_N=16` 步一次，与该 rank 当步的 token 数无关），确保所有 EP rank 发出的 collective 次数严格一致且选出完全相同的编译变体（回归测试见 `tests/test_weave_moe_idle_rank_sync.py`，该测试需要真实 NCCL 与已编译的 `weave_moe._C`）。
2. **Decode（CUDA Graph 捕获与重放 —— 按 `bs` 桶静态 Cost Model 选参 + 设备端 CTA-0）**：
   - **捕图期静态选参（编译期包络旋钮）**：`DecodeCudaGraphRunner` 对每个 `bs ∈ capture_bs`（如 `1, 2, 4, 8, 16, 32, 64, 128`）分别捕获一张独立的 CUDA Graph。捕获时 `is_current_stream_capturing() == True`，Weave 选择器**不触发任何 GPU->Host 同步**，而是针对该桶的全局 Token 数 $S_{\text{global}} = \text{bs} \times \text{EP}$ 构造均衡期望路由特征（每专家期望行数 $m_e = S_{\text{global}} K / E$，远端槽位 $r_{\text{in}} = \text{bs} \cdot K \cdot \frac{\text{EP}-1}{\text{EP}}$），直接代入标定好的 **L1 `OpProfile` 成本模型选出该 `bs` 桶的最优静态变体**（例如小 `bs=1..8` 自动锁定 `bm16`，中大 `bs=64..128` 自动切换 `bm32/bm64`）。重放期 Host 选择开销为 **0 µs**。
   - **重放期图内自适应（设备端 `CTA-0` 旋钮）**：捕图 JIT 编译会将 L0 `HwProfile` 与当前选中变体的 L1 `Variant` 实测系数编译为 `WEAVE_CTA0_*` 宏。在每次 CUDA Graph 重放内部，设备端 `CTA-0` 读取当步真实的 `stored_num_tokens_per_expert` 分布，在**不改变编译包络的前提下**动态调整三项运行期参数（`weave_cost_model.cuh` `cta0_select_policy`）：
     1. `selected_r_mask`：通信量小时提前释放部分 Dispatch 拉取 warp；
     2. `selected_v_head`：按实测 Little 定律带宽延迟积（BDP）与热点专家倾斜度动态设定开局拉取配额；
     3. `active_reduce_warps`：按实测 HBM 利用率与尾声拷贝时间门控 Combine 归约 warp 数。
   - **不提供 decode 回退开关**：weave 的 dispatcher 是直通的、`post_experts_output_is_complete` 为 True（后续 all-reduce 被跳过），任何「只算本地专家」的回退都会静默算错，因此后端不提供 decode 回退，也不提供单层回退（见 §2.7）。

---

### 2.6 Cost Model 产物管理：生成、缓存、查找与缺失告警回退

1. **三层产物的标准生成命令（统一 CLI `weave-moe`）**：
   - **L0 硬件实测探针（每台机器 × EP 运行一次，与模型无关；探针测量本身约 15–30 秒，不含首次 `mb.cu` 微基准编译——B300 EP4 上含编译的整轮实测墙钟为 2 min 18 s，见 [cost-model.md](cost-model.md#weave-moe-hwprobe-on-a-fresh-machine-b300-ep4-measured)）**：
     ```bash
     weave-moe hwprobe --ep 4
     # 等价于: weave-hwprobe --ep 4 或 python -m weave_moe hwprobe --ep 4
     # 产出: ~/.cache/weave_moe/costmodel/hw__<hw_id>.json
     ```
   - **L1 模型变体标定（每个 `(hw_id, 模型形状, mma_type)` 运行一次，耗时 ~2–5min）**：
     同时支持标准预设名、显式四元组参数以及**从 HuggingFace 模型目录/`config.json` 自动解析形状**：
     ```bash
     # 方式 A：直接指定 SGLang 模型路径或 HuggingFace config.json
     weave-moe calibrate --hf-config /path/to/model_or_config.json \
         --precision auto --ep 4 --design roofline

     # 方式 B：显式指定形状四元组或预设名
     weave-moe calibrate \
         --num-experts 128 --top-k 8 --hidden-size 2048 --intermediate-size 768 \
         --precision fp8xfp4 --ep 4 --design roofline
     # 产出: ~/.cache/weave_moe/costmodel/op__<hw_id>__E128_K8_H2048_I768_S0_fp8xfp4.json
     ```
   - **离线诊断与选参预览**：
     ```bash
     weave-moe info
     weave-moe select --num-experts 128 --top-k 8 --hidden-size 2048 --intermediate-size 768 --ep 4 --tokens 4096 --routing concentrated
     ```
2. **缓存位置与多级查找规则**：
   - 查找顺序（从高到低）：
     1. `WEAVE_COSTMODEL_FILE`（指定单个 `op__*.json` 文件）；
     2. `WEAVE_COSTMODEL_DIR`（用户自定义目录）；
     3. `~/.cache/weave_moe/costmodel/`（`weave_moe` 开源标准缓存目录）、向后兼容目录（`~/.weave_moe/costmodel/`、`~/.deep_gemm/weave_costmodel/`）及包内置 `weave_moe/mega/profiles/` 预置目录（覆盖 B300 EP4 fp8xfp4/fp4xfp4、H20 EP8 fp8xfp8、MI308X EP8 fp8xfp8 全部 6 个目标模型）；
   - **严格键匹配与架构指纹规范化**：文件名及 JSON 内容同时校验 `(hw_id, E, K, H, I, num_shared_experts, canonical_mma_type)`，其中 `HardwareFingerprint` 对驱动上报的原始设备名执行标准公开架构名规范化（`normalize_device_name`）（如 `sm103_blackwell_148sm_ep4`、`sm90_nvidia_h20_78sm_ep8`、`gfx942_amd_instinct_mi308x_80cu_ep8`），并在精确 `hw_id` 未命中时支持按同 `(arch_family, cc_major, cc_minor, num_sms, ep)` 回退匹配已有标定文件。
3. **无 Profile 时的安全回退与一次性告警**：
   - 当上述目录均未找到匹配的 `OpProfile` 时：
     - **绝不崩溃或阻塞服务**；
     - 触发单次 `WeaveCalibrationWarning`（每个唯一模型形状仅告警一次），明确列出未命中的 `(hw_id, E, K, H, I, mma_type)`、已搜索目录，以及**可直接复制执行的 `weave-moe calibrate ...` 标定命令**；
     - 若存在匹配的硬件模型部署文档 `hwmodel__<hw_id>__<precision>[__<kernel_base>].json`（随包或用户目录，需要本机 L0 `hw__<hw_id>.json`），则走**论文式硬件模型选参**（`Selection.source = "hwmodel"`）：只用硬件量预测每个合法候选，不需要逐模型标定。该形状的留出集判决若输给编译默认，则被 distrust——`source` 仍记 `"hwmodel"`，但零路由采样、直接保留编译默认。
     - 部署文档也没有时，回退至编译期架构默认启发式（`Selection.source = "compiled_default"`）。运行时的 `Selection.source` 取值只有 `explicit` / `manual` / `disabled` / `costmodel` / `hwmodel` / `compiled_default` / `graph_pinned` 以及实测表与 decode 固定配置档（`measured` / `measured_decode` / `measured_nosample` / `measured_default` / `decode_fixed`），完整优先级见 [cost-model.md](cost-model.md#runtime-selection-order)。
   - **可观测性**：SGLang 侧只留 `logger.debug`（每次调用打印 `layer_id / num_tokens / capturing / last_selection`），不在推理框架里做进程级统计；选参分布的记录与导出留在 `weave_moe` 包内（`sym_buffer.last_selection`）。
   - **选参依据可解释（冷路径，零热路径开销）**：顶层导出 `SelectionExplanation` / `explain_selection` / `explain_last_selection`。`explain_last_selection(sym_buffer, site)` 直接读 `last_selection` 与 periodic 引擎缓存的路由样本，重建**那一步实际跑的**决策；包装对象（`BaseSymmBuffer._inner`）会自动解包，所以 SGLang 侧的 buffer 可以直接传。返回对象是纯 Python 数据：`to_dict()` 可 JSON 序列化、`summary()` 是可读文本，内容含硬件指纹、模型维度、路由统计（`S / M_recv / D_in / M_out / K_e`）、选中变体与 Top-K 候选的逐项物理分解（`T_mma_mem / T_mma_tc / T_epi / T_comp / T_pull / T_scat / T_hoff / T0 / predicted_us` 与瓶颈标签）、相对次优与 `compiled_default` 的优势、被合法性门拒绝的候选及原因、以及触发的决策层与 profile 路径。`parity` 段把获胜者与每个候选都经运行时 C++ `_C.select_hwmodel_from_vec` 重打分并要求 1e-6 µs 内一致（编译路径实测差 0.0 µs）。正常 `weave_mega_moe` 路径不构建该对象、不增加分配/collective/D2H；离线排查用 `weave-moe explain --model kimik3 --tokens 8 --ep 2 --hw-id <id>`。详见 [cost-model.md](cost-model.md#runtime-explanation-explain_selection-explain_last_selection-weave-moe-explain)。

---

### 2.7 不支持情况的检测：加载期报错，不做单层回退

**没有回退**。weave 的 dispatcher 是直通的，每个 rank 只持有自己的专家，且 `post_experts_output_is_complete()` 对 weave 返回 True，后续 all-reduce 被跳过。任何「回退到常规 Runner」的做法都只会算出本地专家的部分和，**静默算错**；按 token 分块则会因为各 rank 启动次数不一致而挂死。因此与 `mega_moe.py` 一致：不支持就在加载阶段报清楚的错误，让用户换 `--moe-a2a-backend`。

`prepare_moe_weights_for_weave` 内的 `_check_weave_layer(layer, precision_mode, has_bias)` 覆盖全部边界条件，任一条不满足即 `raise ValueError`：

| 类别 | Weave 支持范围 | 不满足时 |
|---|---|---|
| **GPU 架构** | NVIDIA SM10x（SM100/SM103）、NVIDIA SM90（H20）、AMD CDNA3 `gfx942`（MI308X） | `supports_moe_config` 返回不支持原因，加载期报错 |
| **EP 大小与专家数** | SM10x / SM90：`EP >= 1`，`E % EP == 0`，`E <= 2048`，`E / EP <= 512`；<br>MI308X `gfx942`：`EP == 8`，`E % 8 == 0`，`1 <= K <= 12` | 加载期报错（注明 `E, EP, E/EP`） |
| **隐藏维与中间维对齐**（判据取自 `weave_moe/mega/precision.py:check_shape_precision_supported`） | • SM10x `fp8xfp4`：`H % 512 == 0`，`I` 的对齐**按 kernel base 分**——默认 `v2` 底子只要求 `I % 128 == 0`（`intermediate_hidden % block_k`，`block_k` 默认 128），显式 `WEAVE_KERNEL_BASE=v1` 才要求 `I % 512 == 0`（v1 每 32 元素 1 字节 UE8M0、行须 16B TMA 对齐）。B300 实测 H=2048：`I=768` 在 v1 建 buffer 即断言失败，在 v2 可编译、可发射、对 FP32 参考 cos 0.99684（[`results/mega_moe/fp8xfp4_i_alignment_v1_v2.json`](../results/mega_moe/fp8xfp4_i_alignment_v1_v2.json)）<br>• SM10x `fp4xfp4`（NVFP4）：`H % 512 == 0` 且 `I % 512 == 0`<br>• SM10x `bf16`：`H <= 8192`、`H % 256 == 0`（`H > 4096` 时还须 `H % 512 == 0`）、`I % 128 == 0`（无 SF 行）<br>• SM90 `fp8xfp8`：`H <= 8192`、`H % 256 == 0`、`I % 128 == 0`<br>• MI308X `fp8xfp8`：`H % 128 == 0` 且 `I % 128 == 0`<br>• SM10x / SM90 另有 `1 <= K <= 32` | 加载期报错（注明具体维度） |
| **量化精度** | SM10x：`fp8xfp4`（MXFP4 权重 / FP8 激活）、`fp4xfp4`（ModelOpt NVFP4）、`bf16`；**`fp8xfp8` 在 SM10x 无内核**（`heuristics/mega_moe.hpp` 断言 `mma_type == "fp8xfp4"`）。SM90 / gfx942：`fp8xfp8` | 加载期报错（注明原因） |
| **算子特性** | 仅门控 `silu`/`swiglu`（`situ` 显式拒绝）、无专家 `bias`、无 LoRA、`moe_tp_size == 1`、`apply_router_weight_on_input=False`、无 `gemm1_alpha` | 加载期报错（注明原因） |
| **单步 Token 数超限** | 单卡输入 `T_local <= max_tokens_per_rank`（启动时由 `cutedsl_moe_max_num_tokens()` 或 `SGLANG_WEAVE_MAX_TOKENS_PER_RANK` 定死） | launch 处 `assert` 报错并提示调 `--chunked-prefill-size` / `--cuda-graph-max-bs-decode`，**不分块** |

---

### 2.8 框架级公共 API

`weave_moe` 顶层导出一组稳定的框架级公共接口，SGLang `weave_moe_backend.py` **仅调用该稳定公共门面**，因此后端代码不随 Weave 内部实现演进而改动调用点：

1. `weave_moe.supports_moe_config(...) -> CapabilityReport`
2. `weave_moe.allocate_symm_buffer(group, ...) -> BaseSymmBuffer`（提供 `.stage_inputs(...)` 与 `.destroy()`）
   - **融合 staging（唯一 CUDA pre-dispatch 内核）**：SM10x 上 `stage_inputs` 对 BF16 激活优先调用单核 CUDA `weave_moe.mega_moe_pre_dispatch` 直接量化+打包写入对称 buffer 切片（fp8xfp4：per-32 UE8M0；fp4xfp4：per-16 E4M3 + RNE E2M1，支持标量 `input_scale_quant`），替代约 40 次逐元素 kernel 启动，CUDA graph 安全；预量化输入、张量尺度、BF16 或非 SM10x 后端回退逐元素路径。
3. `weave_moe.transform_moe_weights(w13_weight, w2_weight, ...) -> TransformedMoEWeights`
   - **兼容补充说明**：针对 SGLang `ModelOptNvFp4FusedMoEMethod` 的二级缩放因子与输入静态缩放，以及 SM10x 上 FP8-E4M3 权重与 MXFP4 权重的区分，`transform_moe_weights` 在保持原有签名向后兼容的基础上，新增可选关键字参数 `g1_alphas=None, g1_alphas_up=None, g2_alphas=None, w13_input_scale_quant=None, w2_input_scale_quant=None, weight_format="auto"`。
4. `weave_moe.weave_mega_moe(y, l1_weights, l2_weights=None, sym_buffer=..., ..., num_global_tokens=None, cuda_graph_safe=None, tokens_uniform=None) -> torch.Tensor`
   - **兼容补充说明**：`site=` 按调用点隔离选参状态；`config=` 显式传入 `WeaveConfig`（或 knob dict）时完全绕过选参。默认运行时使用周期批量选参（`PeriodicEngine`，每 `RECOMPUTE_N=16` 步所有层攒一次 `all_reduce` + D2H，通过统一的 C++ `CoeffTable` 选择器与 fit-error 护栏选参；非重算步零特征提取、零通信、零 D2H；`num_global_tokens <= 128` 的 decode 步直接用无通信固定配置）。`num_global_tokens` 传全局 token 总数（各卡同值）可把采样立即缩放到当前步，不传则 token 数变化最多滞后 16 步并在漂移 >20% 时警告一次；`tokens_uniform=True` 是「各卡本地 token 数相同」的调用者担保，按本卡 × 卡数推导全局值，担保不成立时首次跨卡核对报错。`sym_buffer.last_selection` 属性供 SGLang 观测选参来源与变体。
5. `weave_moe.exceptions.{WeaveError, WeaveUnsupportedConfigError, WeaveCompilationError, WeaveIPCError, WeaveCalibrationWarning}`。
6. `weave_moe.precompile_mega_moe_variants(sym_buffer, weights, ...) -> int`（启动期预编译）
   - mega 内核的 JIT key 含自动 token 桶，变体×桶首次使用会在服务中触发 nvcc。SGLang 在 `allocate_weave_moe_buffers` 里每个 buffer 池调一次，通过 `WEAVE_JIT_COMPILE_ONLY=1` 把（全部可选变体 + 编译默认）× 桶代表提前建进持久 JIT 缓存：不发射内核、无 collective、线程池并发编译（每线程绑定 buffer 的 CUDA 设备）；env 仅在一次性启动构建内设置/恢复，热路径不碰。

