    }
};

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
CUTLASS_DEVICE void
sm90_fp8_mega_moe_core(DG_SM90_FP8_MOE_CORE_ARGS_DECL) {
    constexpr uint32_t kTotalThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr int kDispatchMode =
        (WEAVE_INLINE_ROLES != 0) ? 0 : ((kTotalThreads >= 512u) ? 1 : 0);
    SM90MegaMoECoreRunner<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::template run<kDispatchMode>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
}

template <DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kNMajorScheduleRequested = false>
CUTLASS_GLOBAL __launch_bounds__(
    kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads, 1) void
sm90_fp8_mega_moe_l1_impl(DG_SM90_FP8_MOE_KERNEL_ARGS_DECL) {
    using Phase = MegaMoEPhasePolicy<
        MegaMoEPhaseKind::Linear1, kNMajorScheduleRequested>;
    sm90_fp8_mega_moe_core<Phase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) and defined(SM90_MOE_MCAST) and (SM90_MOE_MCAST == 2)
    if constexpr (Phase::is_fused and (kNumSMs % 2u == 0u)) {
        comm::cluster_sync_with_relaxed_arrive();
    }
#endif
}

template <DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kDirectL2ScatterRequested = false,
          bool kNMajorScheduleRequested = false,
          bool kOneWarpCleanupRequested = false>
CUTLASS_GLOBAL __launch_bounds__(
    kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads, 1) void
sm90_fp8_mega_moe_l2_impl(DG_SM90_FP8_MOE_KERNEL_ARGS_DECL) {
    using Phase = MegaMoEPhasePolicy<
        MegaMoEPhaseKind::Linear2, kNMajorScheduleRequested,
        kDirectL2ScatterRequested, kOneWarpCleanupRequested>;
    sm90_fp8_mega_moe_core<Phase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) and defined(SM90_MOE_MCAST) and (SM90_MOE_MCAST == 2)
    if constexpr (Phase::is_fused and (kNumSMs % 2u == 0u)) {
        comm::cluster_sync_with_relaxed_arrive();
    }
#endif
}

template <DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kDirectL2ScatterRequested = false,
          bool kL2NMajorScheduleRequested = false,
          bool kOneWarpCleanupRequested = false,
          bool kL1NMajorScheduleRequested = false>
CUTLASS_GLOBAL __launch_bounds__(
    kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads, 1) void
sm90_fp8_mega_moe_fused_impl(DG_SM90_FP8_MOE_KERNEL_ARGS_DECL) {
    using Phase = MegaMoEPhasePolicy<
        MegaMoEPhaseKind::Fused, kL2NMajorScheduleRequested,
        kDirectL2ScatterRequested, kOneWarpCleanupRequested,
        kL1NMajorScheduleRequested>;
    sm90_fp8_mega_moe_core<Phase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) and defined(SM90_MOE_MCAST) and (SM90_MOE_MCAST == 2)
    if constexpr (Phase::is_fused and (kNumSMs % 2u == 0u)) {
        comm::cluster_sync_with_relaxed_arrive();
    }
#endif
}

#undef DG_SM90_FP8_MOE_TEMPLATE_PARAMS
#undef DG_SM90_FP8_MOE_KERNEL_ARGS_DECL
#undef DG_SM90_FP8_MOE_CORE_ARGS_DECL
#undef DG_SM90_FP8_MOE_KERNEL_ARGS
#undef DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS

} // namespace deep_gemm

#pragma clang diagnostic pop



