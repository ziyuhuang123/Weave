CUTLASS_DEVICE void red_add_rel_sys(const int* ptr, const int& value) {
    asm volatile("red.release.sys.global.add.s32 [%0], %1;" :: "l"(ptr), "r"(value));
}

CUTLASS_DEVICE void red_add_rel_sys(const uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.release.sys.global.add.u64 [%0], %1;" :: "l"(ptr), "l"(value) : "memory");
}

CUTLASS_DEVICE void red_add_relaxed_sys(const uint64_t* ptr, const uint64_t& value) {
    asm volatile("red.relaxed.sys.global.add.u64 [%0], %1;" :: "l"(ptr), "l"(value));
}

CUTLASS_DEVICE int ld_acq_sys(const int* ptr) {
    int ret;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

CUTLASS_DEVICE uint32_t ld_acq_sys(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ret) : "l"(ptr));
    return ret;
}

CUTLASS_DEVICE uint64_t ld_acq_gpu(const uint64_t* ptr) {
    uint64_t ret;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(ret) : "l"(ptr) : "memory");
    return ret;
}

/// Predicated loads
CUTLASS_DEVICE longlong4_t ld_gez_pred(const longlong4_t* ptr, const int& pred) {
    longlong4_t ret = make_longlong4_t(0, 0, 0, 0);
    asm volatile(
        "{\n\t"
        "  .reg .pred p;\n\t"
        "  setp.ge.s32 p, %5, 0;\n\t"
        "  @p ld.global.L2::256B.v4.s64 {%0, %1, %2, %3}, [%4];\n\t"
        "}"
        : "+l"(ret.x), "+l"(ret.y), "+l"(ret.z), "+l"(ret.w)
        : "l"(ptr), "r"(pred)
        : "memory");
    return ret;
}

/// Prefetch
CUTLASS_DEVICE void prefetch_l1(void *ptr) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

// ---------------------------------------------------------------------------
// weave v1 superset: helpers the SM90 MegaMoE kernel and the MegaMoE scheduler
// still reference.  The upstream v2_inference snapshot dropped them; restoring
// them here is additive and changes no v2 signature or ABI.
// ---------------------------------------------------------------------------
CUTLASS_DEVICE float ld_global(const float* ptr) {
    float ret;
    asm volatile("ld.weak.global.f32 %0, [%1];" : "=f"(ret) : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE float4 ld_global(const float4* ptr) {
    float4 ret;
    asm volatile("ld.weak.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(ret.x), "=f"(ret.y), "=f"(ret.z), "=f"(ret.w)
                 : "l"(ptr) : "memory");
    return ret;
}

CUTLASS_DEVICE void st_global(float* ptr, const float& value) {
    asm volatile("st.weak.global.f32 [%0], %1;" :: "l"(ptr), "f"(value) : "memory");
}

CUTLASS_DEVICE uint32_t atomic_cas(const uint32_t* ptr, const uint32_t& cmp, const uint32_t& val) {
    uint32_t ret;
    asm volatile("atom.global.cas.b32 %0, [%1], %2, %3;" : "=r"(ret) : "l"(ptr), "r"(cmp), "r"(val) : "memory");
    return ret;
}

CUTLASS_DEVICE uint32_t atomic_add_shared(const uint32_t* ptr, const uint32_t& value) {
    // Relaxed CTA-scope RMW: atomicity alone makes every returned index unique.
    uint32_t ret;
    asm volatile("atom.relaxed.cta.shared::cta.add.u32 %0, [%1], %2;"
                 : "=r"(ret) : "l"(__cvta_generic_to_shared(ptr)), "r"(value) : "memory");
    return ret;
}

CUTLASS_DEVICE uint32_t ld_acq_shared(const uint32_t* ptr) {
    uint32_t ret;
    asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];"
                 : "=r"(ret) : "l"(__cvta_generic_to_shared(ptr)) : "memory");
    return ret;
}

CUTLASS_DEVICE void st_rel_shared(const uint32_t* ptr, const uint32_t& value) {
    asm volatile("st.release.cta.shared::cta.u32 [%0], %1;"
                 :: "l"(__cvta_generic_to_shared(ptr)), "r"(value) : "memory");
}

CUTLASS_DEVICE uint32_t atomic_add_acq_rel_gpu(
    uint32_t* ptr, const uint32_t& val) {
    uint32_t ret;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(ret) : "l"(ptr), "r"(val) : "memory");
    return ret;
}

} // namespace deep_gemm::ptx
