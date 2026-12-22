from .. import _C

_LAYOUT_SYMBOLS = (
    "get_tma_aligned_size",
    "get_mn_major_tma_aligned_tensor",
    "get_mn_major_tma_aligned_packed_ue8m0_tensor",
    "get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor",
    "set_mk_alignment_for_contiguous_layout",
    "get_mk_alignment_for_contiguous_layout",
    "get_theoretical_mk_alignment_for_contiguous_layout",
)


def _make_missing_stub(name: str):
    def _fail(*args, **kwargs):
        raise RuntimeError(
            f"weave_moe._C.{name} requires the compiled CUDA extension "
            "(unavailable on CPU-only or ROCm hosts)"
        )
    _fail.__name__ = name
    return _fail


if _C is not None and not getattr(_C, "_weave_rocm_stub", False):
    for _sym in _LAYOUT_SYMBOLS:
        globals()[_sym] = getattr(_C, _sym)
else:
    for _sym in _LAYOUT_SYMBOLS:
        globals()[_sym] = _make_missing_stub(_sym)

# Some alias
get_m_alignment_for_contiguous_layout = globals()["get_mk_alignment_for_contiguous_layout"]
get_k_alignment_for_contiguous_layout = globals()["get_mk_alignment_for_contiguous_layout"]
