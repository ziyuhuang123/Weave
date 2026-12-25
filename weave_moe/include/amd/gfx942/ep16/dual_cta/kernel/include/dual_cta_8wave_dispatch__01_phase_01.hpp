// =============================================================================================================
// DUAL_CTA: hardware-s_barrier 8-wave Atrex for PURE 8/0 compute CTAs.
//
// Enabled only for the official WEAVE_CU_WAVE_SPLIT==1 layout (all non-dispatch CTAs are 0-8 pure compute)
// and only when the compile-time arm sets DUAL_CTA_HR1_8W=1.  The 8-wave bodies are the validated MI308X
// kernels (dual_cta_gemm_8wave.hpp): BM=128 x BN=128 cooperative GEMM1/GEMM2, exactly ONE s_barrier per K step,
// full 64 KB LDS shared by all 512 threads, zero software spin barrier in the K loop.
//
// PLUG-AND-PLAY: dual_cta_at_atrex() is the single dispatch point.  Replacing hr1_s1_8wave / hr1_s2_8wave with a
// newer hardware-barrier body requires no change here: the item wrappers below
// publish stage1_tile_done / row_n_done / bucket_done / S1F arrivals with the production protocol.
//
// Deadlock-freedom: only dual==true (e.t_local >= 16) 8/0 CTAs enter dual_cta_atrex8, and on those CTAs all eight
// waves are compute (v46_main assigns no comm role).  Every hr1_barrier() is at a point all 512 threads reach.
// 0/8 and 4/4 CTAs keep the 4-wave software path and never execute an s_barrier.
// =============================================================================================================

#include "dual_cta_gemm_8wave.hpp"
#include "dual_cta_gemm_bm64_8wave.hpp"
#include "dual_cta_r2_8wave.hpp"
#if DUAL_CTA_R2X && !(DUAL_CTA_BM64_8W_ACTIVE)
#error "DUAL_CTA_R2X (fused R2 body) requires the BM64/64 pure 8/0 hardware-barrier layout"
#endif

