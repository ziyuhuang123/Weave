#pragma once
#include "dual_cta_run__01_gemm1x4_knobs_all_default_0_v61.hpp"
#include "dual_cta_run__02_v46_pull_pass.hpp"
#include "dual_cta_run__03_v46_gemm2_item.hpp"
#include "dual_cta_run__04_dual_cta_fresh_sptr.hpp"
#if DUAL_CTA_TWO_LEVEL
#include "dual_cta_run__05_phase_05.hpp"
#elif V54_XCD_PART && (V46_NSUB != 1)
#include "dual_cta_run__06_phase_06.hpp"
#elif V54_XCD_PART
#include "dual_cta_run__07_phase_07.hpp"
#else
#include "dual_cta_run__08_gemm1x4_ready_gemm2_head_of_xcc.hpp"
#endif
#include "dual_cta_run__09_dual_cta_head_g1_prelude.hpp"
#include "dual_cta_run__10_v46_sweep_pass.hpp"
#include "dual_cta_run__11_v46_combine_loop.hpp"
