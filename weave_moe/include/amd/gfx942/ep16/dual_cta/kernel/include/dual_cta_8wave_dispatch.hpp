#pragma once
#include "dual_cta_8wave_dispatch__01_phase_01.hpp"
#if DUAL_CTA_8W_ACTIVE
#include "dual_cta_8wave_dispatch__02_dual_ctac_lid.hpp"
#include "dual_cta_8wave_dispatch__03_dual_cta_gemm2_item8.hpp"
#if DUAL_CTA_R2X && DUAL_CTA_R2X_44
#include "dual_cta_8wave_dispatch__04_dual_cta_gemm1_item4.hpp"
#include "dual_cta_8wave_dispatch__05_dual_cta_atrex4_r2.hpp"
#endif  // DUAL_CTA_R2X && DUAL_CTA_R2X_44
#include "dual_cta_8wave_dispatch__06_dual_cta_r6_plan_ready.hpp"
#endif  // DUAL_CTA_8W_ACTIVE
