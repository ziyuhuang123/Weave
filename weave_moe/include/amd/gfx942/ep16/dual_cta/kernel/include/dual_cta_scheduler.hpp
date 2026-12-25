#pragma once
#include "dual_cta_scheduler__01_phase_01.hpp"
#if V46_SP
#include "dual_cta_scheduler__02_gemm1_gemm2_bodies_synchronise_w.hpp"
#include "dual_cta_scheduler__03_v46_build_pass.hpp"
#include "dual_cta_scheduler__04_v46_plan_remote.hpp"
#endif  // V46_SP
