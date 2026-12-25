#pragma once
#include "direct_gather_and_greedy_tiles__01_weavemtiledesc.hpp"
#ifndef WEAVE_PLAN_HOST_ONLY
#include "direct_gather_and_greedy_tiles__02_weave_4wave_barrier_65440.hpp"
#include "direct_gather_and_greedy_tiles__03_step_4_all_80_ctas_20_480_thread.hpp"
#endif  // WEAVE_PLAN_HOST_ONLY
