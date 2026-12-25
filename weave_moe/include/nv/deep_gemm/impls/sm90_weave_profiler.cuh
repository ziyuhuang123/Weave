#pragma once

#include <deep_gemm/impls/sm90_weave_profiler_events.cuh>

namespace deep_gemm {

#if defined(SM90_MOE_PROF) && (SM90_MOE_PROF > 0)

// Role-generic phase hooks inside for_each_selected_block_role (role_id: 0=TMA A, 1=TMA B, 2=Math WGs)
#define SM90_MOE_PROF_ROLE_PHASE_BEGIN(MegaMoEPhaseT, sm_idx_, role_id_, fused_tid_, is_l1_) \
    do { \
        if (sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((role_id_) == 0 && (fused_tid_) == 0u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                if (is_l1_) _sl->sm[(sm_idx_)].t_tma_a_l1_start = _ts; \
                else        _sl->sm[(sm_idx_)].t_tma_a_l2_start = _ts; \
            } else if ((role_id_) == 1 && (fused_tid_) == 32u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                if (is_l1_) _sl->sm[(sm_idx_)].t_tma_b_l1_start = _ts; \
                else        _sl->sm[(sm_idx_)].t_tma_b_l2_start = _ts; \
            } else if ((role_id_) == 2 && (((fused_tid_) - 64u) & 127u) == 0u) { \
                const uint32_t _wg = ((fused_tid_) - 64u) >> 7; \
                if (_wg < 4u) { \
                    const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                    if (is_l1_) _sl->sm[(sm_idx_)].t_wg_l1_start[_wg] = _ts; \
                    else        _sl->sm[(sm_idx_)].t_wg_l2_start[_wg] = _ts; \
                } \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhaseT, sm_idx_, role_id_, fused_tid_, is_l1_) \
    do { \
        if (sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((role_id_) == 0 && (fused_tid_) == 0u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                if (is_l1_) _sl->sm[(sm_idx_)].t_tma_a_l1_end = _ts; \
                else        _sl->sm[(sm_idx_)].t_tma_a_l2_end = _ts; \
            } else if ((role_id_) == 1 && (fused_tid_) == 32u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                if (is_l1_) _sl->sm[(sm_idx_)].t_tma_b_l1_end = _ts; \
                else        _sl->sm[(sm_idx_)].t_tma_b_l2_end = _ts; \
            } else if ((role_id_) == 2 && (((fused_tid_) - 64u) & 127u) == 0u) { \
                const uint32_t _wg = ((fused_tid_) - 64u) >> 7; \
                if (_wg < 4u) { \
                    const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                    if (is_l1_) _sl->sm[(sm_idx_)].t_wg_l1_end[_wg] = _ts; \
                    else        _sl->sm[(sm_idx_)].t_wg_l2_end[_wg] = _ts; \
                } \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_ROLE_SYNC_BEGIN(MegaMoEPhaseT, sm_idx_, role_id_, fused_tid_) \
    do { \
        if (sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((role_id_) == 0 && (fused_tid_) == 0u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                _sl->sm[(sm_idx_)].t_tma_a_sync_start = _ts; \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackTmaA, _ts, kWeaveSm90EvBarrier, 1u); \
            } else if ((role_id_) == 1 && (fused_tid_) == 32u) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackTmaB, kWeaveSm90EvBarrier, 1u); \
            } else if ((role_id_) == 2 && (((fused_tid_) - 64u) & 127u) == 0u) { \
                const uint32_t _wg = ((fused_tid_) - 64u) >> 7; \
                if (_wg < 4u) { \
                    const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                    _sl->sm[(sm_idx_)].t_wg_sync_start[_wg] = _ts; \
                    sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackMathWG0 + _wg, _ts, kWeaveSm90EvBarrier, 1u); \
                } \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhaseT, sm_idx_, role_id_, fused_tid_, is_l1_) \
    do { \
        if (sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((role_id_) == 0 && (fused_tid_) == 0u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                if (is_l1_) { if (_sl->sm[(sm_idx_)].t_tma_a_l1_start == 0ull) _sl->sm[(sm_idx_)].t_tma_a_l1_start = _ts; } \
                else        { if (_sl->sm[(sm_idx_)].t_tma_a_l2_start == 0ull) _sl->sm[(sm_idx_)].t_tma_a_l2_start = _ts; } \
            } else if ((role_id_) == 1 && (fused_tid_) == 32u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                if (is_l1_) { if (_sl->sm[(sm_idx_)].t_tma_b_l1_start == 0ull) _sl->sm[(sm_idx_)].t_tma_b_l1_start = _ts; } \
                else        { if (_sl->sm[(sm_idx_)].t_tma_b_l2_start == 0ull) _sl->sm[(sm_idx_)].t_tma_b_l2_start = _ts; } \
            } else if ((role_id_) == 2 && (((fused_tid_) - 64u) & 127u) == 0u) { \
                const uint32_t _wg = ((fused_tid_) - 64u) >> 7; \
                if (_wg < 4u) { \
                    const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                    if (is_l1_) { if (_sl->sm[(sm_idx_)].t_wg_l1_start[_wg] == 0ull) _sl->sm[(sm_idx_)].t_wg_l1_start[_wg] = _ts; } \
                    else        { if (_sl->sm[(sm_idx_)].t_wg_l2_start[_wg] == 0ull) _sl->sm[(sm_idx_)].t_wg_l2_start[_wg] = _ts; } \
                } \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhaseT, sm_idx_, role_id_, fused_tid_, is_l1_) \
    SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhaseT, sm_idx_, role_id_, fused_tid_, is_l1_)

#define SM90_MOE_PROF_DISP_SCAT_BEGIN(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_, m_idx_, nb_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            const uint32_t _aux = (1u << 31) | (((m_idx_) & 0xfffu) << 12) | ((nb_) & 0xfffu); \
            if ((warp_idx_) == 0u) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, kWeaveSm90EvStore, _aux); \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, kWeaveSm90EvStore, _aux); \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_DISP_SCAT_END(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_, m_idx_, nb_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            const uint32_t _aux = (1u << 31) | (((m_idx_) & 0xfffu) << 12) | ((nb_) & 0xfffu); \
            if ((warp_idx_) == 0u) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, kWeaveSm90EvStore | kWeaveSm90FiTagEnd, _aux); \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, kWeaveSm90EvStore | kWeaveSm90FiTagEnd, _aux); \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((warp_idx_) == 0u) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, kWeaveSm90EvReduction, 0u); \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, kWeaveSm90EvReduction, 0u); \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhaseT, sm_idx_, warp_idx_, lane_idx_, num_disp_warps_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            atomicMax(reinterpret_cast<unsigned long long*>(&_sl->sm[(sm_idx_)].t_wg_combine_end[0]), \
                      static_cast<unsigned long long>(_ts)); \
            if ((warp_idx_) == 0u) { \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispW0, _ts, kWeaveSm90EvReduction | kWeaveSm90FiTagEnd, 0u); \
            } else if ((num_disp_warps_) > 1u && (warp_idx_) + 1u == (num_disp_warps_)) { \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackDispWLast, _ts, kWeaveSm90EvReduction | kWeaveSm90FiTagEnd, 0u); \
            } \
        } \
    } while (0)

#define SM90_MOE_PROF_ROLE_SYNC_END(MegaMoEPhaseT, sm_idx_, role_id_, fused_tid_) \
    do { \
        if (sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((role_id_) == 0 && (fused_tid_) == 0u) { \
                const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                _sl->sm[(sm_idx_)].t_tma_a_sync_end = _ts; \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackTmaA, _ts, kWeaveSm90EvBarrier | kWeaveSm90FiTagEnd, 1u); \
            } else if ((role_id_) == 1 && (fused_tid_) == 32u) { \
                sm90_weave_prof_emit_now(_sl, (sm_idx_), kWeaveSm90ProfTrackTmaB, kWeaveSm90EvBarrier | kWeaveSm90FiTagEnd, 1u); \
            } else if ((role_id_) == 2 && (((fused_tid_) - 64u) & 127u) == 0u) { \
                const uint32_t _wg = ((fused_tid_) - 64u) >> 7; \
                if (_wg < 4u) { \
                    const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
                    _sl->sm[(sm_idx_)].t_wg_sync_end[_wg] = _ts; \
                    sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackMathWG0 + _wg, _ts, kWeaveSm90EvBarrier | kWeaveSm90FiTagEnd, 1u); \
                } \
            } \
        } \
    } while (0)

// Role 2: TMA A & TMA B open/close & per-tile hooks
#define SM90_MOE_PROF_TMA_OPEN(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_const_), \
                kWeaveSm90FiTagOpen | (track_const_), sm90_weave_prof_smid()); \
        } \
    } while (0)

#define SM90_MOE_PROF_TMA_CLOSE(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_const_), \
                kWeaveSm90FiTagClose, 0u); \
        } \
    } while (0)

// All-warp tail Combine on the TMA-A / TMA-B tracks (emitted before TMA_CLOSE
// so the reduction segment stays inside the open track lane).
#define SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_const_), \
                kWeaveSm90EvReduction, 0u); \
        } \
    } while (0)

#define SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_const_), \
                kWeaveSm90EvReduction | kWeaveSm90FiTagEnd, 0u); \
        } \
    } while (0)

#define SM90_MOE_PROF_TMA_A_COUNT_TILE(MegaMoEPhaseT, sm_idx_, lane_idx_, is_l1_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].tile_counts += (is_l1_) ? 1ull : (1ull << 32); \
        } \
    } while (0)

#if SM90_MOE_PROF == 1
#define SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_, is_l1_, exp_, mb_, nb_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_const_), \
                kWeaveSm90EvLoad, sm90_weave_prof_pack_tile_aux((is_l1_), (exp_), (mb_), (nb_))); \
        } \
    } while (0)

#define SM90_MOE_PROF_TMA_TILE_LOAD_END(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_, is_l1_, exp_, mb_, nb_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), (track_const_), \
                kWeaveSm90EvLoad | kWeaveSm90FiTagEnd, sm90_weave_prof_pack_tile_aux((is_l1_), (exp_), (mb_), (nb_))); \
        } \
    } while (0)

#define SM90_MOE_PROF_TILE_MMA_BEGIN(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), \
                kWeaveSm90EvMma, sm90_weave_prof_pack_tile_aux((is_l1_), (exp_), (mb_), (nb_))); \
        } \
    } while (0)

#define SM90_MOE_PROF_TILE_MMA_END(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), \
                kWeaveSm90EvMma | kWeaveSm90FiTagEnd, sm90_weave_prof_pack_tile_aux((is_l1_), (exp_), (mb_), (nb_))); \
        } \
    } while (0)

#define SM90_MOE_PROF_TILE_STORE_BEGIN(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_, comm_owned_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint32_t _ev = ((not (is_l1_)) && (comm_owned_)) ? kWeaveSm90EvEpilogue : kWeaveSm90EvStore; \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), \
                _ev, sm90_weave_prof_pack_tile_aux((is_l1_), (exp_), (mb_), (nb_))); \
        } \
    } while (0)

#define SM90_MOE_PROF_TILE_STORE_END(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_, comm_owned_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint32_t _ev = ((not (is_l1_)) && (comm_owned_)) ? kWeaveSm90EvEpilogue : kWeaveSm90EvStore; \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), \
                _ev | kWeaveSm90FiTagEnd, sm90_weave_prof_pack_tile_aux((is_l1_), (exp_), (mb_), (nb_))); \
        } \
    } while (0)
#else
#define SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_, is_l1_, exp_, mb_, nb_) ((void)0)
#define SM90_MOE_PROF_TMA_TILE_LOAD_END(MegaMoEPhaseT, sm_idx_, lane_idx_, track_const_, is_l1_, exp_, mb_, nb_) ((void)0)
#define SM90_MOE_PROF_TILE_MMA_BEGIN(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_) ((void)0)
#define SM90_MOE_PROF_TILE_MMA_END(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_) ((void)0)
#define SM90_MOE_PROF_TILE_STORE_BEGIN(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_, comm_owned_) ((void)0)
#define SM90_MOE_PROF_TILE_STORE_END(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_, is_l1_, exp_, mb_, nb_, comm_owned_) ((void)0)
#endif

// Role 3: Math WG open/close & Bar2 / Combine hooks
#define SM90_MOE_PROF_MATH_OPEN(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint32_t _trk = kWeaveSm90ProfTrackMathWG0 + (wg_idx_); \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), _trk, \
                kWeaveSm90FiTagOpen | _trk, sm90_weave_prof_smid()); \
        } \
    } while (0)

#define SM90_MOE_PROF_MATH_CLOSE(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint32_t _trk = kWeaveSm90ProfTrackMathWG0 + (wg_idx_); \
            sm90_weave_prof_emit_now(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT), (sm_idx_), _trk, \
                kWeaveSm90FiTagClose, 0u); \
        } \
    } while (0)

#define SM90_MOE_PROF_BEFORE_BAR2(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((wg_idx_) == 0u) _sl->sm[(sm_idx_)].t_before_nvlink_bar2 = _ts; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), _ts, kWeaveSm90EvCommunication, 4u); \
        } \
    } while (0)

#define SM90_MOE_PROF_AFTER_BAR2(MegaMoEPhaseT, sm_idx_, epi_tid_) \
    do { \
        if ((epi_tid_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            _sl->sm[(sm_idx_)].t_after_nvlink_bar2 = sm90_weave_prof_globaltimer_ns(); \
        } \
    } while (0)

#define SM90_MOE_PROF_COMBINE_BEGIN(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((wg_idx_) == 0u) _sl->sm[(sm_idx_)].t_combine_start = _ts; \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), _ts, \
                kWeaveSm90EvCommunication | kWeaveSm90FiTagEnd, 4u); \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), _ts, \
                kWeaveSm90EvReduction, (wg_idx_)); \
        } \
    } while (0)

#define SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_) \
    do { \
        if ((warp_in_wg_) == 0u && (lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((wg_idx_) == 0u) { \
                _sl->sm[(sm_idx_)].t_before_nvlink_bar2 = _ts; \
                _sl->sm[(sm_idx_)].t_after_nvlink_bar2 = _ts; \
                _sl->sm[(sm_idx_)].t_combine_start = _ts; \
            } \
            sm90_weave_prof_emit_rec(_sl, (sm_idx_), kWeaveSm90ProfTrackMathWG0 + (wg_idx_), _ts, \
                kWeaveSm90EvReduction, (wg_idx_)); \
        } \
    } while (0)

#define SM90_MOE_PROF_COMBINE_END_AND_CLOSE(MegaMoEPhaseT, sm_idx_, wg_idx_, warp_in_wg_, lane_idx_) \
    do { \
        if ((lane_idx_) == 0u && sm90_weave_prof_raw_ptr != nullptr && (sm_idx_) < kWeaveSm90ProfMaxSMs) { \
            const uint64_t _ts = sm90_weave_prof_globaltimer_ns(); \
            auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhaseT); \
            if ((wg_idx_) < 4u) { \
                atomicMax(reinterpret_cast<unsigned long long*>(&_sl->sm[(sm_idx_)].t_wg_combine_end[(wg_idx_)]), \
                          static_cast<unsigned long long>(_ts)); \
            } \
            if ((warp_in_wg_) == 0u) { \
                const uint32_t _trk = kWeaveSm90ProfTrackMathWG0 + (wg_idx_); \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), _trk, _ts, kWeaveSm90EvReduction | kWeaveSm90FiTagEnd, (wg_idx_)); \
                sm90_weave_prof_emit_rec(_sl, (sm_idx_), _trk, _ts, kWeaveSm90FiTagClose, 0u); \
            } \
        } \
    } while (0)

#else  // SM90_MOE_PROF == 0 (100% zero-cost compile-time gate)

#define SM90_MOE_PROF_KERNEL_ARG_DECL
#define SM90_MOE_PROF_CORE_ARG_DECL
#define SM90_MOE_PROF_KERNEL_ARG_PASS

#define SM90_MOE_PROF_CTA_ENTRY(...)                  ((void)0)
#define SM90_MOE_PROF_AFTER_CTA_INIT(...)             ((void)0)
#define SM90_MOE_PROF_DISP_OPEN(...)                  ((void)0)
#define SM90_MOE_PROF_SPLIT_L2_PROLOGUE_BEGIN(...)    ((void)0)
#define SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(...)      ((void)0)
#define SM90_MOE_PROF_DISP_CLEANUP_BEGIN(...)         ((void)0)
#define SM90_MOE_PROF_DISP_CLEANUP_END(...)           ((void)0)
#define SM90_MOE_PROF_DISP_BAR3_END(...)              ((void)0)
#define SM90_MOE_PROF_DISP_CLOSE(...)                 ((void)0)
#define SM90_MOE_PROF_NOTIFY_BEGIN(...)               ((void)0)
#define SM90_MOE_PROF_BEFORE_BAR1(...)                ((void)0)
#define SM90_MOE_PROF_AFTER_BAR1(...)                 ((void)0)
#define SM90_MOE_PROF_BEFORE_PULL(...)                ((void)0)
#define SM90_MOE_PROF_AFTER_PULL(...)                 ((void)0)
#define SM90_MOE_PROF_HEAD_PULL_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_HEAD_PULL_END(...)              ((void)0)
#define SM90_MOE_PROF_ROLE_PHASE_BEGIN(...)           ((void)0)
#define SM90_MOE_PROF_ROLE_PHASE_END(...)             ((void)0)
#define SM90_MOE_PROF_ROLE_SYNC_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_ROLE_SYNC_END(...)              ((void)0)
#define SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(...)      ((void)0)
#define SM90_MOE_PROF_INTERLEAVE_TILE_END(...)        ((void)0)
#define SM90_MOE_PROF_DISP_SCAT_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_DISP_SCAT_END(...)              ((void)0)
#define SM90_MOE_PROF_DISP_COMB_BEGIN(...)            ((void)0)
#define SM90_MOE_PROF_DISP_COMB_END(...)              ((void)0)
#define SM90_MOE_PROF_TMA_OPEN(...)                   ((void)0)
#define SM90_MOE_PROF_TMA_CLOSE(...)                  ((void)0)
#define SM90_MOE_PROF_TMA_COMB_BEGIN(...)             ((void)0)
#define SM90_MOE_PROF_TMA_COMB_END(...)               ((void)0)
#define SM90_MOE_PROF_TMA_A_COUNT_TILE(...)           ((void)0)
#define SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(...)        ((void)0)
#define SM90_MOE_PROF_TMA_TILE_LOAD_END(...)          ((void)0)
#define SM90_MOE_PROF_TILE_MMA_BEGIN(...)             ((void)0)
#define SM90_MOE_PROF_TILE_MMA_END(...)               ((void)0)
#define SM90_MOE_PROF_TILE_STORE_BEGIN(...)           ((void)0)
#define SM90_MOE_PROF_TILE_STORE_END(...)             ((void)0)
#define SM90_MOE_PROF_MATH_OPEN(...)                  ((void)0)
#define SM90_MOE_PROF_MATH_CLOSE(...)                 ((void)0)
#define SM90_MOE_PROF_BEFORE_BAR2(...)                ((void)0)
#define SM90_MOE_PROF_AFTER_BAR2(...)                 ((void)0)
#define SM90_MOE_PROF_COMBINE_BEGIN(...)              ((void)0)
#define SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(...)      ((void)0)
#define SM90_MOE_PROF_COMBINE_END_AND_CLOSE(...)      ((void)0)

#endif  // SM90_MOE_PROF

}  // namespace deep_gemm
