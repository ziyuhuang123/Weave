#include "include/megamoe_amd_ep8__01_phase_01.hpp"
#include "include/megamoe_amd_ep8__02_attribute.hpp"
#include "include/megamoe_amd_ep8__03_stage_1_gather_ids_live_in_the_u.hpp"
#if WEAVE_BN2_MODE == 64
  const bool use_bn64 = true;
#elif WEAVE_BN2_MODE == 128
  const bool use_bn64 = false;
#else
  // Avoid dropping from BN2=256 to BN2=64 when BN2=256 already fills >1 wave
  // across the GEMM CUs (prevents 4x scheduler-claim cliff on H=2048 small S).
  const bool narrow_candidate = (init_m_tiles >= 16u) && (init_m_tiles * n2_blocks <= 320u);
  const bool narrow_needed = split_128 || ((n2_blocks & 1u) != 0u) ||
                             (init_m_tiles * (n2_blocks >> 1u) <= V1864_GEMM_CTAS);
  const bool use_bn64 = narrow_candidate && narrow_needed;
#endif
#include "include/megamoe_amd_ep8__04_phase_04.hpp"
#include "include/megamoe_amd_ep8__05_phase_05.hpp"
