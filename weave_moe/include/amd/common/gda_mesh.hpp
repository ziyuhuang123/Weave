// GPU-direct transport for every cross-node peer in the NODEDUP production
// path: the rail carries direct dispatch, while return traffic is all-to-all.
// Host code only creates/connects the QPs and prepares the provider-owned rings;
// every forward-data post, doorbell, CQ poll and CQ tail update runs on device.
#pragma once
#include "gda_mesh__01_ahview.hpp"
#include "gda_mesh__02_post_one.hpp"
#include "gda_mesh__03_drain_all.hpp"
