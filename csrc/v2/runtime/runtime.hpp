#pragma once

// Shared with weave: this header pulls in no weave device header, so the v2 translation
// unit can use the same JIT/runtime singleton as the rest of the extension.
#include "../../runtime/runtime.hpp"

#include "driver_compat.hpp"
#include "locality_domain.hpp"
