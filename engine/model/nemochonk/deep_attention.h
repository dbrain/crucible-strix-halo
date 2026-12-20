#pragma once
#include <string>
#include "loader.h"
#include "kernels/dsa.h"
#include "../../switches.h"

namespace crucible::nemochonk {
// Read once at load. Gathered prompt attention past kDsaPanelLimit changes
// numerics; exact keeps the per-row paged path there.
inline int DeepGatherLimit() {
  static const int limit = [] {
    const char* text = SwitchText("CRUCIBLE_NEMO_DEEP_ATTN");
    const std::string value = text ? text : "gather";
    Require(value == "gather" || value == "exact", "CRUCIBLE_NEMO_DEEP_ATTN needs gather or exact");
    return value == "gather" ? kernels::kDsaGatherLimit : kernels::kDsaPanelLimit;
  }();
  return limit;
}
}  // namespace crucible::nemochonk
