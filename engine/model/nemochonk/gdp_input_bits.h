#pragma once

#include "zero_skip.h"

namespace crucible::nemochonk {

inline int GdpInputBits() {
  static const int bits = [] {
    const char* text = SwitchText("CRUCIBLE_NEMO_GDP_INPUT_BITS");
    const std::string_view value = text ? text : "4";
    Require(value == "4" || value == "6", "CRUCIBLE_NEMO_GDP_INPUT_BITS must be 4 or 6");
    return value[0] - '0';
  }();
  return bits;
}

}  // namespace crucible::nemochonk
