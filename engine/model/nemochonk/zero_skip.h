#pragma once
#include <charconv>
#include <string_view>
#include "loader.h"
#include "schema.h"
#include "../../switches.h"

namespace crucible::nemochonk {
// Read once at load. Nonzero stores the routed W2 by column and is the widest
// decode step that reads a column copy of the shared-expert and dense W2.
inline int ZeroSkipRows() {
  static const int rows = [] {
    const char* text = SwitchText("CRUCIBLE_NEMO_ZERO_SKIP");
    const std::string_view value = text ? text : "0";
    int n = -1;
    const auto end = std::from_chars(value.data(), value.data() + value.size(), n);
    Require(end.ec == std::errc{} && end.ptr == value.data() + value.size() && n >= 0 && n <= 4,
            "CRUCIBLE_NEMO_ZERO_SKIP needs 0..4");
    return n;
  }();
  return rows;
}
inline constexpr uint64_t kColumnCopies = [] {
  uint64_t inner = 0;
  for (const char kind : kPattern) inner += kind == 'E' ? kInner : kind == '-' ? kDenseWidth : 0;
  return inner * kWidth * 11 / 16;
}();
}  // namespace crucible::nemochonk
