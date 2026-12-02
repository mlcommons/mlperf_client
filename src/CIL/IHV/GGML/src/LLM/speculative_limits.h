#pragma once

namespace cil::IHV::infer {

// DFlash may evaluate its full configured block before truncating the returned
// draft. Reserve room for the pending token as well as the entire block.
constexpr bool DraftBlockFitsContext(int remaining, int block_size) {
  return remaining > block_size;
}

}  // namespace cil::IHV::infer
