#pragma once

#include <torch/script.h>

namespace minizero::network {

// Return a copy of the (already loaded, evaluation mode) network that computes the same function faster on a GPU:
//   - batch normalization is folded into the preceding convolution
//   - convolutions run in channels-last memory format
//   - if use_fp16 is true, the network computes in half precision; its inputs and outputs are still 32-bit floats
// Only the TorchScript graph is rewritten, so existing model files work and the callers do not change.
// The outputs are not bitwise identical to those of the original network.
torch::jit::script::Module optimizeForInference(const torch::jit::script::Module& network, bool use_fp16);

} // namespace minizero::network
