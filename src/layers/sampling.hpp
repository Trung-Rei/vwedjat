#pragma once

#include <ggml.h>

namespace vwedjat {

// One F32 logit vector -> one I32 vocabulary id. Pass a scalar F32 input in
// [0, 1) for a draw, or nullptr for greedy decoding.
ggml_tensor * sample_token(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * uniform,
                           float temperature, int top_k);

} // namespace vwedjat
