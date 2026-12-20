// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Modified for vwedjat.

#include "layers/sampling.hpp"

#include <algorithm>
#include <stdexcept>

namespace vwedjat {

ggml_tensor * sample_token(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * uniform,
                           float temperature, int top_k) {
    if (logits->type != GGML_TYPE_F32 || !ggml_is_vector(logits) || logits->ne[0] < 1) {
        throw std::logic_error("sample_token expects one nonempty F32 logit vector");
    }
    if (!uniform || temperature <= 0 || top_k < 2) return ggml_argmax(ctx, logits);
    if (uniform->type != GGML_TYPE_F32 || !ggml_is_scalar(uniform)) {
        throw std::logic_error("sample_token expects one F32 uniform draw");
    }

    const int k = int(std::min<int64_t>(top_k, logits->ne[0]));
    auto gather = [ctx](ggml_tensor * values, ggml_tensor * ids) {
        auto * rows = ggml_reshape_2d(ctx, values, 1, values->ne[0]);
        return ggml_reshape_1d(ctx, ggml_get_rows(ctx, rows, ids), ids->ne[0]);
    };
    // TOP_K has no ordering guarantee. Accumulate in descending logit order
    // to match the host sampler for distinct logits away from CDF boundaries.
    auto * ids = ggml_top_k(ctx, logits, k);
    auto * candidates = gather(logits, ids);
    auto * order = ggml_argsort(ctx, candidates, GGML_SORT_ORDER_DESC);
    auto * sorted = gather(candidates, order);
    auto * probs = ggml_soft_max(ctx, ggml_scale(ctx, sorted, 1.0f / temperature));
    auto * cdf = ggml_cumsum(ctx, probs);

    // Count the suffix strictly above the draw. If rounding leaves the final
    // CDF below the draw, the last candidate absorbs the remaining mass.
    auto * suffix = ggml_sum(ctx, ggml_step(ctx, ggml_sub(ctx, cdf, uniform)));
    auto * count = ggml_clamp(ctx, suffix, 1.0f, float(k));
    auto * rank = ggml_cast(ctx, ggml_scale_bias(ctx, count, -1.0f, float(k)), GGML_TYPE_I32);
    return gather(ids, gather(order, rank));
}

} // namespace vwedjat
