// Copyright (c) Kyutai, all rights reserved.
// SPDX-License-Identifier: MIT
//
// Modified for vwedjat.
//
// Moshi's language model (moshi/models/lm.py), one step per 12.5 Hz frame: the
// Temporal Transformer reads the summed embeddings of the text token and every audio
// codebook and predicts the text token; the DepFormer then predicts the generated
// audio codebooks one after the other, each from the Temporal hidden state and the
// token before it. The sampled ids stay in the graph as embedding indices
// until all codebooks of the frame are ready.

#include "models/moshi_s2s_streaming/moshi_s2s_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "layers/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace vwedjat::moshi_s2s_streaming {

namespace {

constexpr float kRmsEps = 1e-8f;

std::vector<LayerWeights> declare_layers(ModelLoader & ml, const std::string & prefix, uint32_t n, int64_t dim, int64_t ffn) {
    std::vector<LayerWeights> layers;
    for (uint32_t i = 0; i < n; ++i) {
        const std::string b = prefix + "transformer.layers." + std::to_string(i) + ".";
        LayerWeights l;
        l.norm1    = ml.require(b + "norm1.alpha", {dim});
        l.in_proj  = ml.require(b + "self_attn.in_proj_weight", {dim, 3 * dim});
        l.out_proj = ml.require(b + "self_attn.out_proj.weight", {dim, dim});
        l.norm2    = ml.require(b + "norm2.alpha", {dim});
        l.ff_in    = ml.require(b + "gating.linear_in.weight", {dim, 2 * ffn});
        l.ff_out   = ml.require(b + "gating.linear_out.weight", {ffn, dim});
        layers.push_back(l);
    }
    return layers;
}

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * alpha) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, kRmsEps), alpha);
}

} // namespace

int32_t pick_token(const float * logits, int n, float temp, int top_k, std::mt19937_64 * rng) {
    if (n <= 0) throw std::logic_error("moshi-s2s-streaming: pick_token over no logits");
    if (!rng || temp <= 0.0f || top_k < 2) return int32_t(std::max_element(logits, logits + n) - logits);
    const int k = std::min(top_k, n);
    std::vector<int32_t> ids(static_cast<size_t>(n));
    std::iota(ids.begin(), ids.end(), 0);
    // ties go to the lower id, so the draw does not depend on the sort
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [logits](int32_t a, int32_t b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    std::vector<double> w(static_cast<size_t>(k));
    double sum = 0;
    for (int j = 0; j < k; ++j) sum += w[size_t(j)] = std::exp(double(logits[ids[size_t(j)]] - logits[ids[0]]) / temp);
    // 53 random bits: the same draw on every standard library
    double u = double((*rng)() >> 11) * 0x1.0p-53 * sum;
    for (int j = 0; j < k - 1; ++j) {
        if ((u -= w[size_t(j)]) < 0) return ids[size_t(j)];
    }
    return ids[size_t(k - 1)];
}

LmWeights LmWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t dim = p.dim, dep = p.dep_dim;
    LmWeights w;
    w.text_emb    = ml.require("text_emb.weight", {dim, int64_t(p.text_card) + 1});
    w.text_linear = ml.require("text_linear.weight", {dim, p.text_card});
    w.out_norm    = ml.require("out_norm.alpha", {dim});
    for (uint32_t i = 0; i < p.n_q; ++i) {
        w.emb.push_back(ml.require("emb." + std::to_string(i) + ".weight", {dim, int64_t(p.card) + 1}));
    }
    w.layers = declare_layers(ml, "", p.n_layers, dim, p.ffn_dim);
    for (uint32_t i = 0; i < p.dep_q; ++i) {
        const std::string b = "depformer." + std::to_string(i) + ".";
        Step s;
        s.linear_in  = ml.require(b + "linear_in.weight", {dim, dep});
        s.linear_out = ml.require(b + "linear_out.weight", {dep, p.card});
        s.emb        = ml.require(b + "emb.weight", {dep, int64_t(i == 0 ? p.text_card : p.card) + 1});
        s.layers     = declare_layers(ml, b, p.dep_layers, dep, p.dep_ffn_dim);
        w.steps.push_back(std::move(s));
    }
    return w;
}

Lm::Lm(const Shared & s, GraphRunner & gr, int max_slots)
    : s_(s), sampling_(s.sampling), gr_(gr), max_slots_(max_slots), state_(2 * (size_t(s.p.n_layers) + s.p.dep_layers)) {
    const Params & p = s.p;
    main_  = KvCache::create(state_.ctx(), int(p.n_layers), p.dim, int(p.n_heads), int(p.context), max_slots);
    // positions 0 .. dep_q - 1 of one frame
    depth_ = KvCache::create(state_.ctx(), int(p.dep_layers), p.dep_dim, int(p.dep_heads), int(p.dep_q), 1);
    state_.allocate(gr.device(), "the LM caches (" + std::to_string(p.kv_bytes() >> 20) + " MiB per slot)");
}

ggml_tensor * Lm::transformer(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * x, const std::vector<LayerWeights> & layers,
                              const KvCache & cache, int slot, int64_t offset, ggml_tensor * rope_pos) const {
    for (size_t i = 0; i < layers.size(); ++i) {
        const LayerWeights & l = layers[i];
        ggml_tensor * qkv  = ggml_mul_mat(ctx, l.in_proj, rms_norm(ctx, x, l.norm1));
        ggml_tensor * attn = attention(ctx, gf, qkv, cache, i, slot, offset, rope_pos, nullptr);
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, l.out_proj, attn));
        ggml_tensor * gate = ggml_mul_mat(ctx, l.ff_in, rms_norm(ctx, x, l.norm2));
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, l.ff_out, ggml_swiglu(ctx, gate)));
    }
    return x;
}

namespace {

// A single CPU task keeps the double-precision sampler and the stream's RNG
// sequence. Every draw depends on the preceding token through its embedding.
struct HeadSampler {
    float temperature;
    int top_k;
    std::mt19937_64 * rng;

    bool stochastic() const { return rng && temperature > 0 && top_k >= 2; }

    static void draw_cpu(ggml_tensor * dst, int ith, int, void * data) {
        if (ith != 0) return;
        const auto & sampler = *static_cast<HeadSampler *>(data);
        auto * logits = dst->src[0];
        const int n = int(ggml_nelements(logits));
        *static_cast<int32_t *>(dst->data) =
            pick_token(ggml_get_data_f32(logits), n, sampler.temperature, sampler.top_k, sampler.rng);
    }
};

} // namespace

std::vector<int32_t> Lm::step(int slot, int64_t position, const std::vector<int32_t> & tokens, std::mt19937_64 & rng) {
    const Params & p = s_.p;
    if (slot < 0 || slot >= max_slots_) {
        throw std::logic_error("moshi-s2s-streaming: slot " + std::to_string(slot) + " outside the LM's " +
                               std::to_string(max_slots_) + " slots");
    }
    if (int(tokens.size()) != p.n_inputs()) {
        throw std::logic_error("moshi-s2s-streaming: the LM takes " + std::to_string(p.n_inputs()) + " tokens per step, got " +
                               std::to_string(tokens.size()));
    }
    metrics::Span span("moshi_lm");
    // Each phase of the step is a span of its own (build, alloc, upload, compute,
    // read), so the trace tells host overhead from device time.
    std::optional<metrics::Span> phase;
    phase.emplace("build");
    const LmWeights & w = s_.lm;
    ggml_context *    ctx = gr_.begin();
    ggml_cgraph *     gf  = ggml_new_graph_custom(ctx, GraphRunner::kMaxNodes, false);
    GraphInputs       in;

    // audio codebooks first, then text: the order of Moshi's sum, which floats keep
    ggml_tensor * x = nullptr;
    for (uint32_t i = 0; i < p.n_q; ++i) {
        ggml_tensor * e = ggml_get_rows(ctx, w.emb[i], in.i32(ctx, tokens[1 + i]));
        x = x ? ggml_add(ctx, x, e) : e;
    }
    x = ggml_add(ctx, x, ggml_get_rows(ctx, w.text_emb, in.i32(ctx, tokens[0])));
    x = transformer(ctx, gf, x, w.layers, main_, slot, position, in.i32(ctx, int32_t(position)));
    x = rms_norm(ctx, x, w.out_norm);

    const bool cpu = ggml_backend_dev_type(gr_.device()) == GGML_BACKEND_DEVICE_TYPE_CPU;
    auto * gen = sampling_.greedy ? nullptr : &rng;
    HeadSampler text{sampling_.temp_text, sampling_.top_k_text, gen};
    HeadSampler audio{sampling_.temp_audio, sampling_.top_k_audio, gen};
    ggml_tensor * draws = nullptr;
    if (!cpu) {
        std::vector<float> values;
        for (int i = 0; i < p.n_outputs(); ++i) {
            // The high 24 bits convert to float without rounding up to 1.
            if ((i == 0 ? text : audio).stochastic()) values.push_back(float(rng() >> 40) * 0x1.0p-24f);
        }
        if (!values.empty()) draws = in.f32(ctx, std::move(values));
    }
    size_t next = 0;
    auto sample = [&](ggml_tensor * logits, HeadSampler & head) {
        if (cpu) {
            return ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, &logits, 1, HeadSampler::draw_cpu, 1, &head);
        }
        auto * u = head.stochastic() ? ggml_view_1d(ctx, draws, 1, next++ * sizeof(float)) : nullptr;
        return sample_token(ctx, logits, u, head.temperature, head.top_k);
    };

    ggml_tensor * token = sample(ggml_mul_mat(ctx, w.text_linear, x), text);
    ggml_tensor * frame = token;
    for (uint32_t i = 0; i < p.dep_q; ++i) {
        const auto & step = w.steps[i];
        auto * h = ggml_add(ctx, ggml_mul_mat(ctx, step.linear_in, x), ggml_get_rows(ctx, step.emb, token));
        // Expanding the cache writes in codebook order makes positions 0..i
        // visible to the current query before the next codebook starts.
        h = transformer(ctx, gf, h, step.layers, depth_, 0, i, nullptr);
        token = sample(ggml_mul_mat(ctx, step.linear_out, h), audio);
        frame = ggml_concat(ctx, frame, token, 0);
    }
    ggml_set_output(frame);
    ggml_build_forward_expand(gf, frame);
    phase.emplace("alloc");
    gr_.alloc(gf);
    phase.emplace("upload");
    in.upload();
    phase.emplace("compute");
    gr_.compute(gf);
    phase.emplace("read");
    std::vector<int32_t> out(size_t(p.n_outputs()));
    ggml_backend_tensor_get(frame, out.data(), 0, ggml_nbytes(frame));
    return out;
}

} // namespace vwedjat::moshi_s2s_streaming
