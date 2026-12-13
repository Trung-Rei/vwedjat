// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Conv2dSubsampling (encoder_embed) and the Zipformer2 encoder in streaming mode, as
// icefall's streaming_forward functions compute them (zipformer.py, subsampling.py,
// scaling.py), plus joiner.encoder_proj. One stream per call; each slot keeps the
// encoder_embed left pad and six caches per layer on the device.
//
// Tensors are [channels, time] (ne0 = channels); the 2D convs see (W = mel bin,
// H = frame, C).

#include "models/zipformer_asr_streaming/zipformer_asr_streaming.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::zipformer_asr_streaming {

namespace {

// Conv2dSubsampling's channels (layer1_channels, layer2_channels, layer3_channels)
constexpr int64_t kEmbedC1 = 8, kEmbedC2 = 32, kEmbedC3 = 128;
constexpr int64_t kConvNextPad = 3; // (7 - 1) / 2 frames of left context

int64_t embed_width(const Params & p) { return ((int64_t(p.n_mels) - 1) / 2 - 1) / 2; } // 19 bins for 80

std::string stack_prefix(const Params & p, size_t i) {
    const std::string s = "encoder.encoders." + std::to_string(i) + ".";
    return p.downsampling[i] == 1 ? s : s + "encoder.";
}

// The geometry of one stack in a streaming step.
struct Geometry {
    int64_t d, H, qd, vd, pd, ff, K, ds, T, L, kv, P, hid, lp;
};

Geometry geometry(const Params & p, size_t i) {
    Geometry g;
    g.d  = p.dim[i];
    g.H  = p.n_heads[i];
    g.qd = p.query_head_dim;
    g.vd = p.value_head_dim;
    g.pd = p.pos_head_dim;
    g.ff = p.ff_dim[i];
    g.K  = p.kernel[i];
    g.ds = p.downsampling[i];
    g.T  = int64_t(p.chunk_size) / g.ds;
    g.L  = int64_t(p.left_context) / g.ds;
    g.kv = g.L + g.T;
    g.P  = g.L + 2 * g.T - 1; // relative positions -(L + T - 1) .. T - 1
    g.hid = 3 * g.d / 4;      // NonlinAttention hidden channels
    g.lp  = g.K / 2;          // conv cache frames
    return g;
}

Linear linear_w(ModelLoader & ml, const std::string & name, int64_t in, int64_t out, bool bias = true) {
    Linear l;
    l.w = ml.require(name + ".weight", {in, out});
    if (bias) l.b = ml.require(name + ".bias", {out});
    return l;
}

float exp_of_scalar(ModelLoader & ml, const std::string & name) {
    return std::exp(ml.read_host(name, {1})[0]);
}

//
// graph helpers
//

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, const Linear & l) {
    ggml_tensor * y = ggml_mul_mat(ctx, l.w, x);
    return l.b ? ggml_add(ctx, y, l.b) : y;
}

// SwooshL(x) = log(1 + exp(x - 4)) - 0.08 x - 0.035; SwooshR with x - 1 and 0.313261687
ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, float offset, float c) {
    return ggml_sub(ctx, ggml_softplus(ctx, ggml_scale_bias(ctx, x, 1.0f, -offset)), ggml_scale_bias(ctx, x, 0.08f, c));
}
ggml_tensor * swoosh_l(ggml_context * ctx, ggml_tensor * x) { return swoosh(ctx, x, 4.0f, 0.035f); }
ggml_tensor * swoosh_r(ggml_context * ctx, ggml_tensor * x) { return swoosh(ctx, x, 1.0f, 0.313261687f); }

// BiasNorm: x / rms(x - bias) * exp(log_scale); the bias only enters the rms
ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, float scale) {
    ggml_tensor * ms = ggml_mean(ctx, ggml_sqr(ctx, ggml_sub(ctx, x, bias))); // [1, T]
    return ggml_scale(ctx, ggml_div(ctx, x, ggml_sqrt(ctx, ms)), scale);
}

// BypassModule: orig + (x - orig) * scale
ggml_tensor * bypass(ggml_context * ctx, ggml_tensor * orig, ggml_tensor * x, ggml_tensor * scale) {
    return ggml_add(ctx, orig, ggml_mul(ctx, ggml_sub(ctx, x, orig), scale));
}

ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, const Linear & in, const Linear & out) {
    return linear(ctx, swoosh_l(ctx, linear(ctx, x, in)), out);
}

// convert_num_channels: keep the first d channels, or pad with zeros
ggml_tensor * to_channels(ggml_context * ctx, ggml_tensor * x, int64_t d) {
    if (d == x->ne[0]) return x;
    if (d < x->ne[0]) return ggml_cont(ctx, ggml_view_2d(ctx, x, d, x->ne[1], x->nb[1], 0));
    return ggml_pad(ctx, x, int(d - x->ne[0]), 0, 0, 0);
}

// SimpleDownsample: a softmax-weighted average of every ds frames
ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, int64_t ds) {
    const int64_t d = x->ne[0], T = x->ne[1] / ds;
    ggml_tensor * w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, bias), 1, ds, 1);
    ggml_tensor * y = ggml_mul(ctx, ggml_reshape_3d(ctx, x, d, ds, T), w);         // [d, ds, T]
    y = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3)));       // [1, d, T]
    return ggml_reshape_2d(ctx, y, d, T);
}

// SimpleUpsample: each frame ds times
ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int64_t ds) {
    const int64_t d = x->ne[0], T = x->ne[1];
    ggml_tensor * y = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, d, 1, T), d, ds, T, 1);
    return ggml_reshape_2d(ctx, y, d, ds * T);
}

// The convs of ggml with an F32 im2col: ggml's own make it F16, which costs the
// activations precision.
ggml_tensor * conv2d(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int s1, int p0, int p1) {
    ggml_tensor * im2col = ggml_im2col(ctx, a, b, s0, s1, p0, p1, 1, 1, true, GGML_TYPE_F32); // [N, OH, OW, IC * KH * KW]
    ggml_tensor * r = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
                                   ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1] * a->ne[2], a->ne[3]));
    r = ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2], im2col->ne[3], a->ne[3]);
    return ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2)); // [OW, OH, OC, N]
}

ggml_tensor * conv2d_dw(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int p0, int p1) {
    ggml_tensor * na = ggml_reshape_4d(ctx, a, a->ne[0], a->ne[1], 1, a->ne[2] * a->ne[3]);
    ggml_tensor * im2col = ggml_im2col(ctx, na, ggml_reshape_4d(ctx, b, b->ne[0], b->ne[1], 1, b->ne[2] * b->ne[3]),
                                       1, 1, p0, p1, 1, 1, true, GGML_TYPE_F32);
    ggml_tensor * nb = ggml_reshape_4d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1], b->ne[2], b->ne[3]);
    na = ggml_reshape_4d(ctx, na, na->ne[0] * na->ne[1], na->ne[2], na->ne[3], 1);
    ggml_tensor * r = ggml_mul_mat(ctx, na, nb);
    return ggml_reshape_4d(ctx, r, im2col->ne[1], im2col->ne[2], b->ne[2], b->ne[3]); // [OW, OH, C, N]
}

// depthwise conv1d of x [frames, C] with kernel a [K, 1, C]: [frames + 2 p - K + 1, C]
ggml_tensor * conv1d_dw(ggml_context * ctx, ggml_tensor * a, ggml_tensor * x, int p) {
    ggml_tensor * nb = ggml_reshape_4d(ctx, x, x->ne[0], 1, x->ne[1], 1);
    ggml_tensor * im2col = ggml_im2col(ctx, a, nb, 1, 0, p, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * r = ggml_mul_mat(ctx, im2col, a);
    return ggml_reshape_2d(ctx, r, r->ne[0], r->ne[2]);
}

// conv bias over (W, H, C)
ggml_tensor * add_channel_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b) {
    return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

// out[h][i][j] = x[h][i][j + T - 1 - i] for j < kv (the as_strided of icefall's
// RelPositionMultiheadAttentionWeights): pad one in front, fold, drop the first row
ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * x, int64_t kv) {
    const int64_t P = x->ne[0], T = x->ne[1], H = x->ne[2];
    x = ggml_pad_ext(ctx, x, 0, 1, 0, 0, 0, 0, 0, 0); // right-pad, then roll the zero to the front
    x = ggml_roll(ctx, x, 1, 0, 0, 0);
    x = ggml_reshape_3d(ctx, x, T, P + 1, H);
    x = ggml_cont(ctx, ggml_view_3d(ctx, x, T, P, H, x->nb[1], x->nb[2], size_t(T) * ggml_element_size(x)));
    x = ggml_reshape_3d(ctx, x, P, T, H);
    return ggml_cont(ctx, ggml_view_3d(ctx, x, kv, T, H, x->nb[1], x->nb[2], 0));
}

// [cache (n frames) | x] along `dim` of a slot's cache; stores the last n frames back
ggml_tensor * with_cache(ggml_context * ctx, ggml_tensor * cache, ggml_tensor * x, int dim, std::vector<ggml_tensor *> & stores) {
    ggml_tensor * full = ggml_concat(ctx, cache, x, dim);
    const int64_t n = cache->ne[dim], T = x->ne[dim];
    ggml_tensor * last = dim == 1
        ? ggml_view_2d(ctx, full, cache->ne[0], n, full->nb[1], size_t(T) * full->nb[1])
        : ggml_view_2d(ctx, full, n, cache->ne[1], full->nb[1], size_t(T) * full->nb[0]);
    stores.push_back(ggml_cpy(ctx, last, cache));
    return full;
}

ggml_tensor * slot_view(ggml_context * ctx, ggml_tensor * t, int slot) {
    return ggml_view_2d(ctx, t, t->ne[0], t->ne[1], t->nb[1], size_t(slot) * t->nb[2]);
}

// The compact relative positional encoding of positions -(L + T - 1) .. T - 1, [pos_dim]
// per row (CompactRelPositionalEncoding, length_factor = 1).
std::vector<float> compact_rel_pos(int64_t pos_dim, int64_t L, int64_t T) {
    const double compression = std::sqrt(double(pos_dim));
    const double length_scale = double(pos_dim) / (2.0 * 3.14159265358979323846);
    const int64_t rows = L + 2 * T - 1;
    std::vector<float> pe(size_t(rows * pos_dim));
    for (int64_t r = 0; r < rows; ++r) {
        const double x = double(r - (L + T - 1));
        const double sign = x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0;
        const double xc = compression * sign * (std::log(std::fabs(x) + compression) - std::log(compression));
        const double a = std::atan(xc / length_scale);
        for (int64_t k = 0; k < pos_dim / 2; ++k) {
            pe[size_t(r * pos_dim + 2 * k)]     = float(std::cos(a * double(k + 1)));
            pe[size_t(r * pos_dim + 2 * k + 1)] = float(std::sin(a * double(k + 1)));
        }
        pe[size_t(r * pos_dim + pos_dim - 1)] = 1.0f; // for bias
    }
    return pe;
}

} // namespace

uint32_t Params::max_dim() const {
    uint32_t m = 0;
    for (uint32_t d : dim) m = std::max(m, d);
    return m;
}

EncoderWeights EncoderWeights::declare(ModelLoader & ml, const Params & p) {
    EncoderWeights w;
    const int64_t d0 = p.dim[0];
    const int64_t shapes[3][4] = {{3, 3, 1, kEmbedC1}, {3, 3, kEmbedC1, kEmbedC2}, {3, 3, kEmbedC2, kEmbedC3}};
    // nn.Sequential indices of the three convs in the 2023 checkpoints, whose training-only
    // Balancer modules sit between them (identity at inference)
    const char *  ids[3] = {"0", "4", "7"};
    for (int i = 0; i < 3; ++i) {
        const std::string n = std::string("encoder_embed.conv.") + ids[i];
        w.conv_w[i] = ml.require(n + ".weight", {shapes[i][0], shapes[i][1], shapes[i][2], shapes[i][3]});
        w.conv_b[i] = ml.require(n + ".bias", {shapes[i][3]});
    }
    w.cnx_dw_w = ml.require("encoder_embed.convnext.depthwise_conv.weight", {7, 7, 1, kEmbedC3});
    w.cnx_dw_b = ml.require("encoder_embed.convnext.depthwise_conv.bias", {kEmbedC3});
    w.cnx_pw1  = linear_w(ml, "encoder_embed.convnext.pointwise_conv1", kEmbedC3, 3 * kEmbedC3);
    w.cnx_pw2  = linear_w(ml, "encoder_embed.convnext.pointwise_conv2", 3 * kEmbedC3, kEmbedC3);
    w.embed_out = linear_w(ml, "encoder_embed.out", embed_width(p) * kEmbedC3, d0);
    w.embed_norm_b = ml.require("encoder_embed.out_norm.bias", {d0});
    w.embed_norm_scale = exp_of_scalar(ml, "encoder_embed.out_norm.log_scale");

    for (size_t i = 0; i < p.n_stacks(); ++i) {
        const Geometry g = geometry(p, i);
        const std::string pre = stack_prefix(p, i);
        StackWeights st;
        if (g.ds != 1) {
            const std::string s = "encoder.encoders." + std::to_string(i) + ".";
            st.downsample   = ml.require(s + "downsample.bias", {g.ds});
            st.out_combiner = ml.require(s + "out_combiner.bypass_scale", {g.d});
        }
        const int64_t ffs[3] = {g.ff * 3 / 4, g.ff, g.ff * 5 / 4};
        for (uint32_t l = 0; l < p.n_layers[i]; ++l) {
            const std::string n = pre + "layers." + std::to_string(l) + ".";
            LayerWeights L;
            L.attn_in  = linear_w(ml, n + "self_attn_weights.in_proj", g.d, (2 * g.qd + g.pd) * g.H);
            L.attn_pos = ml.require(n + "self_attn_weights.linear_pos.weight", {p.pos_dim, g.pd * g.H});
            for (int f = 0; f < 3; ++f) {
                const std::string ff = n + "feed_forward" + std::to_string(f + 1);
                L.ff_in[f]  = linear_w(ml, ff + ".in_proj", g.d, ffs[f]);
                L.ff_out[f] = linear_w(ml, ff + ".out_proj", ffs[f], g.d);
            }
            L.na_in  = linear_w(ml, n + "nonlin_attention.in_proj", g.d, 3 * g.hid);
            L.na_out = linear_w(ml, n + "nonlin_attention.out_proj", g.hid, g.d);
            for (int a = 0; a < 2; ++a) {
                const std::string sa = n + "self_attn" + std::to_string(a + 1);
                L.sa_in[a]  = linear_w(ml, sa + ".in_proj", g.d, g.vd * g.H);
                L.sa_out[a] = linear_w(ml, sa + ".out_proj", g.vd * g.H, g.d);
                const std::string cm = n + "conv_module" + std::to_string(a + 1);
                ConvModuleWeights & c = L.conv[a];
                const Linear in = linear_w(ml, cm + ".in_proj", g.d, 2 * g.d), out = linear_w(ml, cm + ".out_proj", g.d, g.d);
                c.in_w = in.w; c.in_b = in.b; c.out_w = out.w; c.out_b = out.b;
                c.causal_w    = ml.require(cm + ".depthwise_conv.causal_conv.weight", {(g.K + 1) / 2, 1, g.d});
                c.causal_b    = ml.require(cm + ".depthwise_conv.causal_conv.bias", {g.d});
                c.chunk_w     = ml.require(cm + ".depthwise_conv.chunkwise_conv.weight", {g.K, 1, g.d});
                c.chunk_b     = ml.require(cm + ".depthwise_conv.chunkwise_conv.bias", {g.d});
                c.chunk_scale = ml.require(cm + ".depthwise_conv.chunkwise_conv_scale", {g.K, g.d, 2});
            }
            L.norm_b     = ml.require(n + "norm.bias", {g.d});
            L.norm_scale = exp_of_scalar(ml, n + "norm.log_scale");
            L.bypass     = ml.require(n + "bypass.bypass_scale", {g.d});
            L.bypass_mid = ml.require(n + "bypass_mid.bypass_scale", {g.d});
            ml.ignore_prefix(n + "bypass_scale"); // used only by the non-streaming forward's layer skipping
            st.layers.push_back(L);
        }
        w.stacks.push_back(st);
    }
    w.downsample_output = ml.require("encoder.downsample_output.bias", {p.output_downsampling});
    w.joiner_enc = linear_w(ml, "joiner.encoder_proj", p.max_dim(), p.joiner_dim);
    return w;
}

Encoder::Encoder(const Shared & s, GraphRunner & gr, int max_slots) : s_(s), gr_(gr), max_slots_(max_slots) {
    const Params & p = s.p;
    size_t n_tensors = 1;
    for (uint32_t n : p.n_layers) n_tensors += 7 * n;
    ggml_init_params params = {ggml_tensor_overhead() * (n_tensors + 1), nullptr, /*no_alloc =*/ true};
    ctx_ = ggml_init(params);
    embed_cache_ = ggml_new_tensor_4d(ctx_, GGML_TYPE_F32, embed_width(p), kConvNextPad, kEmbedC3, max_slots);
    for (size_t i = 0; i < p.n_stacks(); ++i) {
        const Geometry g = geometry(p, i);
        std::vector<LayerState> layers;
        for (uint32_t l = 0; l < p.n_layers[i]; ++l) {
            LayerState st;
            st.key     = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, g.qd * g.H, g.L, max_slots);
            st.nonlin  = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, g.hid, g.L, max_slots);
            st.val[0]  = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, g.vd * g.H, g.L, max_slots);
            st.val[1]  = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, g.vd * g.H, g.L, max_slots);
            st.conv[0] = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, g.lp, g.d, max_slots); // time innermost
            st.conv[1] = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, g.lp, g.d, max_slots);
            st.pos     = ggml_new_tensor_3d(ctx_, GGML_TYPE_F32, g.pd, g.P, g.H);
            layers.push_back(st);
        }
        state_.push_back(layers);
    }
    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(gr.device()));
    if (!buf_) {
        ggml_free(ctx_);
        throw std::runtime_error(std::string("zipformer-asr-streaming: cannot allocate the encoder caches on ") +
                                 ggml_backend_dev_name(gr.device()));
    }
    ggml_backend_buffer_clear(buf_, 0);
    precompute();
}

Encoder::~Encoder() {
    ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

// linear_pos of each layer over its stack's fixed window of relative positions:
// chunk-invariant, so once instead of once per chunk.
void Encoder::precompute() {
    const Params & p = s_.p;
    ggml_context * ctx = gr_.begin();
    ggml_cgraph *  gf  = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> inputs;
    for (size_t i = 0; i < p.n_stacks(); ++i) {
        const Geometry g = geometry(p, i);
        ggml_tensor * pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.pos_dim, g.P);
        ggml_set_input(pe);
        inputs.emplace_back(pe, compact_rel_pos(p.pos_dim, g.L, g.T));
        for (uint32_t l = 0; l < p.n_layers[i]; ++l) {
            ggml_tensor * pos = ggml_mul_mat(ctx, s_.enc.stacks[i].layers[l].attn_pos, pe);       // [pd * H, P]
            pos = ggml_permute(ctx, ggml_reshape_3d(ctx, pos, g.pd, g.H, g.P), 0, 2, 1, 3);          // [pd, P, H]
            ggml_tensor * store = ggml_cpy(ctx, pos, state_[i][l].pos);
            if (!gf) gf = gr_.graph(store);
            else     ggml_build_forward_expand(gf, store);
        }
    }
    gr_.alloc(gf);
    for (auto & [t, data] : inputs) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    gr_.compute(gf);
}

void Encoder::reset_slot(int slot) {
    ggml_backend_tensor_memset(embed_cache_, 0, size_t(slot) * embed_cache_->nb[3], embed_cache_->nb[3]);
    for (const auto & layers : state_) {
        for (const LayerState & st : layers) {
            for (ggml_tensor * t : {st.key, st.nonlin, st.val[0], st.val[1], st.conv[0], st.conv[1]}) {
                ggml_backend_tensor_memset(t, 0, size_t(slot) * t->nb[2], t->nb[2]);
            }
        }
    }
}

void Encoder::forward(int slot, const float * fbank, int64_t processed, std::vector<float> & out) {
    metrics::Span span("encoder");
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    if (slot < 0 || slot >= max_slots_) {
        throw std::runtime_error("zipformer-asr-streaming: slot " + std::to_string(slot) + " outside the encoder's " +
                                 std::to_string(max_slots_) + " slots");
    }

    ggml_context * ctx = gr_.begin();
    std::vector<ggml_tensor *> stores; // cache write-backs, after every read of the cache
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> inputs;

    const int64_t frames = p.window_frames();
    ggml_tensor * feats = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.n_mels, frames);
    ggml_set_input(feats);

    // encoder_embed: three convs (SwooshR), ConvNeXt with a cached left pad, linear, BiasNorm
    ggml_tensor * x = ggml_reshape_4d(ctx, feats, p.n_mels, frames, 1, 1);
    x = swoosh_r(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[0], x, 1, 1, 1, 0), w.conv_b[0])); // padding (0, 1)
    x = swoosh_r(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[1], x, 2, 2, 0, 0), w.conv_b[1]));
    x = swoosh_r(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[2], x, 2, 1, 0, 0), w.conv_b[2])); // stride (1, 2)
    const int64_t F = x->ne[0], T0 = x->ne[1] - kConvNextPad, C = x->ne[2];
    if (T0 != int64_t(p.chunk_size) || F != embed_width(p)) {
        throw std::logic_error("zipformer-asr-streaming: encoder_embed gave " + std::to_string(T0) + " frames of " +
                               std::to_string(F) + " bins, expected " + std::to_string(p.chunk_size) + " of " +
                               std::to_string(embed_width(p)));
    }
    {
        ggml_tensor * bypass_in = ggml_view_3d(ctx, x, F, T0, C, x->nb[1], x->nb[2], 0);
        ggml_tensor * cache = ggml_view_3d(ctx, embed_cache_, F, kConvNextPad, C, embed_cache_->nb[1], embed_cache_->nb[2],
                                           size_t(slot) * embed_cache_->nb[3]);
        ggml_tensor * xx = ggml_concat(ctx, cache, x, 1); // [F, 3 + T0 + 3, C]
        // the new left pad: frames T0 .. T0 + 3 of [cache | x], not the lookahead
        stores.push_back(ggml_cpy(ctx, ggml_view_3d(ctx, xx, F, kConvNextPad, C, xx->nb[1], xx->nb[2], size_t(T0) * xx->nb[1]), cache));
        ggml_tensor * y = add_channel_bias(ctx, conv2d_dw(ctx, w.cnx_dw_w, xx, 3, 0), w.cnx_dw_b); // [F, T0, C]
        y = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3)), C, F * T0);   // [C, F * T0]
        y = linear(ctx, swoosh_l(ctx, linear(ctx, y, w.cnx_pw1)), w.cnx_pw2);
        y = ggml_add(ctx, ggml_reshape_3d(ctx, y, C, F, T0), ggml_cont(ctx, ggml_permute(ctx, bypass_in, 1, 2, 0, 3)));
        // (b, c, t, f) -> (b, t, c * f): the bin innermost
        y = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3)), F * C, T0);
        x = bias_norm(ctx, linear(ctx, y, w.embed_out), w.embed_norm_b, w.embed_norm_scale);   // [d0, T0]
    }

    // the stacks
    std::vector<ggml_tensor *> outputs;
    for (size_t i = 0; i < p.n_stacks(); ++i) {
        const Geometry g = geometry(p, i);
        const StackWeights & sw = w.stacks[i];

        // icefall's src_key_padding_mask[..., ::ds]: the left cache frames not filled yet
        ggml_tensor * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, g.kv);
        ggml_set_input(mask);
        std::vector<float> m(size_t(g.kv), 0.0f);
        for (int64_t k = 0; k < g.L; ++k) {
            if (processed <= int64_t(p.left_context) - 1 - k * g.ds) m[size_t(k)] = -INFINITY;
        }
        inputs.emplace_back(mask, std::move(m));

        ggml_tensor * src_orig = to_channels(ctx, x, g.d);
        ggml_tensor * src = g.ds == 1 ? src_orig : downsample(ctx, src_orig, sw.downsample, g.ds);
        for (uint32_t l = 0; l < p.n_layers[i]; ++l) {
            const LayerWeights & Lw = sw.layers[l];
            const LayerState &   st = state_[i][l];
            ggml_tensor * layer_in = src;

            // attention weights from queries, [key cache | keys] and relative positions
            ggml_tensor * a = linear(ctx, src, Lw.attn_in); // [(2 qd + pd) H, T]
            const size_t es = ggml_element_size(a);
            ggml_tensor * q = ggml_cont(ctx, ggml_view_2d(ctx, a, g.qd * g.H, g.T, a->nb[1], 0));
            ggml_tensor * k = ggml_cont(ctx, ggml_view_2d(ctx, a, g.qd * g.H, g.T, a->nb[1], size_t(g.qd * g.H) * es));
            ggml_tensor * pq = ggml_cont(ctx, ggml_view_2d(ctx, a, g.pd * g.H, g.T, a->nb[1], size_t(2 * g.qd * g.H) * es));
            ggml_tensor * k_full = with_cache(ctx, slot_view(ctx, st.key, slot), k, 1, stores);  // [qd H, kv]
            ggml_tensor * q_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, q, g.qd, g.H, g.T), 0, 2, 1, 3));       // [qd, T, H]
            ggml_tensor * k_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, k_full, g.qd, g.H, g.kv), 0, 2, 1, 3)); // [qd, kv, H]
            ggml_tensor * p_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, pq, g.pd, g.H, g.T), 0, 2, 1, 3));      // [pd, T, H]
            ggml_tensor * scores = ggml_add(ctx, ggml_mul_mat(ctx, k_p, q_p), rel_shift(ctx, ggml_mul_mat(ctx, st.pos, p_p), g.kv));
            ggml_tensor * attn = ggml_soft_max(ctx, ggml_add(ctx, scores, mask)); // [kv, T, H]

            src = ggml_add(ctx, src, feed_forward(ctx, src, Lw.ff_in[0], Lw.ff_out[0]));

            // NonlinAttention with the first head's weights
            {
                ggml_tensor * na = linear(ctx, src, Lw.na_in); // [3 hid, T]
                const size_t nb = ggml_element_size(na);
                ggml_tensor * s  = ggml_tanh(ctx, ggml_cont(ctx, ggml_view_2d(ctx, na, g.hid, g.T, na->nb[1], 0)));
                ggml_tensor * xv = ggml_mul(ctx, ggml_cont(ctx, ggml_view_2d(ctx, na, g.hid, g.T, na->nb[1], size_t(g.hid) * nb)), s);
                ggml_tensor * y  = ggml_cont(ctx, ggml_view_2d(ctx, na, g.hid, g.T, na->nb[1], size_t(2 * g.hid) * nb));
                ggml_tensor * x_pad = with_cache(ctx, slot_view(ctx, st.nonlin, slot), xv, 1, stores);      // [hid, kv]
                ggml_tensor * attn0 = ggml_view_2d(ctx, attn, g.kv, g.T, attn->nb[1], 0);
                ggml_tensor * o = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, x_pad)), attn0);  // [hid, T]
                src = ggml_add(ctx, src, linear(ctx, ggml_mul(ctx, o, y), Lw.na_out));
            }

            auto self_attention = [&](int idx) {
                ggml_tensor * v = linear(ctx, src, Lw.sa_in[idx]);                                       // [vd H, T]
                ggml_tensor * v_full = with_cache(ctx, slot_view(ctx, st.val[idx], slot), v, 1, stores); // [vd H, kv]
                ggml_tensor * v_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v_full, g.vd, g.H, g.kv), 1, 2, 0, 3)); // [kv, vd, H]
                ggml_tensor * o = ggml_mul_mat(ctx, v_p, attn);                                         // [vd, T, H]
                o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), g.vd * g.H, g.T);
                return linear(ctx, o, Lw.sa_out[idx]);
            };

            // ConvolutionModule: GLU, chunk-causal depthwise conv over [conv cache | chunk], SwooshR
            auto conv_module = [&](int idx) {
                const ConvModuleWeights & c = Lw.conv[idx];
                ggml_tensor * y = ggml_add(ctx, ggml_mul_mat(ctx, c.in_w, src), c.in_b); // [2d, T]
                const size_t yb = ggml_element_size(y);
                ggml_tensor * u = ggml_mul(ctx, ggml_cont(ctx, ggml_view_2d(ctx, y, g.d, g.T, y->nb[1], 0)),
                                           ggml_sigmoid(ctx, ggml_cont(ctx, ggml_view_2d(ctx, y, g.d, g.T, y->nb[1], size_t(g.d) * yb))));
                ggml_tensor * ut = ggml_cont(ctx, ggml_transpose(ctx, u));                              // [T, d]
                ggml_tensor * full = with_cache(ctx, slot_view(ctx, st.conv[idx], slot), ut, 0, stores); // [lp + T, d]
                ggml_tensor * causal = ggml_add(ctx, conv1d_dw(ctx, c.causal_w, full, 0), ggml_reshape_2d(ctx, c.causal_b, 1, g.d));
                ggml_tensor * chunk  = ggml_add(ctx, conv1d_dw(ctx, c.chunk_w, ut, int(g.K / 2)), ggml_reshape_2d(ctx, c.chunk_b, 1, g.d));
                // 1 + left_edge[:, :T] + right_edge[:, -T:] (T < kernel)
                const size_t sb = ggml_element_size(c.chunk_scale);
                ggml_tensor * left  = ggml_view_2d(ctx, c.chunk_scale, g.T, g.d, c.chunk_scale->nb[1], 0);
                ggml_tensor * right = ggml_view_2d(ctx, c.chunk_scale, g.T, g.d, c.chunk_scale->nb[1],
                                                   c.chunk_scale->nb[2] + size_t(g.K - g.T) * sb);
                ggml_tensor * scale = ggml_scale_bias(ctx, ggml_add(ctx, ggml_cont(ctx, left), ggml_cont(ctx, right)), 1.0f, 1.0f);
                ggml_tensor * z = ggml_add(ctx, ggml_mul(ctx, chunk, scale), causal);                   // [T, d]
                z = ggml_cont(ctx, ggml_transpose(ctx, z));                                            // [d, T]
                return ggml_add(ctx, ggml_mul_mat(ctx, c.out_w, swoosh_r(ctx, z)), c.out_b);
            };

            src = ggml_add(ctx, src, self_attention(0));
            src = ggml_add(ctx, src, conv_module(0));
            src = ggml_add(ctx, src, feed_forward(ctx, src, Lw.ff_in[1], Lw.ff_out[1]));
            src = bypass(ctx, layer_in, src, Lw.bypass_mid);
            src = ggml_add(ctx, src, self_attention(1));
            src = ggml_add(ctx, src, conv_module(1));
            src = ggml_add(ctx, src, feed_forward(ctx, src, Lw.ff_in[2], Lw.ff_out[2]));
            src = bias_norm(ctx, src, Lw.norm_b, Lw.norm_scale);
            src = bypass(ctx, layer_in, src, Lw.bypass);
        }
        if (g.ds != 1) src = bypass(ctx, src_orig, upsample(ctx, src, g.ds), sw.out_combiner);
        outputs.push_back(src);
        x = src;
    }

    // _get_full_dim_output: the last stack, then the extra channels of wider earlier stacks
    ggml_tensor * full = outputs.back();
    int64_t cur = p.dim.back();
    for (size_t i = p.n_stacks() - 1; i-- > 0;) {
        const int64_t d = p.dim[i];
        if (d > cur) {
            ggml_tensor * piece = ggml_view_2d(ctx, outputs[i], d - cur, outputs[i]->ne[1], outputs[i]->nb[1],
                                               size_t(cur) * ggml_element_size(outputs[i]));
            full = ggml_concat(ctx, full, ggml_cont(ctx, piece), 0);
            cur = d;
        }
    }
    x = downsample(ctx, full, w.downsample_output, p.output_downsampling);  // [max_dim, chunk / 2]
    ggml_tensor * proj = linear(ctx, x, w.joiner_enc);                       // [joiner_dim, chunk / 2]
    ggml_set_output(proj);

    ggml_cgraph * gf = gr_.graph(proj);
    for (ggml_tensor * t : stores) ggml_build_forward_expand(gf, t);
    gr_.alloc(gf);
    ggml_backend_tensor_set(feats, fbank, 0, ggml_nbytes(feats));
    for (auto & [t, data] : inputs) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    gr_.compute(gf);

    out.resize(size_t(ggml_nelements(proj)));
    ggml_backend_tensor_get(proj, out.data(), 0, ggml_nbytes(proj));
}

} // namespace vwedjat::zipformer_asr_streaming
