// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Conv2dSubsampling (encoder_embed) and the non-causal Zipformer2 encoder over one whole
// utterance, as icefall's forward functions compute them in eval mode (zipformer.py,
// subsampling.py, scaling.py), plus joiner.encoder_proj.
//
// Tensors are [channels, time] (ne0 = channels); the 2D convs see (W = mel bin,
// H = frame, C).

#include "models/zipformer_asr_offline/zipformer_asr_offline.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::zipformer_asr_offline {

namespace {

// Conv2dSubsampling's channels (layer1_channels, layer2_channels, layer3_channels)
constexpr int64_t kEmbedC1 = 8, kEmbedC2 = 32, kEmbedC3 = 128;
constexpr int64_t kConvNextPad = 3; // (7 - 1) / 2 frames on each side

int64_t embed_width(const Params & p) { return ((int64_t(p.n_mels) - 1) / 2 - 1) / 2; } // 19 bins for 80

std::string stack_prefix(const Params & p, size_t i) {
    const std::string s = "encoder.encoders." + std::to_string(i) + ".";
    return p.downsampling[i] == 1 ? s : s + "encoder.";
}

// The geometry of one stack.
struct Geometry {
    int64_t d, H, qd, vd, pd, ff, K, ds, hid;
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
    g.hid = 3 * g.d / 4; // NonlinAttention hidden channels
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

// SimpleDownsample: a softmax-weighted average of every ds frames, the last frame
// repeated to fill the last group
ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, int64_t ds) {
    const int64_t d = x->ne[0], T = (x->ne[1] + ds - 1) / ds, pad = T * ds - x->ne[1];
    if (pad > 0) {
        ggml_tensor * last = ggml_view_2d(ctx, x, d, 1, x->nb[1], size_t(x->ne[1] - 1) * x->nb[1]);
        x = ggml_concat(ctx, x, ggml_repeat_4d(ctx, last, d, pad, 1, 1), 1);
    }
    ggml_tensor * w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, bias), 1, ds, 1);
    ggml_tensor * y = ggml_mul(ctx, ggml_reshape_3d(ctx, x, d, ds, T), w);         // [d, ds, T]
    y = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3)));       // [1, d, T]
    return ggml_reshape_2d(ctx, y, d, T);
}

// SimpleUpsample: each frame ds times, cut to `frames`
ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int64_t ds, int64_t frames) {
    const int64_t d = x->ne[0], T = x->ne[1];
    ggml_tensor * y = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, d, 1, T), d, ds, T, 1);
    y = ggml_reshape_2d(ctx, y, d, ds * T);
    return frames == ds * T ? y : ggml_view_2d(ctx, y, d, frames, y->nb[1], 0);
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

// The compact relative positional encoding of positions -(T - 1) .. T - 1, [pos_dim]
// per row (CompactRelPositionalEncoding, length_factor = 1).
std::vector<float> compact_rel_pos(int64_t pos_dim, int64_t T) {
    const double compression = std::sqrt(double(pos_dim));
    const double length_scale = double(pos_dim) / (2.0 * 3.14159265358979323846);
    const int64_t rows = 2 * T - 1;
    std::vector<float> pe(size_t(rows * pos_dim));
    for (int64_t r = 0; r < rows; ++r) {
        const double x = double(r - (T - 1));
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
                L.conv_in[a]   = linear_w(ml, cm + ".in_proj", g.d, 2 * g.d);
                L.conv_out[a]  = linear_w(ml, cm + ".out_proj", g.d, g.d);
                L.conv_dw_w[a] = ml.require(cm + ".depthwise_conv.weight", {g.K, 1, g.d});
                L.conv_dw_b[a] = ml.require(cm + ".depthwise_conv.bias", {g.d});
            }
            L.norm_b     = ml.require(n + "norm.bias", {g.d});
            L.norm_scale = exp_of_scalar(ml, n + "norm.log_scale");
            L.bypass     = ml.require(n + "bypass.bypass_scale", {g.d});
            L.bypass_mid = ml.require(n + "bypass_mid.bypass_scale", {g.d});
            ml.ignore_prefix(n + "bypass_scale"); // not read by the forward of this icefall version
            st.layers.push_back(L);
        }
        w.stacks.push_back(st);
    }
    w.downsample_output = ml.require("encoder.downsample_output.bias", {p.output_downsampling});
    w.joiner_enc = linear_w(ml, "joiner.encoder_proj", p.max_dim(), p.joiner_dim);
    return w;
}

int64_t Encoder::forward(const float * fbank, int64_t n_frames, std::vector<float> & out) {
    metrics::Span span("encoder");
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    const int64_t T0 = (n_frames - 7) / 2; // encoder_embed frames
    if (T0 < 1) {
        out.clear();
        return 0;
    }

    ggml_context * ctx = gr_.begin();
    std::vector<std::pair<ggml_tensor *, std::vector<float>>> inputs;

    ggml_tensor * feats = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.n_mels, n_frames);
    ggml_set_input(feats);

    // encoder_embed: three convs (SwooshR), ConvNeXt, linear, BiasNorm
    ggml_tensor * x = ggml_reshape_4d(ctx, feats, p.n_mels, n_frames, 1, 1);
    x = swoosh_r(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[0], x, 1, 1, 1, 0), w.conv_b[0])); // padding (0, 1)
    x = swoosh_r(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[1], x, 2, 2, 0, 0), w.conv_b[1]));
    x = swoosh_r(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[2], x, 2, 1, 0, 0), w.conv_b[2])); // stride (1, 2)
    const int64_t F = x->ne[0], C = x->ne[2];
    if (x->ne[1] != T0 || F != embed_width(p)) {
        throw std::logic_error("zipformer-asr-offline: encoder_embed gave " + std::to_string(x->ne[1]) + " frames of " +
                               std::to_string(F) + " bins, expected " + std::to_string(T0) + " of " +
                               std::to_string(embed_width(p)));
    }
    {
        ggml_tensor * y = add_channel_bias(ctx, conv2d_dw(ctx, w.cnx_dw_w, x, int(kConvNextPad), int(kConvNextPad)), w.cnx_dw_b);
        y = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 2, 0, 3)), C, F * T0);   // [C, F * T0]
        y = linear(ctx, swoosh_l(ctx, linear(ctx, y, w.cnx_pw1)), w.cnx_pw2);
        y = ggml_add(ctx, ggml_reshape_3d(ctx, y, C, F, T0), ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)));
        // (b, c, t, f) -> (b, t, c * f): the bin innermost
        y = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3)), F * C, T0);
        x = bias_norm(ctx, linear(ctx, y, w.embed_out), w.embed_norm_b, w.embed_norm_scale);   // [d0, T0]
    }

    // the stacks
    std::vector<ggml_tensor *> outputs;
    for (size_t i = 0; i < p.n_stacks(); ++i) {
        const Geometry g = geometry(p, i);
        const StackWeights & sw = w.stacks[i];
        const int64_t T = (T0 + g.ds - 1) / g.ds;

        // relative positions -(T - 1) .. T - 1, the same for every layer of the stack
        ggml_tensor * pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.pos_dim, 2 * T - 1);
        ggml_set_input(pe);
        inputs.emplace_back(pe, compact_rel_pos(p.pos_dim, T));

        ggml_tensor * src_orig = to_channels(ctx, x, g.d);
        ggml_tensor * src = g.ds == 1 ? src_orig : downsample(ctx, src_orig, sw.downsample, g.ds);
        for (uint32_t l = 0; l < p.n_layers[i]; ++l) {
            const LayerWeights & Lw = sw.layers[l];
            ggml_tensor * layer_in = src;

            // attention weights from queries, keys and relative positions
            ggml_tensor * a = linear(ctx, src, Lw.attn_in); // [(2 qd + pd) H, T]
            const size_t es = ggml_element_size(a);
            ggml_tensor * q  = ggml_view_3d(ctx, a, g.qd, g.H, T, size_t(g.qd) * es, a->nb[1], 0);
            ggml_tensor * k  = ggml_view_3d(ctx, a, g.qd, g.H, T, size_t(g.qd) * es, a->nb[1], size_t(g.qd * g.H) * es);
            ggml_tensor * pq = ggml_view_3d(ctx, a, g.pd, g.H, T, size_t(g.pd) * es, a->nb[1], size_t(2 * g.qd * g.H) * es);
            ggml_tensor * q_p = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [qd, T, H]
            ggml_tensor * k_p = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [qd, T, H]
            ggml_tensor * p_p = ggml_cont(ctx, ggml_permute(ctx, pq, 0, 2, 1, 3)); // [pd, T, H]
            ggml_tensor * pos = ggml_mul_mat(ctx, Lw.attn_pos, pe);                // [pd H, 2T - 1]
            pos = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, pos, g.pd, g.H, 2 * T - 1), 0, 2, 1, 3)); // [pd, 2T - 1, H]
            ggml_tensor * scores = ggml_add(ctx, ggml_mul_mat(ctx, k_p, q_p), rel_shift(ctx, ggml_mul_mat(ctx, pos, p_p), T));
            ggml_tensor * attn = ggml_soft_max(ctx, scores); // [T, T, H]

            src = ggml_add(ctx, src, feed_forward(ctx, src, Lw.ff_in[0], Lw.ff_out[0]));

            // NonlinAttention with the first head's weights
            {
                ggml_tensor * na = linear(ctx, src, Lw.na_in); // [3 hid, T]
                const size_t nb = ggml_element_size(na);
                ggml_tensor * s  = ggml_tanh(ctx, ggml_view_2d(ctx, na, g.hid, T, na->nb[1], 0));
                ggml_tensor * xv = ggml_mul(ctx, ggml_view_2d(ctx, na, g.hid, T, na->nb[1], size_t(g.hid) * nb), s);
                ggml_tensor * y  = ggml_view_2d(ctx, na, g.hid, T, na->nb[1], size_t(2 * g.hid) * nb);
                ggml_tensor * attn0 = ggml_view_2d(ctx, attn, T, T, attn->nb[1], 0);
                ggml_tensor * o = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, xv)), attn0); // [hid, T]
                src = ggml_add(ctx, src, linear(ctx, ggml_mul(ctx, o, y), Lw.na_out));
            }

            auto self_attention = [&](int idx) {
                ggml_tensor * v = linear(ctx, src, Lw.sa_in[idx]);                                       // [vd H, T]
                ggml_tensor * v_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v, g.vd, g.H, T), 1, 2, 0, 3)); // [T, vd, H]
                ggml_tensor * o = ggml_mul_mat(ctx, v_p, attn);                                         // [vd, T, H]
                o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), g.vd * g.H, T);
                return linear(ctx, o, Lw.sa_out[idx]);
            };

            // ConvolutionModule: GLU, depthwise conv padded kernel / 2 on both sides, SwooshR
            auto conv_module = [&](int idx) {
                ggml_tensor * y = linear(ctx, src, Lw.conv_in[idx]); // [2d, T]
                const size_t yb = ggml_element_size(y);
                ggml_tensor * u = ggml_mul(ctx, ggml_view_2d(ctx, y, g.d, T, y->nb[1], 0),
                                           ggml_sigmoid(ctx, ggml_view_2d(ctx, y, g.d, T, y->nb[1], size_t(g.d) * yb)));
                ggml_tensor * ut = ggml_cont(ctx, ggml_transpose(ctx, u));                              // [T, d]
                ggml_tensor * z = ggml_add(ctx, conv1d_dw(ctx, Lw.conv_dw_w[idx], ut, int(g.K / 2)),
                                           ggml_reshape_2d(ctx, Lw.conv_dw_b[idx], 1, g.d));            // [T, d]
                z = ggml_cont(ctx, ggml_transpose(ctx, z));                                            // [d, T]
                return linear(ctx, swoosh_r(ctx, z), Lw.conv_out[idx]);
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
        if (g.ds != 1) src = bypass(ctx, src_orig, upsample(ctx, src, g.ds, T0), sw.out_combiner);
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
    x = downsample(ctx, full, w.downsample_output, p.output_downsampling); // [max_dim, (T0 + 1) / 2]
    ggml_tensor * proj = linear(ctx, x, w.joiner_enc);                      // [joiner_dim, (T0 + 1) / 2]
    ggml_set_output(proj);

    ggml_cgraph * gf = gr_.graph(proj);
    gr_.alloc(gf);
    ggml_backend_tensor_set(feats, fbank, 0, ggml_nbytes(feats));
    for (auto & [t, data] : inputs) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    gr_.compute(gf);

    out.resize(size_t(ggml_nelements(proj)));
    ggml_backend_tensor_get(proj, out.data(), 0, ggml_nbytes(proj));
    return proj->ne[1];
}

} // namespace vwedjat::zipformer_asr_offline
