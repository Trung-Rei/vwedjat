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
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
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

// The fbank's products to about float precision on any backend. A frame's spectrum spans
// many orders of magnitude, but a backend may round the operands of an F32 product:
// CUDA on Ampere and later multiplies with TF32 (10 mantissa bits), which alone puts
// log-mel values off by up to ~0.6. So both operands are split into three bfloat16
// pieces, w = w1 + w2 + w3 and x = x1 + x2 + x3, each exact in TF32 and bfloat16, and
// the six products down to 2^-24 are summed by one product over six blocks along K:
// [w1; w1; w2; w2; w3; w1] (split_weights, on the host) times [x1; x2; x1; x2; x1; x3].

float round_bf16(float x) { // to the nearest bfloat16, ties to even
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float y;
    std::memcpy(&y, &u, sizeof y);
    return y;
}

// w [M][K] (ggml [K, M]) -> [M][6 K]
std::vector<float> split_weights(const std::vector<float> & w, int64_t K, int64_t M) {
    std::vector<float> out(size_t(6 * K * M));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            const float v = w[size_t(m * K + k)], v1 = round_bf16(v), v2 = round_bf16(v - v1), v3 = v - v1 - v2;
            const float blocks[6] = {v1, v1, v2, v2, v3, v1};
            for (int j = 0; j < 6; ++j) out[size_t(m * 6 * K + j * K + k)] = blocks[j];
        }
    }
    return out;
}

// w6 [6 K, M] from split_weights, x [K, N] contiguous -> [M, N]
ggml_tensor * split_mul_mat(ggml_context * ctx, ggml_tensor * w6, ggml_tensor * x) {
    auto bf16 = [&](ggml_tensor * t) { return ggml_cast(ctx, ggml_cast(ctx, t, GGML_TYPE_BF16), GGML_TYPE_F32); };
    ggml_tensor * x1 = bf16(x);
    ggml_tensor * r  = ggml_sub(ctx, x, x1);
    ggml_tensor * x2 = bf16(r);
    ggml_tensor * x3 = ggml_sub(ctx, r, x2);
    ggml_tensor * x12 = ggml_concat(ctx, x1, x2, 0);
    ggml_tensor * x6 = ggml_concat(ctx, ggml_concat(ctx, x12, x12, 0), ggml_concat(ctx, x1, x3, 0), 0);
    ggml_tensor * y = ggml_mul_mat(ctx, w6, x6);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    return y;
}

// SwooshL(x) = log(1 + exp(x - 4)) - 0.08 x - 0.035; SwooshR with x - 1 and 0.313261687.
// Every Swoosh follows a bias add, so the bias is loaded with the offset taken off
// (shifted_bias) and the graph gets z = x - offset: softplus(z) - (0.08 z + 0.08 offset + c),
// one op less than computing x - offset.
struct Swoosh {
    float offset, c;
};
constexpr Swoosh kSwooshL{4.0f, 0.035f}, kSwooshR{1.0f, 0.313261687f};

ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * z, Swoosh s) {
    return ggml_sub(ctx, ggml_softplus(ctx, z), ggml_scale_bias(ctx, z, 0.08f, 0.08f * s.offset + s.c));
}

// the bias `name` [n] minus the offset of the Swoosh that follows it
ggml_tensor * shifted_bias(ModelLoader & ml, const std::string & name, int64_t n, Swoosh s) {
    std::vector<float> b = ml.read_host(name, {n});
    for (float & v : b) v -= s.offset;
    return ml.computed(name + ".swoosh_shifted", {n}, std::move(b));
}

// BiasNorm: x / rms(x - bias) * exp(log_scale); the bias only enters the rms
ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, float scale) {
    ggml_tensor * ms = ggml_mean(ctx, ggml_sqr(ctx, ggml_sub(ctx, x, bias))); // [1, T]
    return ggml_scale(ctx, ggml_div(ctx, x, ggml_sqrt(ctx, ms)), scale);
}

// BypassModule: orig + (x - orig) * scale
ggml_tensor * bypass(ggml_context * ctx, ggml_tensor * orig, ggml_tensor * x, ggml_tensor * scale) {
    return ggml_add(ctx, orig, ggml_mul(ctx, ggml_sub(ctx, x, orig), scale));
}

// `in` has a shifted bias (SwooshL)
ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, const Linear & in, const Linear & out) {
    return linear(ctx, swoosh(ctx, linear(ctx, x, in), kSwooshL), out);
}

// convert_num_channels of x [channels, T, B]: keep the first d channels, or pad with zeros
ggml_tensor * to_channels(ggml_context * ctx, ggml_tensor * x, int64_t d) {
    if (d == x->ne[0]) return x;
    if (d < x->ne[0]) return ggml_cont(ctx, ggml_view_3d(ctx, x, d, x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0));
    return ggml_pad(ctx, x, int(d - x->ne[0]), 0, 0, 0);
}

// SimpleDownsample of x [d, T_in, B]: a softmax-weighted average of every ds frames.
// `rows` picks the T * ds frames of each utterance from x seen as [d, T_in * B], its last
// frame repeated to fill its last group (and the padding after it).
ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bias, int64_t ds, ggml_tensor * rows) {
    const int64_t d = x->ne[0], B = x->ne[2], T = rows->ne[0] / (ds * B);
    x = ggml_get_rows(ctx, ggml_reshape_2d(ctx, x, d, x->ne[1] * B), rows);       // [d, T ds B]
    ggml_tensor * w = ggml_reshape_3d(ctx, ggml_soft_max(ctx, bias), 1, ds, 1);
    ggml_tensor * y = ggml_mul(ctx, ggml_reshape_3d(ctx, x, d, ds, T * B), w);     // [d, ds, T B]
    y = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3)));       // [1, d, T B]
    return ggml_reshape_3d(ctx, y, d, T, B);
}

// SimpleUpsample of x [d, T, B]: each frame ds times, cut to `frames`
ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int64_t ds, int64_t frames) {
    const int64_t d = x->ne[0], T = x->ne[1], B = x->ne[2];
    ggml_tensor * y = ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, x, d, 1, T, B), d, ds, T, B);
    y = ggml_reshape_3d(ctx, y, d, ds * T, B);
    return frames == ds * T ? y : ggml_cont(ctx, ggml_view_3d(ctx, y, d, frames, B, y->nb[1], y->nb[2], 0));
}

// a [KW, KH, IC, OC], b [W, H, IC, N] -> [OW, OH, OC, N], in one kernel without an im2col
ggml_tensor * conv2d(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int s1, int p0, int p1) {
    return ggml_conv_2d_direct(ctx, a, b, s0, s1, p0, p1, 1, 1);
}

// Depthwise conv of x [C, W, H, B] (channels innermost) with kernel a [KW, KH, 1, C], padded
// p0, p1: [C, W', H', B], contiguous. ggml's direct kernel reads each input once; an im2col
// would first copy it KW * KH times. Given channels innermost, the kernel reads its weights
// channels innermost too, so they are reordered to [C, KW, KH] (a few KB). A single
// position (W = H = 1) is plain W, H, C, B order, which takes the weights as stored.
ggml_tensor * conv_dw(ggml_context * ctx, ggml_tensor * a, ggml_tensor * x, int p0, int p1) {
    const int64_t KW = a->ne[0], KH = a->ne[1], C = a->ne[3];
    ggml_tensor * in = ggml_permute(ctx, x, 2, 0, 1, 3); // (W, H, C, B) with C innermost
    ggml_tensor * k = a;
    if (!ggml_is_contiguous(in)) {
        k = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, a, 1, 2, 3, 0)), C, 1, KW, KH);
        k = ggml_permute(ctx, k, 3, 2, 0, 1);            // (KW, KH, 1, C) with C innermost
    }
    ggml_tensor * y = ggml_conv_2d_dw_direct(ctx, k, in, 1, 1, p0, p1, 1, 1);
    return ggml_permute(ctx, y, 1, 2, 0, 3);             // the layout of the input
}

// conv bias over (W, H, C)
ggml_tensor * add_channel_bias(ggml_context * ctx, ggml_tensor * x, ggml_tensor * b) {
    return ggml_add(ctx, x, ggml_reshape_3d(ctx, b, 1, 1, b->ne[0]));
}

// x [2T - 1, T, H, B] -> out [T, T, H, B], out[b][h][i][j] = x[b][h][i][j + T - 1 - i] (the
// as_strided of icefall's RelPositionMultiheadAttentionWeights). A view, no copy: row i
// starts T - 1 - i into its row of x, so consecutive rows are 2T - 2 apart.
ggml_tensor * rel_shift(ggml_context * ctx, ggml_tensor * x) {
    const int64_t T = x->ne[1];
    const size_t  es = ggml_element_size(x);
    return ggml_view_4d(ctx, x, T, T, x->ne[2], x->ne[3], size_t(2 * T - 2) * es, x->nb[2], x->nb[3], size_t(T - 1) * es);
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
        w.conv_b[i] = shifted_bias(ml, n + ".bias", shapes[i][3], kSwooshR);
    }
    w.cnx_dw_w = ml.require("encoder_embed.convnext.depthwise_conv.weight", {7, 7, 1, kEmbedC3});
    w.cnx_dw_b = ml.require("encoder_embed.convnext.depthwise_conv.bias", {kEmbedC3});
    w.cnx_pw1  = linear_w(ml, "encoder_embed.convnext.pointwise_conv1", kEmbedC3, 3 * kEmbedC3, false);
    w.cnx_pw1.b = shifted_bias(ml, "encoder_embed.convnext.pointwise_conv1.bias", 3 * kEmbedC3, kSwooshL);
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
                L.ff_in[f]   = linear_w(ml, ff + ".in_proj", g.d, ffs[f], false);
                L.ff_in[f].b = shifted_bias(ml, ff + ".in_proj.bias", ffs[f], kSwooshL);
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
                L.conv_dw_b[a] = shifted_bias(ml, cm + ".depthwise_conv.bias", g.d, kSwooshR);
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

    const Fbank fb(p);
    const int64_t len = p.frame_length(), bins = fb.bins();
    w.fbank_dft = ml.computed("fbank.frame_dft", {6 * len, 2 * bins}, split_weights(fb.frame_dft(), len, 2 * bins));
    w.fbank_mel = ml.computed("fbank.mel_banks", {6 * bins, p.n_mels}, split_weights(fb.mel_banks(), bins, p.n_mels));
    return w;
}

// compact_rel_pos(T): the middle rows of the longest one computed so far, whose values do not
// depend on its length
std::vector<float> Encoder::positions(int64_t T) {
    const int64_t d = s_.p.pos_dim;
    if (T > positions_frames_) {
        positions_        = compact_rel_pos(d, T);
        positions_frames_ = T;
    }
    const auto first = positions_.begin() + (positions_frames_ - T) * d;
    return {first, first + (2 * T - 1) * d};
}

struct Encoder::Batch {
    ggml_context *       ctx = nullptr;
    std::vector<size_t>  run; // the utterances with at least one encoder_embed frame
    std::vector<int64_t> n;   // their fbank frames
    int64_t              N = 0;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>>   inputs;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> indices;

    // utterance i of n_frames fbank frames; false when it gives no encoder frame
    bool add(size_t i, int64_t n_frames) {
        if ((n_frames - 7) / 2 < 1) return false;
        run.push_back(i);
        n.push_back(n_frames);
        N = std::max(N, n_frames);
        return true;
    }
    ggml_tensor * input(ggml_tensor * t, std::vector<float> data) {
        ggml_set_input(t);
        inputs.emplace_back(t, std::move(data));
        return t;
    }
    // [1, T, B]: 1 for the first len[b] frames of utterance b, 0 after (null when nothing is padded)
    ggml_tensor * frame_mask(int64_t T, const std::vector<int64_t> & len) {
        if (std::all_of(len.begin(), len.end(), [&](int64_t l) { return l == T; })) return nullptr;
        const int64_t B = int64_t(len.size());
        std::vector<float> m(size_t(T * B), 0.0f);
        for (int64_t b = 0; b < B; ++b) std::fill_n(m.begin() + b * T, len[size_t(b)], 1.0f);
        return input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, T, B), std::move(m));
    }
};

Encoder::Encoder(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr), fb_(s.p) {}

void Encoder::forward(const std::vector<std::vector<float>> & fbank, std::vector<std::vector<float>> & out) {
    metrics::Span span("encoder");
    const int64_t n_mels = s_.p.n_mels;
    out.assign(fbank.size(), {});
    Batch in;
    for (size_t i = 0; i < fbank.size(); ++i) in.add(i, int64_t(fbank[i].size()) / n_mels);
    if (in.run.empty()) return;
    const int64_t B = int64_t(in.run.size()), N = in.N;

    // fbank [n_mels, N, 1, B], zeros after each utterance
    in.ctx = gr_.begin();
    std::vector<float> data(size_t(n_mels * N * B), 0.0f);
    for (int64_t b = 0; b < B; ++b) {
        const std::vector<float> & f = fbank[in.run[size_t(b)]];
        std::copy(f.begin(), f.begin() + in.n[size_t(b)] * n_mels, data.begin() + b * n_mels * N);
    }
    run(in, in.input(ggml_new_tensor_4d(in.ctx, GGML_TYPE_F32, n_mels, N, 1, B), std::move(data)), out);
}

void Encoder::forward_pcm(const std::vector<const std::vector<float> *> & pcm, std::vector<std::vector<float>> & out) {
    metrics::Span span("encoder");
    out.assign(pcm.size(), {});
    Batch in;
    std::vector<const std::vector<float> *> audio;
    for (size_t i = 0; i < pcm.size(); ++i) {
        if (in.add(i, fb_.frames_ready(int64_t(pcm[i]->size()), /*ended =*/ true))) audio.push_back(pcm[i]);
    }
    if (in.run.empty()) return;
    in.ctx = gr_.begin();
    run(in, graph_fbank(in, audio, in.N), out);
}

void Encoder::fbank(const std::vector<const std::vector<float> *> & pcm, std::vector<std::vector<float>> & out) {
    const int64_t n_mels = s_.p.n_mels;
    out.assign(pcm.size(), {});
    Batch in;
    std::vector<const std::vector<float> *> audio;
    for (size_t i = 0; i < pcm.size(); ++i) {
        if (in.add(i, fb_.frames_ready(int64_t(pcm[i]->size()), /*ended =*/ true))) audio.push_back(pcm[i]);
    }
    if (in.run.empty()) return;
    in.ctx = gr_.begin();
    ggml_tensor * feats = graph_fbank(in, audio, in.N);
    ggml_set_output(feats);
    ggml_cgraph * gf = gr_.graph(feats);
    gr_.alloc(gf);
    for (auto & [t, data] : in.inputs) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    gr_.compute(gf);
    for (size_t b = 0; b < in.run.size(); ++b) {
        std::vector<float> & o = out[in.run[b]];
        o.resize(size_t(n_mels * in.n[b]));
        ggml_backend_tensor_get(feats, o.data(), b * size_t(n_mels * in.N) * sizeof(float), o.size() * sizeof(float));
    }
}

// Kaldi fbank of whole utterances: [n_mels, N, 1, B], zeros after each one's frames.
// The frames are overlapping views of each utterance's samples, reflected at both ends
// as Fbank::compute does; DC removal, pre-emphasis, window and DFT are one product.
ggml_tensor * Encoder::graph_fbank(Batch & in, const std::vector<const std::vector<float> *> & pcm, int64_t N) {
    ggml_context * ctx = in.ctx;
    const Params & p = s_.p;
    const int64_t n_mels = p.n_mels, len = p.frame_length(), shift = p.frame_shift(), bins = fb_.bins();
    const int64_t B = int64_t(pcm.size()), S = (N - 1) * shift + len;
    std::vector<float> seg(size_t(S * B), 0.0f);
    for (int64_t b = 0; b < B; ++b) {
        const std::vector<float> & a = *pcm[size_t(b)];
        const int64_t n_total = int64_t(a.size()), first = fb_.first_sample(0), n_seg = (in.n[size_t(b)] - 1) * shift + len;
        float * out = seg.data() + b * S;
        auto reflected = [&](int64_t from, int64_t to) {
            for (int64_t i = from; i < to; ++i) {
                int64_t s = first + i;
                if (s < 0) s = -s - 1;
                if (s >= n_total) s = 2 * n_total - 1 - s;
                if (s < 0 || s >= n_total) {
                    throw std::runtime_error("zipformer-asr-offline: " + std::to_string(n_total) + " samples are too few for a frame");
                }
                out[i] = a[size_t(s)];
            }
        };
        // the samples in between are copied as they are
        const int64_t head = std::min(std::max<int64_t>(-first, 0), n_seg), tail = std::max(head, std::min(n_seg, n_total - first));
        reflected(0, head);
        std::copy(a.begin() + first + head, a.begin() + first + tail, out + head);
        reflected(tail, n_seg);
    }
    ggml_tensor * x = in.input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, B), std::move(seg));
    x = ggml_cont(ctx, ggml_view_3d(ctx, x, len, N, B, size_t(shift) * sizeof(float), x->nb[1], 0)); // [len, N, B]
    ggml_tensor * spec = split_mul_mat(ctx, s_.enc.fbank_dft, ggml_reshape_2d(ctx, x, len, N * B));         // [2 bins, N B]: (re, im) per bin
    ggml_tensor * power = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, ggml_sqr(ctx, spec), 2, bins, N * B));
    power = ggml_reshape_2d(ctx, power, bins, N * B);
    ggml_tensor * mel = split_mul_mat(ctx, s_.enc.fbank_mel, power);                                      // [n_mels, N B]
    mel = ggml_reshape_3d(ctx, ggml_log(ctx, ggml_clamp(ctx, mel, FLT_EPSILON, FLT_MAX)), n_mels, N, B);
    if (ggml_tensor * mask = in.frame_mask(N, in.n)) mel = ggml_mul(ctx, mel, mask);
    return ggml_reshape_4d(ctx, mel, n_mels, N, 1, B);
}

// The utterances run padded to the longest one. Each output equals that of its utterance
// alone, because every op that mixes frames sees only the utterance's own frames: the
// encoder_embed convs read no frame past the ones they output, the ConvNeXt and the conv
// modules see zeros past the end (the padding they have alone), attention masks the keys
// past the end, and the downsamplings repeat the utterance's last frame.
void Encoder::run(Batch & in, ggml_tensor * feats, std::vector<std::vector<float>> & out) {
    const Params & p = s_.p;
    const EncoderWeights & w = s_.enc;
    ggml_context * ctx = in.ctx;
    const std::vector<size_t> & run = in.run;
    std::vector<int64_t> t0; // encoder_embed frames: (n_frames - 7) / 2
    for (int64_t n : in.n) t0.push_back((n - 7) / 2);
    const int64_t B = int64_t(run.size()), T0 = (in.N - 7) / 2;
    const bool padded = std::any_of(t0.begin(), t0.end(), [&](int64_t t) { return t < T0; });
    auto input = [&](ggml_tensor * t, std::vector<float> data) { return in.input(t, std::move(data)); };
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> & indices = in.indices;
    // the frames of each utterance at 1 / ds of the encoder_embed rate
    auto lengths = [&](int64_t ds) {
        std::vector<int64_t> n(t0.size());
        for (size_t b = 0; b < t0.size(); ++b) n[b] = (t0[b] + ds - 1) / ds;
        return n;
    };
    // [T keys, T queries, 1, B]: -inf for the keys past the end (null when nothing is padded).
    // The same for every query, so only one row per utterance is uploaded.
    auto key_mask = [&](int64_t T, const std::vector<int64_t> & len) -> ggml_tensor * {
        if (!padded) return nullptr;
        std::vector<float> m(size_t(T * B), 0.0f);
        for (int64_t b = 0; b < B; ++b) std::fill(m.begin() + b * T + len[size_t(b)], m.begin() + (b + 1) * T, -INFINITY);
        return ggml_repeat_4d(ctx, input(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, 1, 1, B), std::move(m)), T, T, 1, B);
    };
    // what the stacks at the same downsampling share
    struct StackInputs { ggml_tensor * kmask, * fmask, * pe; };
    std::map<int64_t, StackInputs> stack_inputs;
    // rows of [d, T_in * B] for downsample(): T groups of ds frames per utterance, the
    // frames past its last one (len) repeating it
    auto group_rows = [&](int64_t T_in, const std::vector<int64_t> & len, int64_t ds) {
        const int64_t T = (T_in + ds - 1) / ds;
        std::vector<int32_t> r(size_t(T * ds * B));
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t t = 0; t < T * ds; ++t) r[size_t(b * T * ds + t)] = int32_t(b * T_in + std::min(t, len[size_t(b)] - 1));
        }
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T * ds * B);
        ggml_set_input(t);
        indices.emplace_back(t, std::move(r));
        return t;
    };

    // encoder_embed: three convs (SwooshR), ConvNeXt, linear, BiasNorm
    ggml_tensor * x = feats;
    x = swoosh(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[0], x, 1, 1, 1, 0), w.conv_b[0]), kSwooshR); // padding (0, 1)
    x = swoosh(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[1], x, 2, 2, 0, 0), w.conv_b[1]), kSwooshR);
    x = swoosh(ctx, add_channel_bias(ctx, conv2d(ctx, w.conv_w[2], x, 2, 1, 0, 0), w.conv_b[2]), kSwooshR); // stride (1, 2)
    const int64_t F = x->ne[0], C = x->ne[2];                                                     // x: [F, T0, C, B]
    if (x->ne[1] != T0 || F != embed_width(p)) {
        throw std::logic_error("zipformer-asr-offline: encoder_embed gave " + std::to_string(x->ne[1]) + " frames of " +
                               std::to_string(F) + " bins, expected " + std::to_string(T0) + " of " +
                               std::to_string(embed_width(p)));
    }
    {
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));                                        // [C, F, T0, B]
        ggml_tensor * mask = in.frame_mask(T0, t0);
        ggml_tensor * xin = mask ? ggml_mul(ctx, x, ggml_reshape_4d(ctx, mask, 1, 1, T0, B)) : x;
        ggml_tensor * y = ggml_add(ctx, conv_dw(ctx, w.cnx_dw_w, xin, int(kConvNextPad), int(kConvNextPad)), w.cnx_dw_b);
        y = ggml_reshape_2d(ctx, y, C, F * T0 * B);                                                   // [C, F T0 B]
        y = linear(ctx, swoosh(ctx, linear(ctx, y, w.cnx_pw1), kSwooshL), w.cnx_pw2);
        y = ggml_add(ctx, ggml_reshape_4d(ctx, y, C, F, T0, B), x);
        // (b, c, t, f) -> (b, t, c * f): the bin innermost
        y = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3)), F * C, T0, B);
        x = bias_norm(ctx, linear(ctx, y, w.embed_out), w.embed_norm_b, w.embed_norm_scale);         // [d0, T0, B]
    }

    // the stacks
    std::vector<ggml_tensor *> outputs;
    for (size_t i = 0; i < p.n_stacks(); ++i) {
        const Geometry g = geometry(p, i);
        const StackWeights & sw = w.stacks[i];
        const int64_t T = (T0 + g.ds - 1) / g.ds;
        const std::vector<int64_t> len = lengths(g.ds);
        // relative positions -(T - 1) .. T - 1, the same for every layer of the stack; an
        // utterance shorter than T uses the middle rows, the same values as alone
        if (!stack_inputs.count(g.ds)) {
            ggml_tensor * pos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.pos_dim, 2 * T - 1);
            stack_inputs[g.ds] = {key_mask(T, len), in.frame_mask(T, len), input(pos, positions(T))};
        }
        const StackInputs & shared = stack_inputs.at(g.ds);
        ggml_tensor * kmask = shared.kmask, * fmask = shared.fmask, * pe = shared.pe;

        ggml_tensor * src_orig = to_channels(ctx, x, g.d);
        ggml_tensor * src = g.ds == 1 ? src_orig : downsample(ctx, src_orig, sw.downsample, g.ds, group_rows(T0, t0, g.ds));
        for (uint32_t l = 0; l < p.n_layers[i]; ++l) {
            const LayerWeights & Lw = sw.layers[l];
            ggml_tensor * layer_in = src;

            // attention weights from queries, keys and relative positions
            ggml_tensor * a = linear(ctx, src, Lw.attn_in); // [(2 qd + pd) H, T, B]
            const size_t es = ggml_element_size(a);
            ggml_tensor * q  = ggml_view_4d(ctx, a, g.qd, g.H, T, B, size_t(g.qd) * es, a->nb[1], a->nb[2], 0);
            ggml_tensor * k  = ggml_view_4d(ctx, a, g.qd, g.H, T, B, size_t(g.qd) * es, a->nb[1], a->nb[2], size_t(g.qd * g.H) * es);
            ggml_tensor * pq = ggml_view_4d(ctx, a, g.pd, g.H, T, B, size_t(g.pd) * es, a->nb[1], a->nb[2], size_t(2 * g.qd * g.H) * es);
            ggml_tensor * q_p = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [qd, T, H, B]
            ggml_tensor * k_p = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [qd, T, H, B]
            ggml_tensor * p_p = ggml_cont(ctx, ggml_permute(ctx, pq, 0, 2, 1, 3)); // [pd, T, H, B]
            ggml_tensor * pos = ggml_mul_mat(ctx, Lw.attn_pos, pe);                // [pd H, 2T - 1]
            pos = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, pos, g.pd, g.H, 2 * T - 1), 0, 2, 1, 3)); // [pd, 2T - 1, H]
            ggml_tensor * rel = ggml_mul_mat(ctx, pos, p_p);                       // [2T - 1, T, H, B]
            rel = rel_shift(ctx, rel);                                                // [T, T, H, B]
            ggml_tensor * scores = ggml_add(ctx, ggml_mul_mat(ctx, k_p, q_p), rel); // [T, T, H, B]
            ggml_tensor * attn = kmask ? ggml_soft_max_ext(ctx, scores, kmask, 1.0f, 0.0f) : ggml_soft_max(ctx, scores);

            src = ggml_add(ctx, src, feed_forward(ctx, src, Lw.ff_in[0], Lw.ff_out[0]));

            // NonlinAttention with the first head's weights
            {
                ggml_tensor * na = linear(ctx, src, Lw.na_in); // [3 hid, T, B]
                const size_t nb = ggml_element_size(na);
                ggml_tensor * s  = ggml_tanh(ctx, ggml_view_3d(ctx, na, g.hid, T, B, na->nb[1], na->nb[2], 0));
                ggml_tensor * xv = ggml_mul(ctx, ggml_view_3d(ctx, na, g.hid, T, B, na->nb[1], na->nb[2], size_t(g.hid) * nb), s);
                ggml_tensor * y  = ggml_view_3d(ctx, na, g.hid, T, B, na->nb[1], na->nb[2], size_t(2 * g.hid) * nb);
                ggml_tensor * attn0 = ggml_view_3d(ctx, attn, T, T, B, attn->nb[1], attn->nb[3], 0);
                ggml_tensor * o = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, xv)), attn0); // [hid, T, B]
                src = ggml_add(ctx, src, linear(ctx, ggml_mul(ctx, o, y), Lw.na_out));
            }

            auto self_attention = [&](int idx) {
                ggml_tensor * v = linear(ctx, src, Lw.sa_in[idx]);                                       // [vd H, T, B]
                ggml_tensor * v_p = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, v, g.vd, g.H, T, B), 1, 2, 0, 3)); // [T, vd, H, B]
                ggml_tensor * o = ggml_mul_mat(ctx, v_p, attn);                                         // [vd, T, H, B]
                o = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), g.vd * g.H, T, B);
                return linear(ctx, o, Lw.sa_out[idx]);
            };

            // ConvolutionModule: GLU, depthwise conv padded kernel / 2 on both sides, SwooshR
            auto conv_module = [&](int idx) {
                ggml_tensor * y = linear(ctx, src, Lw.conv_in[idx]); // [2d, T, B]
                const size_t yb = ggml_element_size(y);
                ggml_tensor * u = ggml_mul(ctx, ggml_view_3d(ctx, y, g.d, T, B, y->nb[1], y->nb[2], 0),
                                           ggml_sigmoid(ctx, ggml_view_3d(ctx, y, g.d, T, B, y->nb[1], y->nb[2], size_t(g.d) * yb)));
                if (fmask) u = ggml_mul(ctx, u, fmask);                                                 // zeros past the end
                // over time: (W = T, H = 1)
                ggml_tensor * z = conv_dw(ctx, ggml_reshape_4d(ctx, Lw.conv_dw_w[idx], g.K, 1, 1, g.d),
                                          ggml_reshape_4d(ctx, u, g.d, T, 1, B), int(g.K / 2), 0);
                z = ggml_add(ctx, ggml_reshape_3d(ctx, z, g.d, T, B), Lw.conv_dw_b[idx]);              // [d, T, B]
                return linear(ctx, swoosh(ctx, z, kSwooshR), Lw.conv_out[idx]);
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
            ggml_tensor * o = outputs[i];
            ggml_tensor * piece = ggml_view_3d(ctx, o, d - cur, o->ne[1], o->ne[2], o->nb[1], o->nb[2], size_t(cur) * ggml_element_size(o));
            full = ggml_concat(ctx, full, ggml_cont(ctx, piece), 0);
            cur = d;
        }
    }
    const int64_t ds_out = p.output_downsampling;
    x = downsample(ctx, full, w.downsample_output, ds_out, group_rows(T0, t0, ds_out)); // [max_dim, T_out, B]
    ggml_tensor * proj = linear(ctx, x, w.joiner_enc);                                    // [joiner_dim, T_out, B]
    ggml_set_output(proj);

    ggml_cgraph * gf = gr_.graph(proj);
    gr_.alloc(gf);
    for (auto & [t, data] : in.inputs) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
    for (auto & [t, data] : indices) ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(int32_t));
    gr_.compute(gf);

    // each utterance's (t0 + 1) / 2 frames
    const int64_t J = proj->ne[0], T_out = proj->ne[1];
    const std::vector<int64_t> n_out = lengths(ds_out);
    for (int64_t b = 0; b < B; ++b) {
        std::vector<float> & o = out[run[size_t(b)]];
        o.resize(size_t(J * n_out[size_t(b)]));
        ggml_backend_tensor_get(proj, o.data(), size_t(b * T_out * J) * sizeof(float), o.size() * sizeof(float));
    }
}

} // namespace vwedjat::zipformer_asr_offline
