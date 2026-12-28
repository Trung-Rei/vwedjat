// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Stateless decoder (decoder.py) and joiner (joiner.py), greedy search as icefall's
// greedy_search (max_sym_per_frame = 1): at most one token per encoder frame. On the CPU:
// per frame one [vocab x joiner_dim] product for every utterance, per token one [dim x dim].
// In a graph (greedy_graph): every utterance takes a step each frame, its tokens dropped once
// it is past its end, so a graph of kGraphSteps frames has one shape per batch size and the
// device can replay it (CUDA graphs).

#include "models/zipformer_asr_offline/zipformer_asr_offline.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::zipformer_asr_offline {

namespace {

// y = W x + b with W stored [in][out]: the inner loop runs over independent outputs, so it
// vectorizes, and each output still sums b, then the inputs in order
void matvec(const std::vector<float> & Wt, const std::vector<float> & b, const float * x, size_t in, std::vector<float> & y) {
    const size_t out = b.size();
    y.assign(b.begin(), b.end());
    float * yo = y.data();
    for (size_t i = 0; i < in; ++i) {
        const float * w = &Wt[i * out];
        const float xi = x[i];
        for (size_t o = 0; o < out; ++o) yo[o] += w[o] * xi;
    }
}

// [out][in] -> [in][out]
std::vector<float> transpose(const std::vector<float> & W, size_t out, size_t in) {
    std::vector<float> t(W.size());
    for (size_t o = 0; o < out; ++o) {
        for (size_t i = 0; i < in; ++i) t[i * out + o] = W[o * in + i];
    }
    return t;
}

} // namespace

DecoderWeights DecoderWeights::read(ModelLoader & ml, const Params & p) {
    const int64_t V = p.vocab_size, D = p.decoder_dim, J = p.joiner_dim, C = p.context;
    DecoderWeights w;
    w.embedding  = ml.read_host("decoder.embedding.weight", {D, V});
    w.conv       = ml.read_host("decoder.conv.weight", {C, 4, D}); // groups of 4 channels
    w.dec_proj_w = transpose(ml.read_host("joiner.decoder_proj.weight", {D, J}), size_t(J), size_t(D));
    w.dec_proj_b = ml.read_host("joiner.decoder_proj.bias", {J});
    w.out_w      = transpose(ml.read_host("joiner.output_linear.weight", {J, V}), size_t(V), size_t(J));
    w.out_b      = ml.read_host("joiner.output_linear.bias", {V});

    std::vector<float> emb(w.embedding);
    emb.resize(size_t((V + 1) * D), 0.0f);
    w.g_embedding = ml.computed("decoder.embedding.weight.padded", {D, V + 1}, std::move(emb));
    // h[o] = sum over k < 2, i < 4 of conv[o][i][k] e_k[4 (o / 4) + i]
    std::vector<float> dense(size_t(2 * D * D), 0.0f);
    for (int64_t o = 0; o < D; ++o) {
        for (int64_t k = 0; k < C; ++k) {
            for (int64_t i = 0; i < 4; ++i) dense[size_t(o * 2 * D + k * D + (o / 4) * 4 + i)] = w.conv[size_t((o * 4 + i) * C + k)];
        }
    }
    w.g_conv   = ml.computed("decoder.conv.weight.dense", {2 * D, D}, std::move(dense));
    w.g_proj_w = ml.computed("joiner.decoder_proj.weight.device", {D, J}, transpose(w.dec_proj_w, size_t(D), size_t(J)));
    w.g_proj_b = ml.computed("joiner.decoder_proj.bias.device", {J}, w.dec_proj_b);
    w.g_out_w  = ml.computed("joiner.output_linear.weight.device", {J, V}, transpose(w.out_w, size_t(J), size_t(V)));
    w.g_out_b  = ml.computed("joiner.output_linear.bias.device", {V}, w.out_b);
    std::vector<float> not_blank(size_t(V), 1.0f);
    not_blank[p.blank_id] = 0.0f;
    w.g_not_blank = ml.computed("decoder.not_blank", {1, V}, std::move(not_blank));
    return w;
}

Decoder::Decoder(const Shared & s, int max_slots) : s_(s), slots_(size_t(max_slots)) {
    for (int i = 0; i < max_slots; ++i) reset_slot(i);
}

void Decoder::reset_slot(int slot) {
    Slot & st = slots_.at(size_t(slot));
    // icefall's initial hypothesis: [-1] * (context - 1) + [blank]
    st.context.assign(s_.p.context, -1);
    st.context.back() = int32_t(s_.p.blank_id);
    st.started = false;
    decoder_out(slot);
}

// embedding (zero for -1), grouped conv over the context, relu, decoder_proj
void Decoder::decoder_out(int slot) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const size_t D = p.decoder_dim, C = p.context;
    Slot & st = slots_[size_t(slot)];
    std::vector<float> h(D, 0.0f);
    for (size_t o = 0; o < D; ++o) {
        const size_t g = o / 4; // in channels g * 4 .. g * 4 + 3
        float acc = 0.0f;
        for (size_t k = 0; k < C; ++k) {
            const int32_t id = st.context[k];
            if (id < 0) continue;
            const float * e = &w.embedding[size_t(id) * D + g * 4];
            for (size_t i = 0; i < 4; ++i) acc += w.conv[(o * 4 + i) * C + k] * e[i];
        }
        h[o] = std::max(acc, 0.0f);
    }
    matvec(w.dec_proj_w, w.dec_proj_b, h.data(), D, st.dec);
}

// Per frame, the joiner of every utterance not finished yet, in one pass over the output
// weights: each logit sums the bias, then the inputs in order, as matvec() does alone.
std::vector<std::vector<int32_t>> Decoder::greedy(const std::vector<int> & slots, const std::vector<const float *> & enc,
                                                  const std::vector<int> & n_frames) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const size_t J = p.joiner_dim, V = p.vocab_size, B = slots.size();
    std::vector<std::vector<int32_t>> out(B);
    std::vector<size_t> active;
    std::vector<float> h(B * J), logits(B * V);
    const int T = n_frames.empty() ? 0 : *std::max_element(n_frames.begin(), n_frames.end());
    for (int t = 0; t < T; ++t) {
        active.clear();
        for (size_t b = 0; b < B; ++b) {
            if (t < n_frames[b]) active.push_back(b);
        }
        const size_t A = active.size();
        for (size_t a = 0; a < A; ++a) {
            const size_t b = active[a];
            const float * e = enc[b] + size_t(t) * J;
            const float * d = slots_.at(size_t(slots[b])).dec.data();
            for (size_t j = 0; j < J; ++j) h[a * J + j] = std::tanh(e[j] + d[j]);
            std::copy(w.out_b.begin(), w.out_b.end(), logits.begin() + std::ptrdiff_t(a * V));
        }
        for (size_t i = 0; i < J; ++i) {
            const float * wi = &w.out_w[i * V];
            for (size_t a = 0; a < A; ++a) {
                float * y = &logits[a * V];
                const float x = h[a * J + i];
                for (size_t o = 0; o < V; ++o) y[o] += wi[o] * x;
            }
        }
        for (size_t a = 0; a < A; ++a) {
            const float * y = &logits[a * V];
            size_t best = 0;
            for (size_t v = 1; v < V; ++v) {
                if (y[v] > y[best]) best = v;
            }
            if (best != p.blank_id) {
                const size_t b = active[a];
                Slot & st = slots_[size_t(slots[b])];
                out[b].push_back(int32_t(best));
                st.context.erase(st.context.begin());
                st.context.push_back(int32_t(best));
                decoder_out(slots[b]);
            }
        }
    }
    return out;
}

std::vector<std::vector<int32_t>> Decoder::greedy_graph(GraphRunner & gr, const std::vector<const float *> & enc,
                                                        const std::vector<int> & n_frames) {
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t J = p.joiner_dim, D = p.decoder_dim, n = int64_t(enc.size()), S = kGraphSteps;
    std::vector<std::vector<int32_t>> out(enc.size());
    if (n == 0) return out;
    int64_t B = 8; // a few batch shapes only, so that each one's graph is replayed
    while (B < n) B *= 2;
    const int T = *std::max_element(n_frames.begin(), n_frames.end());
    const int32_t none = int32_t(p.vocab_size), blank = int32_t(p.blank_id);

    // the context of each utterance as rows of g_embedding: icefall's [-1, blank] to start
    std::vector<int32_t> context(static_cast<size_t>(2 * B));
    for (int64_t b = 0; b < B; ++b) {
        context[size_t(2 * b)]     = none;
        context[size_t(2 * b + 1)] = blank;
    }
    // One graph for the whole call, computed once per S steps with new inputs. A graph input
    // lives in host memory, and ggml's scheduler copies it to the device once per node that
    // reads it, views included, waiting each time: so the graph first moves each input as a
    // whole, and the steps read views of the device's copy.
    ggml_context * ctx = gr.begin();
    ggml_tensor * ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2 * B);
    ggml_tensor * f_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, J, B, S);
    for (ggml_tensor * t : {ids, f_in}) ggml_set_input(t);
    ggml_tensor * f  = ggml_cont(ctx, f_in);
    ggml_tensor * e  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, w.g_embedding, ids), 2 * D, B); // [e0; e1] per utterance
    ggml_tensor * tokens = nullptr; // [B * S], step by step: one tensor to read back
    for (int64_t s = 0; s < S; ++s) {
        ggml_tensor * dec = ggml_add(ctx, ggml_mul_mat(ctx, w.g_proj_w, ggml_relu(ctx, ggml_mul_mat(ctx, w.g_conv, e))), w.g_proj_b);
        ggml_tensor * h   = ggml_tanh(ctx, ggml_add(ctx, dec, ggml_view_2d(ctx, f, J, B, f->nb[1], size_t(s) * f->nb[2])));
        ggml_tensor * tok = ggml_argmax(ctx, ggml_add(ctx, ggml_mul_mat(ctx, w.g_out_w, h), w.g_out_b)); // [B]
        tokens = tokens ? ggml_concat(ctx, tokens, tok, 0) : tok;
        if (s + 1 == S) break;
        // a token (not blank) shifts the context: [e1; its embedding]. Past an utterance's end
        // too, which does not matter: those tokens are dropped below and `context` never sees them.
        ggml_tensor * emit = ggml_get_rows(ctx, w.g_not_blank, tok); // [1, B]
        ggml_tensor * next = ggml_concat(ctx, ggml_view_2d(ctx, e, D, B, e->nb[1], size_t(D) * ggml_element_size(e)),
                                         ggml_get_rows(ctx, w.g_embedding, tok), 0);
        e = ggml_add(ctx, e, ggml_mul(ctx, ggml_sub(ctx, next, e), emit));
    }
    ggml_set_output(tokens);
    ggml_cgraph * gf = gr.graph(tokens);
    gr.alloc(gf);

    std::vector<float>   frames(size_t(J * B * S));
    std::vector<int32_t> y(size_t(B * S));
    for (int t0 = 0; t0 < T; t0 += int(S)) {
        std::fill(frames.begin(), frames.end(), 0.0f);
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t b = 0; b < n; ++b) {
                if (t0 + s >= n_frames[size_t(b)]) continue;
                std::copy_n(enc[size_t(b)] + (t0 + s) * J, J, frames.begin() + (s * B + b) * J);
            }
        }
        ggml_backend_tensor_set(ids, context.data(), 0, context.size() * sizeof(int32_t));
        ggml_backend_tensor_set(f_in, frames.data(), 0, frames.size() * sizeof(float));
        gr.compute(gf);
        ggml_backend_tensor_get(tokens, y.data(), 0, y.size() * sizeof(int32_t));

        for (int64_t s = 0; s < S; ++s) {
            for (int64_t b = 0; b < n; ++b) {
                const int32_t token = y[size_t(s * B + b)];
                if (t0 + s >= n_frames[size_t(b)] || token == blank) continue;
                out[size_t(b)].push_back(token);
                context[size_t(2 * b)]     = context[size_t(2 * b + 1)];
                context[size_t(2 * b + 1)] = token;
            }
        }
    }
    return out;
}

// SentencePiece pieces: U+2581 starts a word; no space before a stream's first word
std::string Decoder::detokenize(int slot, const std::vector<int32_t> & tokens) {
    Slot & st = slots_.at(size_t(slot));
    std::string text;
    for (int32_t id : tokens) {
        const std::string & piece = s_.tokens.at(size_t(id));
        size_t pos = 0;
        if (piece.compare(0, 3, "\xE2\x96\x81") == 0) {
            if (st.started) text += ' ';
            pos = 3;
        }
        text += piece.substr(pos);
        st.started = true;
    }
    return text;
}

} // namespace vwedjat::zipformer_asr_offline
