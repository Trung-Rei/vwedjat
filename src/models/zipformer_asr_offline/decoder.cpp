// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Stateless decoder (decoder.py) and joiner (joiner.py), greedy search as icefall's
// greedy_search (max_sym_per_frame = 1): at most one token per encoder frame. They run on the CPU:
// per frame one [vocab x joiner_dim] product, per token one [dim x dim].

#include "models/zipformer_asr_offline/zipformer_asr_offline.hpp"

#include <vwedjat/metrics.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::zipformer_asr_offline {

namespace {

// y = W x + b, W row-major [out][in]
void matvec(const std::vector<float> & W, const std::vector<float> & b, const float * x, size_t in, std::vector<float> & y) {
    const size_t out = b.size();
    y.assign(out, 0.0f);
    for (size_t o = 0; o < out; ++o) {
        const float * w = &W[o * in];
        float acc = b[o];
        for (size_t i = 0; i < in; ++i) acc += w[i] * x[i];
        y[o] = acc;
    }
}

} // namespace

DecoderWeights DecoderWeights::read(ModelLoader & ml, const Params & p) {
    const int64_t V = p.vocab_size, D = p.decoder_dim, J = p.joiner_dim, C = p.context;
    DecoderWeights w;
    w.embedding  = ml.read_host("decoder.embedding.weight", {D, V});
    w.conv       = ml.read_host("decoder.conv.weight", {C, 4, D}); // groups of 4 channels
    w.dec_proj_w = ml.read_host("joiner.decoder_proj.weight", {D, J});
    w.dec_proj_b = ml.read_host("joiner.decoder_proj.bias", {J});
    w.out_w      = ml.read_host("joiner.output_linear.weight", {J, V});
    w.out_b      = ml.read_host("joiner.output_linear.bias", {V});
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

std::vector<int32_t> Decoder::greedy(int slot, const float * enc, int n_frames) {
    metrics::Span span("decoder");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const size_t J = p.joiner_dim, V = p.vocab_size;
    Slot & st = slots_.at(size_t(slot));
    std::vector<int32_t> out;
    std::vector<float> h(J), logits;
    for (int t = 0; t < n_frames; ++t) {
        for (size_t j = 0; j < J; ++j) h[j] = std::tanh(enc[size_t(t) * J + j] + st.dec[j]);
        matvec(w.out_w, w.out_b, h.data(), J, logits);
        size_t best = 0;
        for (size_t v = 1; v < V; ++v) {
            if (logits[v] > logits[best]) best = v;
        }
        if (best != p.blank_id) {
            out.push_back(int32_t(best));
            st.context.erase(st.context.begin());
            st.context.push_back(int32_t(best));
            decoder_out(slot);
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
