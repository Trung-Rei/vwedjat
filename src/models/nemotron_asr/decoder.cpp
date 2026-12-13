// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// RNNT decoder, ported from NeMo-Speech.cpp src/asr/decoders/ (rnnt_modules.cpp,
// rnnt_greedy_decoder.cpp) and the SentencePiece helpers of decoder.h /
// greedy_ctc_decoder.cpp.
//
// Predictor: LSTM over the emitted tokens (blank at the start). Joint:
// relu(joint.enc(frame) + joint.pred(predictor)) -> logits. Greedy: per encoder frame,
// emit tokens until blank or max_symbols_per_step. The encoder already applied
// joint.enc. The predictor state only advances on a non-blank token.

#include "models/nemotron_asr/nemotron_asr.hpp"

#include <vwedjat/metrics.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <stdexcept>
#include <string>

namespace vwedjat::nemotron_asr {

DecoderWeights DecoderWeights::declare(ModelLoader & ml, const Params & p) {
    const int64_t h = p.pred_hidden, j = p.joint_dim, v = p.vocab_size;
    DecoderWeights w;
    w.embed = ml.require("decoder.prediction.embed.weight", {p.pred_embd, v});
    for (uint32_t i = 0; i < p.pred_layers; ++i) {
        const std::string pre = "decoder.prediction.dec_rnn.lstm.";
        const std::string l   = "_l" + std::to_string(i);
        const int64_t     in  = i == 0 ? p.pred_embd : h;
        w.lstm.push_back({
            ml.require(pre + "ih" + l + ".weight", {in, 4 * h}),
            ml.require(pre + "hh" + l + ".weight", {h, 4 * h}),
            ml.require(pre + "ih" + l + ".bias", {4 * h}),
            ml.require(pre + "hh" + l + ".bias", {4 * h}),
        });
    }
    w.joint_enc_w  = ml.require("joint.enc.weight", {p.n_embd, j});
    w.joint_enc_b  = ml.require("joint.enc.bias", {j});
    w.joint_pred_w = ml.require("joint.pred.weight", {h, j});
    w.joint_pred_b = ml.require("joint.pred.bias", {j});
    w.joint_out_w  = ml.require("joint.joint_net.2.weight", {j, v});
    w.joint_out_b  = ml.require("joint.joint_net.2.bias", {v});

    // language prompts: [encoder frame ; one-hot prompt] -> hidden (no hparam gives its size) -> n_embd
    if (p.n_prompts > 0) {
        w.prompt_w[0] = ml.require("prompt_kernel.0.weight", {p.n_embd + p.n_prompts, -1});
        const int64_t mid = w.prompt_w[0]->ne[1];
        w.prompt_b[0] = ml.require("prompt_kernel.0.bias", {mid});
        w.prompt_w[1] = ml.require("prompt_kernel.2.weight", {mid, p.n_embd});
        w.prompt_b[1] = ml.require("prompt_kernel.2.bias", {p.n_embd});
    }
    return w;
}

namespace {

// SentencePiece word-boundary marker U+2581 ("▁")
bool starts_word(const std::string & piece) {
    return piece.size() >= 3 && uint8_t(piece[0]) == 0xE2 && uint8_t(piece[1]) == 0x96 && uint8_t(piece[2]) == 0x81;
}

std::string piece_text(const std::string & piece) {
    return starts_word(piece) ? piece.substr(3) : piece;
}

bool is_sentence_end(const std::string & piece) {
    const std::string t = piece_text(piece);
    return t == "." || t == "?" || t == "!" || t == "\xE0\xA5\xA4" || t == "\xE0\xA5\xA5";
}

// detachable sentence punctuation only: quotes, signs and brackets can be word content
bool is_punctuation(const std::string & piece) {
    const std::string t = piece_text(piece);
    if (t.empty()) return false;
    if (t.size() <= 3 && t.find_first_not_of(".,!?;:") == std::string::npos) return true;
    return t == "\xE0\xA5\xA4" || t == "\xE0\xA5\xA5" || t == "\xE3\x80\x82" || t == "\xE3\x80\x81" ||
           t == "\xEF\xBC\x81" || t == "\xEF\xBC\x9F" || t == "\xEF\xBC\x8C" || t == "\xD8\x8C" ||
           t == "\xD8\x9F";
}

bool is_alnum(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

// "<en>", "<en-US>", "<yue-HK>": the language tags the model emits
bool is_language_tag(const std::string & piece) {
    const std::string t = piece_text(piece);
    if (t.size() < 4 || t.front() != '<' || t.back() != '>') return false;
    const std::string body = t.substr(1, t.size() - 2);
    const size_t dash = body.find('-');
    const std::string lang = body.substr(0, dash);
    if (lang.size() < 2 || lang.size() > 3) return false;
    for (char c : lang) if (!is_alnum(c) || (c >= '0' && c <= '9')) return false;
    if (dash == std::string::npos) return true;
    const std::string region = body.substr(dash + 1);
    if (region.size() < 2 || region.size() > 4) return false;
    for (char c : region) if (!is_alnum(c)) return false;
    return true;
}

} // namespace

Decoder::Decoder(const Shared & s, GraphRunner & gr, int max_slots) : s_(s), gr_(gr), slots_(size_t(max_slots)) {
    for (int i = 0; i < max_slots; ++i) reset_slot(i);
}

void Decoder::reset_slot(int slot) {
    Slot & st = slots_.at(size_t(slot));
    st = Slot{};
    st.state.assign(size_t(2) * s_.p.pred_hidden * s_.p.pred_layers, 0.0f);
    st.prev = int32_t(s_.p.blank_id);
}

// LSTM step on st.prev from st.state; the result goes to st.next / st.pred
void Decoder::predict(Slot & st) {
    metrics::Span span("predictor");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;
    const int64_t H = p.pred_hidden;

    ggml_context * ctx = gr_.begin();
    ggml_tensor * tok   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_tensor * state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * H * p.pred_layers);
    ggml_set_input(tok);
    ggml_set_input(state);

    const size_t es = sizeof(float);
    ggml_tensor * x = ggml_get_rows(ctx, w.embed, tok); // [pred_embd, 1]
    std::vector<ggml_tensor *> outs;
    for (uint32_t l = 0; l < p.pred_layers; ++l) {
        ggml_tensor * h_prev = ggml_view_1d(ctx, state, H, size_t(2 * l) * H * es);
        ggml_tensor * c_prev = ggml_view_1d(ctx, state, H, size_t(2 * l + 1) * H * es);
        ggml_tensor * ih = ggml_add(ctx, ggml_mul_mat(ctx, w.lstm[l].w_ih, x), w.lstm[l].b_ih);
        ggml_tensor * hh = ggml_add(ctx, ggml_mul_mat(ctx, w.lstm[l].w_hh, h_prev), w.lstm[l].b_hh);
        ggml_tensor * gates = ggml_add(ctx, ih, hh); // [4H, 1]: i, f, g, o
        auto gate = [&](int i) { return ggml_cont(ctx, ggml_view_1d(ctx, gates, H, size_t(i) * H * es)); };
        ggml_tensor * ig = ggml_sigmoid(ctx, gate(0));
        ggml_tensor * fg = ggml_sigmoid(ctx, gate(1));
        ggml_tensor * gg = ggml_tanh(ctx, gate(2));
        ggml_tensor * og = ggml_sigmoid(ctx, gate(3));
        ggml_tensor * c  = ggml_add(ctx, ggml_mul(ctx, fg, c_prev), ggml_mul(ctx, ig, gg));
        ggml_tensor * h  = ggml_mul(ctx, og, ggml_tanh(ctx, c));
        ggml_set_output(h);
        ggml_set_output(c);
        outs.push_back(h);
        outs.push_back(c);
        x = h;
    }
    ggml_tensor * pred = ggml_add(ctx, ggml_mul_mat(ctx, w.joint_pred_w, x), w.joint_pred_b); // [joint_dim, 1]
    ggml_set_output(pred);

    ggml_cgraph * gf = gr_.graph(pred);
    for (ggml_tensor * t : outs) ggml_build_forward_expand(gf, t);
    gr_.alloc(gf);
    ggml_backend_tensor_set(tok, &st.prev, 0, sizeof(int32_t));
    ggml_backend_tensor_set(state, st.state.data(), 0, ggml_nbytes(state));
    gr_.compute(gf);

    st.next.resize(st.state.size());
    for (size_t i = 0; i < outs.size(); ++i) {
        ggml_backend_tensor_get(outs[i], st.next.data() + i * H, 0, size_t(H) * es);
    }
    st.pred.resize(p.joint_dim);
    ggml_backend_tensor_get(pred, st.pred.data(), 0, ggml_nbytes(pred));
}

// argmax token of each of n_frames encoder frames against one predictor output
void Decoder::joint_argmax(const float * enc, int n_frames, const float * pred, int32_t * ids) {
    metrics::Span span("joint");
    const Params & p = s_.p;
    const DecoderWeights & w = s_.dec;

    ggml_context * ctx = gr_.begin();
    ggml_tensor * e = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.joint_dim, n_frames);
    ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, p.joint_dim);
    ggml_set_input(e);
    ggml_set_input(g);
    ggml_tensor * act    = ggml_relu(ctx, ggml_add(ctx, e, g));
    ggml_tensor * logits = ggml_add(ctx, ggml_mul_mat(ctx, w.joint_out_w, act), w.joint_out_b); // [vocab, n]
    ggml_tensor * best   = ggml_argmax(ctx, logits);
    ggml_set_output(best);

    ggml_cgraph * gf = gr_.graph(best);
    gr_.alloc(gf);
    ggml_backend_tensor_set(e, enc, 0, ggml_nbytes(e));
    ggml_backend_tensor_set(g, pred, 0, ggml_nbytes(g));
    gr_.compute(gf);
    ggml_backend_tensor_get(best, ids, 0, ggml_nbytes(best));
}

// Whether an emitted token is shown (the predictor takes it either way): no
// punctuation before the first word, no punctuation right after punctuation.
bool Decoder::show(Slot & st, int32_t token) const {
    const bool valid = token >= 0 && size_t(token) < s_.vocab.size();
    const std::string piece = valid ? s_.vocab[size_t(token)] : std::string();
    const std::string text  = piece_text(piece);
    const bool punct   = is_punctuation(piece);
    const bool blank   = text.find_first_not_of(" \t\r\n") == std::string::npos;
    const bool special = !text.empty() && text.front() == '<' && text.back() == '>';
    if (!blank && !punct && !special) {
        st.has_content = true;
        st.last_punct  = false;
    }
    if (punct) {
        if (!st.has_content || st.last_punct) return false;
        st.last_punct = true;
    }
    return true;
}

std::vector<int32_t> Decoder::greedy(int slot, const float * enc, int n_frames) {
    metrics::Span span("decoder"); // predictor + joint calls of one chunk
    const Params & p = s_.p;
    Slot & st = slots_.at(size_t(slot));
    const int32_t blank = int32_t(p.blank_id);
    std::vector<int32_t> shown;
    std::vector<int32_t> ids(static_cast<size_t>(n_frames));

    // With the predictor output fixed, the joint of every remaining frame is
    // independent: evaluate them at once and skip the leading blanks. A non-blank
    // changes the predictor, so the next round starts at that frame.
    int t = 0, symbols = 0;
    while (t < n_frames) {
        if (!st.pred_valid) {
            predict(st);
            st.pred_valid = true;
        }
        const int remaining = n_frames - t;
        joint_argmax(enc + size_t(t) * p.joint_dim, remaining, st.pred.data(), ids.data());

        int first = -1;
        for (int i = 0; i < remaining; ++i) {
            if (ids[size_t(i)] != blank) { first = i; break; }
        }
        if (first < 0) break; // blank to the end of the chunk

        if (first > 0) symbols = 0;
        t += first;
        const int32_t token = ids[size_t(first)];
        if (show(st, token)) shown.push_back(token);

        st.prev = token;
        st.state.swap(st.next); // commit the state the prediction from `prev` produced
        st.pred_valid = false;
        if (++symbols >= int(p.max_symbols)) {
            ++t;
            symbols = 0;
        }
    }
    return shown;
}

std::string Decoder::detokenize(int slot, const std::vector<int32_t> & tokens) {
    Slot & st = slots_.at(size_t(slot));
    std::string out;
    // A space is written only before the next character: no leading or trailing
    // space, one space where a dropped language tag leaves two.
    auto put = [&](char c) {
        if (c == ' ') {
            st.space = st.has_text;
            return;
        }
        if (st.space) out.push_back(' ');
        st.space    = false;
        st.has_text = true;
        out.push_back(c);
    };
    for (int32_t id : tokens) {
        if (id < 0 || size_t(id) >= s_.vocab.size()) continue;
        const std::string & piece = s_.vocab[size_t(id)];
        if (is_language_tag(piece)) continue;
        for (size_t i = 0; i < piece.size();) {
            if (i + 2 < piece.size() && uint8_t(piece[i]) == 0xE2 && uint8_t(piece[i + 1]) == 0x96 &&
                uint8_t(piece[i + 2]) == 0x81) {
                // "▁." still attaches to the previous word
                if (i != 0 || !is_sentence_end(piece)) put(' ');
                i += 3;
            } else {
                put(piece[i++]);
            }
        }
    }
    return out;
}

} // namespace vwedjat::nemotron_asr
