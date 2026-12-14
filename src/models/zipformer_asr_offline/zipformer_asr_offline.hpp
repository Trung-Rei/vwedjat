// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Offline (non-causal) Zipformer2 transducer (icefall egs/librispeech/ASR/zipformer),
// internals shared by the files of this folder:
//   zipformer_asr_offline.cpp  hparams, weights, pipeline, stage runner
//   fbank.cpp                  Kaldi filterbank (CPU)
//   encoder.cpp                Conv2dSubsampling + Zipformer2 encoder over a whole utterance
//   decoder.cpp                stateless decoder + joiner, greedy search (CPU)
//
// TODO: share the Zipformer2 blocks, the fbank and the decoder with
// zipformer_asr_streaming in src/layers/.

#pragma once

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace zipformer_asr_offline {

struct Params {
    // Kaldi fbank (kaldi-native-fbank / kaldifeat options)
    uint32_t sample_rate      = 16000;
    uint32_t n_mels           = 80;
    float    frame_length_ms  = 25.0f;
    float    frame_shift_ms   = 10.0f;
    float    preemph          = 0.97f;
    bool     remove_dc_offset = true;
    float    low_freq         = 20.0f;
    float    high_freq        = -400.0f; // <= 0: offset from the Nyquist frequency

    // encoder: one value per stack
    std::vector<uint32_t> n_layers, downsampling, ff_dim, n_heads, dim, kernel;
    uint32_t query_head_dim = 0, value_head_dim = 0, pos_head_dim = 0, pos_dim = 0;
    uint32_t output_downsampling = 2;

    // decoder / joiner
    uint32_t vocab_size  = 0;
    uint32_t decoder_dim = 0;
    uint32_t context     = 0;
    uint32_t blank_id    = 0;
    uint32_t joiner_dim  = 0;

    uint32_t frame_shift() const { return uint32_t(sample_rate * frame_shift_ms / 1000.0f + 0.5f); }  // 160
    uint32_t frame_length() const { return uint32_t(sample_rate * frame_length_ms / 1000.0f + 0.5f); } // 400
    uint32_t max_dim() const;
    size_t   n_stacks() const { return dim.size(); }
};

// Kaldi fbank of a growing stream of samples in [-1, 1] (snip_edges = false: the frames
// cover the edges by reflection).
class Fbank {
public:
    explicit Fbank(const Params & p);
    // frames [first, last) of `audio`, the samples from `audio_base` on; `n_total` the
    // stream's sample count when known (for the reflection at its end), else -1
    void compute(const std::vector<float> & audio, int64_t audio_base, int64_t n_total, int64_t first, int64_t last,
                 std::vector<float> & out) const;
    int64_t frames_ready(int64_t n_samples, bool ended) const;
    int64_t first_sample(int64_t frame) const;

private:
    const Params &     p_;
    int                n_fft_ = 0;
    std::vector<float> window_;
    std::vector<float> banks_;
};

struct Linear {
    ggml_tensor * w = nullptr, * b = nullptr;
};

struct LayerWeights {
    Linear        attn_in;             // q, k, pos queries
    ggml_tensor * attn_pos = nullptr;  // linear_pos: [pos_dim] -> [heads * pos_head_dim]
    Linear        ff_in[3], ff_out[3];
    Linear        na_in, na_out;       // nonlin_attention
    Linear        sa_in[2], sa_out[2];
    Linear        conv_in[2], conv_out[2];
    ggml_tensor * conv_dw_w[2] = {}, * conv_dw_b[2] = {}; // depthwise, kernel taps, padding kernel / 2
    ggml_tensor * norm_b = nullptr;
    float         norm_scale = 1.0f;   // exp(log_scale)
    ggml_tensor * bypass = nullptr, * bypass_mid = nullptr;
};

struct StackWeights {
    std::vector<LayerWeights> layers;
    ggml_tensor * downsample = nullptr;   // [ds] softmax weights; stacks with ds > 1
    ggml_tensor * out_combiner = nullptr;
};

struct EncoderWeights {
    ggml_tensor * conv_w[3] = {}, * conv_b[3] = {};   // encoder_embed.conv.{0,4,7}
    ggml_tensor * cnx_dw_w = nullptr, * cnx_dw_b = nullptr;
    Linear        cnx_pw1, cnx_pw2;
    Linear        embed_out;
    ggml_tensor * embed_norm_b = nullptr;
    float         embed_norm_scale = 1.0f;
    std::vector<StackWeights> stacks;
    ggml_tensor * downsample_output = nullptr;
    Linear        joiner_enc;                         // joiner.encoder_proj

    static EncoderWeights declare(ModelLoader & ml, const Params & p);
};

// Decoder and joiner run on the CPU: a few small matrix-vector products per frame.
struct DecoderWeights {
    std::vector<float> embedding;               // [vocab][decoder_dim]
    std::vector<float> conv;                    // [decoder_dim][4][context]: groups of 4 channels
    std::vector<float> dec_proj_w, dec_proj_b;  // joiner.decoder_proj
    std::vector<float> out_w, out_b;            // joiner.output_linear

    static DecoderWeights read(ModelLoader & ml, const Params & p);
};

struct Shared {
    Params                   p;
    EncoderWeights           enc;
    DecoderWeights           dec;
    std::vector<std::string> tokens;
    ggml_backend_dev_t       device = nullptr; // null: loaded without weights
};

// The encoder over one whole utterance.
class Encoder {
public:
    Encoder(const Shared & s, GraphRunner & gr) : s_(s), gr_(gr) {}
    // n_frames fbank frames -> ((n_frames - 7) / 2 + 1) / 2 joiner-projected frames, [joiner_dim]
    // each; returns that frame count
    int64_t forward(const float * fbank, int64_t n_frames, std::vector<float> & out);

private:
    const Shared & s_;
    GraphRunner &  gr_;
};

// Greedy search, one hypothesis per slot.
class Decoder {
public:
    Decoder(const Shared & s, int max_slots);
    void reset_slot(int slot);
    std::vector<int32_t> greedy(int slot, const float * enc, int n_frames);
    std::string detokenize(int slot, const std::vector<int32_t> & tokens);

private:
    void decoder_out(int slot);

    struct Slot {
        std::vector<int32_t> context;  // the last `context` tokens; -1 = none
        std::vector<float>   dec;      // decoder_proj output for the context
        bool                 started = false;
    };
    const Shared &    s_;
    std::vector<Slot> slots_;
};

} // namespace zipformer_asr_offline
} // namespace vwedjat
