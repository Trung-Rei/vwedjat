// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Streaming Zipformer2 transducer (icefall egs/librispeech/ASR/zipformer), internals
// shared by the files of this folder:
//   zipformer_asr_streaming.cpp  hparams, weights, pipeline, stage runner
//   fbank.cpp                    Kaldi filterbank (CPU)
//   encoder.cpp                  Conv2dSubsampling + Zipformer2 encoder, per-slot caches
//   decoder.cpp                  stateless decoder + joiner, greedy search (CPU)

#pragma once

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat {

class GraphRunner;

namespace zipformer_asr_streaming {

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
    uint32_t chunk_size   = 16;  // encoder_embed frames per step
    uint32_t left_context = 128; // encoder_embed frames of attention cache

    // decoder / joiner
    uint32_t vocab_size  = 0;
    uint32_t decoder_dim = 0;
    uint32_t context     = 0;
    uint32_t blank_id    = 0;
    uint32_t joiner_dim  = 0;

    uint32_t frame_shift() const { return uint32_t(sample_rate * frame_shift_ms / 1000.0f + 0.5f); }  // 160
    uint32_t frame_length() const { return uint32_t(sample_rate * frame_length_ms / 1000.0f + 0.5f); } // 400
    // fbank frames per step and per encoder call: icefall's chunk_size * 2 + pad_length (7 + 2 * 3)
    uint32_t chunk_frames() const { return 2 * chunk_size; }
    uint32_t window_frames() const { return 2 * chunk_size + 7 + 2 * 3; }
    uint32_t max_dim() const;
    size_t   n_stacks() const { return dim.size(); }
    int64_t  chunk_samples() const { return int64_t(chunk_frames()) * frame_shift(); }
};

// Kaldi fbank of a growing stream of 16 kHz samples in [-1, 1] (snip_edges = false:
// the frames cover the edges by reflection, so the last ones come at the end).
class Fbank {
public:
    explicit Fbank(const Params & p);
    // frames [first, last) of `audio`, the samples from `audio_base` on; `n_total` the
    // stream's sample count when known (for the reflection at its end), else -1
    void compute(const std::vector<float> & audio, int64_t audio_base, int64_t n_total, int64_t first, int64_t last,
                 std::vector<float> & out) const;
    int64_t frames_ready(int64_t n_samples, bool ended) const; // frames whose window is available
    int64_t first_sample(int64_t frame) const;                 // may be negative (reflected)

private:
    const Params &     p_;
    int                n_fft_ = 0;
    std::vector<float> window_; // povey
    std::vector<float> banks_;  // n_mels x (n_fft / 2), Kaldi triangles in the mel domain
};

struct ConvModuleWeights {
    ggml_tensor * in_w = nullptr, * in_b = nullptr;          // [d] -> [2d]
    ggml_tensor * causal_w = nullptr, * causal_b = nullptr;  // depthwise, (kernel + 1) / 2 taps
    ggml_tensor * chunk_w = nullptr, * chunk_b = nullptr;    // depthwise, kernel taps
    ggml_tensor * chunk_scale = nullptr;                     // [kernel, d, 2]: left and right edge
    ggml_tensor * out_w = nullptr, * out_b = nullptr;
};

struct Linear {
    ggml_tensor * w = nullptr, * b = nullptr;
};

struct LayerWeights {
    Linear attn_in;        // q, k, pos queries
    ggml_tensor * attn_pos = nullptr; // linear_pos: [pos_dim] -> [heads * pos_head_dim]
    Linear ff_in[3], ff_out[3];
    Linear na_in, na_out;  // nonlin_attention
    Linear sa_in[2], sa_out[2];
    ConvModuleWeights conv[2];
    ggml_tensor * norm_b = nullptr;
    float         norm_scale = 1.0f; // exp(log_scale)
    ggml_tensor * bypass = nullptr, * bypass_mid = nullptr;
};

struct StackWeights {
    std::vector<LayerWeights> layers;
    ggml_tensor * downsample = nullptr; // [ds] softmax weights; stacks with ds > 1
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
    std::vector<float> embedding;        // [vocab][decoder_dim]
    std::vector<float> conv;             // [decoder_dim][4][context]: groups of 4 channels
    std::vector<float> dec_proj_w, dec_proj_b;  // joiner.decoder_proj
    std::vector<float> out_w, out_b;     // joiner.output_linear

    static DecoderWeights read(ModelLoader & ml, const Params & p);
};

struct Shared {
    Params                   p;
    EncoderWeights           enc;
    DecoderWeights           dec;
    std::vector<std::string> tokens;
    ggml_backend_dev_t       device = nullptr; // null: loaded without weights
};

// Encoder of one stream per call; its caches live on the device, one slot per stream.
class Encoder {
public:
    Encoder(const Shared & s, GraphRunner & gr, int max_slots);
    ~Encoder();
    Encoder(const Encoder &) = delete;
    Encoder & operator=(const Encoder &) = delete;

    void reset_slot(int slot);
    // window_frames() fbank frames -> chunk_size / output_downsampling joiner-projected frames
    // [joiner_dim] each; `processed` = encoder_embed frames the stream ran before this chunk
    void forward(int slot, const float * fbank, int64_t processed, std::vector<float> & out);

private:
    struct LayerState { ggml_tensor * key, * nonlin, * val[2], * conv[2], * pos; };
    void precompute();

    const Shared &                       s_;
    GraphRunner &                        gr_;
    int                                  max_slots_;
    ggml_context *                       ctx_ = nullptr;
    ggml_backend_buffer_t                buf_ = nullptr;
    ggml_tensor *                        embed_cache_ = nullptr; // [19, 3, 128, slots]
    std::vector<std::vector<LayerState>> state_;                 // [stack][layer]
};

// Greedy search, one hypothesis per slot.
class Decoder {
public:
    Decoder(const Shared & s, int max_slots);
    void reset_slot(int slot);
    // tokens emitted over n frames of joiner-projected encoder output
    std::vector<int32_t> greedy(int slot, const float * enc, int n_frames);
    std::string detokenize(int slot, const std::vector<int32_t> & tokens);

private:
    void decoder_out(int slot); // decoder + decoder_proj of the slot's context

    struct Slot {
        std::vector<int32_t> context;  // the last `context` tokens; -1 = none
        std::vector<float>   dec;      // decoder_proj output for the context
        bool                 started = false;
    };
    const Shared &    s_;
    std::vector<Slot> slots_;
};

} // namespace zipformer_asr_streaming
} // namespace vwedjat
