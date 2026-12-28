// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Offline (non-causal) Zipformer2 transducer (icefall egs/librispeech/ASR/zipformer),
// internals shared by the files of this folder:
//   zipformer_asr_offline.cpp  hparams, weights, pipeline, stage runner
//   fbank.cpp                  Kaldi filterbank (CPU), and its matrices for the graph fbank
//   encoder.cpp                Conv2dSubsampling + Zipformer2 encoder over whole utterances,
//                              a batch padded to its longest; optionally the fbank in the graph
//   decoder.cpp                stateless decoder + joiner, greedy search on the CPU or in graphs

#pragma once

#include <vwedjat/model_runner.hpp>

#include "core/model_loader.hpp"

#include <ggml-backend.h>
#include <ggml.h>

#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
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

    // The same fbank as two products, for a graph (encoder.cpp): a frame of frame_length()
    // samples times frame_dft(), [bins][2][frame_length()], gives the real and imaginary
    // part of each bin after DC removal, pre-emphasis and window; their power times
    // mel_banks(), [n_mels][bins], gives the mel energies.
    int                        bins() const { return n_fft_ / 2; }
    std::vector<float>         frame_dft() const;
    const std::vector<float> & mel_banks() const { return banks_; }

private:
    const Params &                    p_;
    int                               n_fft_ = 0;
    std::vector<std::complex<double>> twiddle_;    // exp(-2 pi i k / n_fft), k < n_fft / 2
    std::vector<float>                window_;
    std::vector<float>                banks_;      // [n_mels][n_fft / 2]
    std::vector<std::pair<int, int>>  bank_range_; // bins [first, second) where a bank is not 0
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
    ggml_tensor * fbank_dft = nullptr, * fbank_mel = nullptr; // Fbank::frame_dft() and mel_banks(), split for exact
                                                              // products, for the fbank in the graph (computed)

    static EncoderWeights declare(ModelLoader & ml, const Params & p);
};

// Decoder and joiner: on the host for the greedy search on the CPU threads, and on the
// device for the greedy search in a graph (Decoder::greedy_graph).
struct DecoderWeights {
    std::vector<float> embedding;               // [vocab][decoder_dim]
    std::vector<float> conv;                    // [decoder_dim][4][context]: groups of 4 channels
    std::vector<float> dec_proj_w, dec_proj_b;  // joiner.decoder_proj, weight transposed: [decoder_dim][joiner_dim]
    std::vector<float> out_w, out_b;            // joiner.output_linear, weight transposed: [joiner_dim][vocab]

    // on the device (computed at load), in ggml order
    ggml_tensor * g_embedding = nullptr;              // [decoder_dim, vocab + 1]: row vocab is zero, "no token"
    ggml_tensor * g_conv      = nullptr;              // [2 decoder_dim, decoder_dim]: the grouped conv over the
                                                      // context [e0; e1], as a dense product
    ggml_tensor * g_proj_w = nullptr, * g_proj_b = nullptr; // joiner.decoder_proj
    ggml_tensor * g_out_w  = nullptr, * g_out_b  = nullptr; // joiner.output_linear
    ggml_tensor * g_not_blank = nullptr;              // [1, vocab]: 0 for blank, 1 for every other token

    static DecoderWeights read(ModelLoader & ml, const Params & p);
};

struct Shared {
    Params                   p;
    EncoderWeights           enc;
    DecoderWeights           dec;
    std::vector<std::string> tokens;
    ggml_backend_dev_t       device = nullptr; // null: loaded without weights
};

// The hparams of `ml` and, with a device, its weights onto it (zipformer_asr_offline.cpp).
void load(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights);

// The encoder over whole utterances, several at once in one graph.
class Encoder {
public:
    Encoder(const Shared & s, GraphRunner & gr);
    // fbank[i]: n_frames x n_mels -> out[i]: ((n_frames - 7) / 2 + 1) / 2 joiner-projected
    // frames of joiner_dim (none when n_frames < 9), the same as for fbank[i] alone
    void forward(const std::vector<std::vector<float>> & fbank, std::vector<std::vector<float>> & out);
    // the same from the PCM of whole utterances, the fbank computed in the graph
    void forward_pcm(const std::vector<const std::vector<float> *> & pcm, std::vector<std::vector<float>> & out);
    // only the fbank of the graph: out[i] n_frames x n_mels, as Fbank::compute gives it
    void fbank(const std::vector<const std::vector<float> *> & pcm, std::vector<std::vector<float>> & out);

private:
    struct Batch; // the graph inputs of one forward
    ggml_tensor * graph_fbank(Batch & in, const std::vector<const std::vector<float> *> & pcm, int64_t N);
    void          run(Batch & in, ggml_tensor * feats, std::vector<std::vector<float>> & out);

    std::vector<float> positions(int64_t T); // the relative positional encoding of T frames

    const Shared &     s_;
    GraphRunner &      gr_;
    Fbank              fb_;
    std::vector<float> positions_; // of positions_frames_ frames, the longest so far
    int64_t            positions_frames_ = 0;
};

// Greedy search, one hypothesis per slot. Calls on disjoint slots may run on different threads.
class Decoder {
public:
    Decoder(const Shared & s, int max_slots);
    void reset_slot(int slot);
    // the tokens of each utterance b: n_frames[b] encoder frames at enc[b], continuing slots[b]
    std::vector<std::vector<int32_t>> greedy(const std::vector<int> & slots, const std::vector<const float *> & enc,
                                             const std::vector<int> & n_frames);
    // the same search for whole utterances (each from a reset slot), all of them at once
    // in graphs on gr's device, kGraphSteps frames per graph
    static constexpr int kGraphSteps = 16;
    std::vector<std::vector<int32_t>> greedy_graph(GraphRunner & gr, const std::vector<const float *> & enc,
                                                   const std::vector<int> & n_frames);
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
