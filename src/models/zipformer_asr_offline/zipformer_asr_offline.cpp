// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Offline Zipformer2 transducer (icefall egs/librispeech/ASR/zipformer, non-causal).
//
// Pipeline:  asr [simple]  PCM -> Kaldi fbank -> encoder (whole utterance) -> greedy -> text
//
// Checkpoint: a folder of config.json + model.safetensors, as
// tools/convert/zipformer_to_safetensors.py --causal 0 writes it from an icefall checkpoint
// (e.g. Zengwei/icefall-asr-librispeech-zipformer-2023-05-15).
//
// Decoding as icefall's pretrained.py: the fbank of the whole utterance, one encoder
// pass, greedy search.

#include "models/zipformer_asr_offline/zipformer_asr_offline.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vwedjat {
namespace zipformer_asr_offline {
namespace {

//
// hparams: config.json only (no GGUF schema yet)
//

const Key kArch {nullptr, "architecture"};

std::string key_at(const std::string & path, size_t i) { return path + "." + std::to_string(i); }

// a list of config.json integers ("encoder.encoder_dim"), read element by element
std::vector<uint32_t> u32_list(const ModelLoader & ml, const std::string & path) {
    std::vector<uint32_t> out;
    for (size_t i = 0;; ++i) {
        const std::string k = key_at(path, i);
        const uint32_t v = ml.get_u32({nullptr, k.c_str()}, 0);
        if (v == 0) break;
        out.push_back(v);
    }
    return out;
}

uint32_t u32(const ModelLoader & ml, const char * key) { return ml.get_u32({nullptr, key}); }

bool matches(const ModelLoader & ml) {
    return ml.format() == Format::Safetensors && ml.get_str(kArch, "") == "zipformer2-transducer" &&
           !ml.get_bool({nullptr, "encoder.causal"}, true);
}

Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate      = u32(ml, "sample_rate");
    p.n_mels           = u32(ml, "fbank.num_mel_bins");
    p.frame_length_ms  = ml.get_f32({nullptr, "fbank.frame_length_ms"}, 25.0f);
    p.frame_shift_ms   = ml.get_f32({nullptr, "fbank.frame_shift_ms"}, 10.0f);
    p.preemph          = ml.get_f32({nullptr, "fbank.preemph_coeff"}, 0.97f);
    p.remove_dc_offset = ml.get_bool({nullptr, "fbank.remove_dc_offset"}, true);
    p.low_freq         = ml.get_f32({nullptr, "fbank.low_freq"}, 20.0f);
    p.high_freq        = ml.get_f32({nullptr, "fbank.high_freq"}, -400.0f);

    p.n_layers     = u32_list(ml, "encoder.num_encoder_layers");
    p.downsampling = u32_list(ml, "encoder.downsampling_factor");
    p.ff_dim       = u32_list(ml, "encoder.feedforward_dim");
    p.n_heads      = u32_list(ml, "encoder.num_heads");
    p.dim          = u32_list(ml, "encoder.encoder_dim");
    p.kernel       = u32_list(ml, "encoder.cnn_module_kernel");
    p.query_head_dim      = u32(ml, "encoder.query_head_dim");
    p.value_head_dim      = u32(ml, "encoder.value_head_dim");
    p.pos_head_dim        = u32(ml, "encoder.pos_head_dim");
    p.pos_dim             = u32(ml, "encoder.pos_dim");
    p.output_downsampling = u32(ml, "encoder.output_downsampling_factor");

    p.vocab_size  = u32(ml, "decoder.vocab_size");
    p.decoder_dim = u32(ml, "decoder.decoder_dim");
    p.context     = u32(ml, "decoder.context_size");
    p.blank_id    = ml.get_u32({nullptr, "decoder.blank_id"}, 0);
    p.joiner_dim  = u32(ml, "joiner.joiner_dim");
    return p;
}

// Variants this code does not implement: refused, rather than loaded and computing garbage.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("zipformer-asr-offline: " + ml.path() + ": " + why);
    };
    const size_t n = p.dim.size();
    if (n == 0 || p.n_layers.size() != n || p.downsampling.size() != n || p.ff_dim.size() != n ||
        p.n_heads.size() != n || p.kernel.size() != n) {
        refuse("the encoder.* lists do not have one value per stack");
    }
    if (ml.get_bool({nullptr, "fbank.snip_edges"}, false)) refuse("fbank.snip_edges = true is not supported");
    if (ml.get_str({nullptr, "fbank.window_type"}, "povey") != "povey") refuse("only the povey fbank window is supported");
    if (!ml.get_bool({nullptr, "fbank.round_to_power_of_two"}, true)) refuse("fbank.round_to_power_of_two = false is not supported");
    if (ml.get_bool({nullptr, "fbank.use_energy"}, false) || !ml.get_bool({nullptr, "fbank.use_log_fbank"}, true) ||
        !ml.get_bool({nullptr, "fbank.use_power"}, true)) {
        refuse("only log power filterbanks without energy are supported");
    }
    if (p.output_downsampling != 2) refuse("encoder.output_downsampling_factor must be 2");
    if (p.context != 2 || p.decoder_dim % 4 != 0) refuse("the decoder must have context_size 2 and groups of 4 channels");
    for (size_t i = 0; i < n; ++i) {
        if (p.dim[i] % 4 != 0) refuse("encoder_dim must be a multiple of 4");
        if (p.kernel[i] % 2 != 1) refuse("cnn_module_kernel must be odd");
    }
    if (p.pos_dim % 2 != 0) refuse("pos_dim must be even");
}

void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    check_supported(ml, s.p);
    s.tokens = ml.get_str_array({nullptr, "tokens"});
    if (s.tokens.size() != s.p.vocab_size) {
        throw std::runtime_error("zipformer-asr-offline: " + ml.path() + ": " + std::to_string(s.tokens.size()) +
                                 " tokens, vocab_size " + std::to_string(s.p.vocab_size));
    }
    s.enc = EncoderWeights::declare(ml, s.p);
    s.dec = DecoderWeights::read(ml, s.p);
    weights  = ml.load(device);
    s.device = device;
}

//
// stage runner
//

// Each item is the whole PCM of one request (the stage's input is closed). Output: its text.
class AsrModelRunner : public ModelRunner {
public:
    AsrModelRunner(const Shared & s, int max_slots) : s_(s), fbank_(s.p) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device);
        encoder_ = std::make_unique<Encoder>(s, *gr_);
        decoder_ = std::make_unique<Decoder>(s, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("zipformer-asr-offline: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            const std::vector<float> & pcm = inputs[i].pcm;
            std::vector<float> feats;
            {
                metrics::Span span("features");
                const int64_t n = int64_t(pcm.size());
                fbank_.compute(pcm, 0, n, 0, fbank_.frames_ready(n, /*ended =*/ true), feats);
            }
            const int64_t n_frames = int64_t(feats.size() / s_.p.n_mels);
            // TODO: split long audio into windows; the attention is quadratic in its length
            const int64_t n_out = encoder_->forward(feats.data(), n_frames, enc_);
            decoder_->reset_slot(item.slot);
            const auto tokens = decoder_->greedy(item.slot, enc_.data(), int(n_out));
            StagePayload text;
            text.text = decoder_->detokenize(item.slot, tokens);
            out.push_back({item.id, std::move(text), true});
        }
        return out;
    }

private:
    const Shared &               s_;
    Fbank                        fbank_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Encoder>     encoder_;
    std::unique_ptr<Decoder>     decoder_;
    std::vector<float>           enc_;
};

//
// model
//

class ZipformerAsr : public Model {
public:
    ZipformerAsr(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        s_.p = load_params(ml);
        if (device) {
            load_weights(ml, device, s_, weights_);
        }
    }

    const char * arch() const override { return "zipformer-asr-offline"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }

    std::string describe() const override {
        const Params & p = s_.p;
        uint32_t layers = 0;
        for (uint32_t n : p.n_layers) layers += n;
        std::string out = std::to_string(p.dim.size()) + " stacks, " + std::to_string(layers) + " layers, dim up to " +
                          std::to_string(p.max_dim()) + ", vocab " + std::to_string(p.vocab_size) + ", whole utterance, " +
                          std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        SchedulerParams asr; // units: PCM samples in, text bytes out
        asr.max_slots       = 16;
        asr.max_batch_units = int64_t(30) * s_.p.sample_rate; // requests run one by one; a longer one alone
        return {{
            {"asr", SchedulerKind::Simple, asr, ""},
        }};
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "asr") return std::make_unique<AsrModelRunner>(s_, stage.params.max_slots);
        throw std::invalid_argument("zipformer-asr-offline has no stage " + stage.name);
    }

private:
    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
};

} // namespace
} // namespace zipformer_asr_offline

std::unique_ptr<Model> load_zipformer_asr_offline(ModelLoader & ml, ggml_backend_dev_t device) {
    return zipformer_asr_offline::matches(ml) ? std::make_unique<zipformer_asr_offline::ZipformerAsr>(ml, device) : nullptr;
}

} // namespace vwedjat
