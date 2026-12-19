// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Streaming Zipformer2 transducer (icefall egs/librispeech/ASR/zipformer, causal).
//
// Pipeline:  asr [session]  PCM -> Kaldi fbank -> encoder (caches per slot) -> greedy -> text
//
// Checkpoint: a folder of config.json + model.safetensors, as
// tools/convert/zipformer_to_safetensors.py writes it from an icefall checkpoint
// (e.g. dotieuthien/zipformer-streaming-en on Hugging Face).
//
// Streaming as icefall's streaming_decode.py: each step reads 2 * chunk_size + 13
// fbank frames and moves by 2 * chunk_size; at the end, 13 + 30 frames of log(1e-10)
// flush the encoder.

#include "models/zipformer_asr_streaming/zipformer_asr_streaming.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/schedulers.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "scheduling/chunked_session.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vwedjat {
namespace zipformer_asr_streaming {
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
           ml.get_bool({nullptr, "encoder.causal"}, false);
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
    p.chunk_size          = u32(ml, "encoder.chunk_size");
    p.left_context        = u32(ml, "encoder.left_context_frames");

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
        throw std::runtime_error("zipformer-asr-streaming: " + ml.path() + ": " + why);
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
    if (p.chunk_size % p.output_downsampling != 0) refuse("chunk_size is not a multiple of output_downsampling_factor");
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ds = p.downsampling[i];
        if (p.chunk_size % ds != 0 || p.left_context % ds != 0) {
            refuse("chunk_size and left_context_frames must be multiples of downsampling factor " + std::to_string(ds));
        }
        if (p.chunk_size / ds >= p.kernel[i]) {
            refuse("stack " + std::to_string(i) + ": chunks of " + std::to_string(p.chunk_size / ds) +
                   " frames, not shorter than the conv kernel " + std::to_string(p.kernel[i]));
        }
        if (p.dim[i] % 4 != 0) refuse("encoder_dim must be a multiple of 4");
    }
    if (p.pos_dim % 2 != 0) refuse("pos_dim must be even");
}

void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s, std::unique_ptr<Weights> & weights) {
    check_supported(ml, s.p);
    s.tokens = ml.get_str_array({nullptr, "tokens"});
    if (s.tokens.size() != s.p.vocab_size) {
        throw std::runtime_error("zipformer-asr-streaming: " + ml.path() + ": " + std::to_string(s.tokens.size()) +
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

// Each item is PCM of one stream; item.slot picks that stream's state. Fbank frames
// come as their windows fill; an encoder step runs whenever window_frames() are
// buffered. Output: the text decoded from the item.
class ZipformerStreamingAsrModelRunner : public ModelRunner {
public:
    ZipformerStreamingAsrModelRunner(const Shared & s, int max_slots) : s_(s), fbank_(s.p), streams_(size_t(max_slots)) {
        if (!s.device) return; // loaded without weights: run_batch fails
        gr_      = std::make_unique<GraphRunner>(s.device);
        encoder_ = std::make_unique<Encoder>(s, *gr_, max_slots);
        decoder_ = std::make_unique<Decoder>(s, max_slots);
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("zipformer-asr-streaming: the model was loaded without weights");
        std::vector<ModelRunnerOutput> out;
        for (size_t i = 0; i < batch.items.size(); ++i) {
            const BatchItem & item = batch.items[i];
            Stream & st = streams_.at(size_t(item.slot));
            if (st.id != item.id) { // a new stream in this slot
                st = Stream{};
                st.id = item.id;
                encoder_->reset_slot(item.slot);
                decoder_->reset_slot(item.slot);
            }
            std::vector<int32_t> tokens;
            const bool flush = item.phase == Phase::Decode; // input closed and consumed
            if (flush) {
                finish(item.slot, st, tokens);
            } else {
                feed(st, inputs[i].pcm, /*ended =*/ false);
                while (int64_t(st.feats.size() / s_.p.n_mels) >= s_.p.window_frames()) step(item.slot, st, tokens);
            }
            StagePayload text;
            text.text = decoder_->detokenize(item.slot, tokens);
            out.push_back({item.id, std::move(text), flush});
        }
        return out;
    }

private:
    struct Stream {
        RequestId          id = -1;
        std::vector<float> audio;          // samples the front end still needs
        int64_t            audio_base = 0; // stream index of audio[0]
        int64_t            n_samples = 0;  // samples received
        int64_t            n_frames = 0;   // fbank frames computed
        std::vector<float> feats;          // fbank frames not consumed yet, n_mels each
        int64_t            processed = 0;  // encoder_embed frames run (icefall's processed_lens)
    };

    void feed(Stream & st, const std::vector<float> & pcm, bool ended) {
        st.audio.insert(st.audio.end(), pcm.begin(), pcm.end());
        st.n_samples += int64_t(pcm.size());
        const int64_t ready = fbank_.frames_ready(st.n_samples, ended);
        if (ready > st.n_frames) {
            metrics::Span span("features");
            fbank_.compute(st.audio, st.audio_base, ended ? st.n_samples : -1, st.n_frames, ready, st.feats);
            st.n_frames = ready;
        }
        // keep from the first sample of the next frame (reflection at the start reads 0 ..)
        const int64_t keep = std::max<int64_t>(0, fbank_.first_sample(st.n_frames));
        if (keep > st.audio_base) {
            st.audio.erase(st.audio.begin(), st.audio.begin() + std::min<int64_t>(keep - st.audio_base, int64_t(st.audio.size())));
            st.audio_base = keep;
        }
    }

    // one encoder step on the next window, then greedy search over its frames
    void step(int slot, Stream & st, std::vector<int32_t> & tokens) {
        const Params & p = s_.p;
        encoder_->forward(slot, st.feats.data(), st.processed, enc_);
        st.processed += p.chunk_size;
        const int n_out = int(p.chunk_size / p.output_downsampling);
        const auto emitted = decoder_->greedy(slot, enc_.data(), n_out);
        tokens.insert(tokens.end(), emitted.begin(), emitted.end());
        st.feats.erase(st.feats.begin(), st.feats.begin() + int64_t(p.chunk_frames()) * p.n_mels);
    }

    // End of stream: the last frames (reflected at the end), then icefall's pad_length +
    // tail_pad_len frames of log(1e-10); steps run while unread frames remain, the last
    // window padded with the same value.
    void finish(int slot, Stream & st, std::vector<int32_t> & tokens) {
        const Params & p = s_.p;
        feed(st, {}, /*ended =*/ true);
        const float log_eps = std::log(1e-10f);
        const int64_t tail = int64_t(p.window_frames() - p.chunk_frames()) + 30;
        st.feats.resize(st.feats.size() + size_t(tail) * p.n_mels, log_eps);
        const size_t need = size_t(p.window_frames()) * p.n_mels;
        for (int64_t left = int64_t(st.feats.size() / p.n_mels); left > 0; left -= p.chunk_frames()) {
            if (st.feats.size() < need) st.feats.resize(need, log_eps);
            step(slot, st, tokens);
        }
        st.feats.clear();
    }

    const Shared &               s_;
    Fbank                        fbank_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Encoder>     encoder_;
    std::unique_ptr<Decoder>     decoder_;
    std::vector<Stream>          streams_;
    std::vector<float>           enc_;
};

//
// schedulers
//

// asr: a stream runs one chunk a step through the encoder cache in its slot. Once its
// input ends, Decode items flush the audio the encoder's lookahead still holds, until the
// runner calls finish().
class ZipformerStreamingAsrSessionScheduler : public SessionScheduler {
public:
    using SessionScheduler::SessionScheduler;
    const char * name() const override { return "zipformer_streaming_asr_session_scheduler"; }

protected:
    bool    decodes() const override { return true; }
    bool    is_ready(const Request & r) const override { return chunked_session::is_ready(r, params().chunk); }
    int64_t step_units(const Request & r) const override { return chunked_session::step_units(r, params().chunk); }
    bool    fits(const ScheduleBatch & batch, const Request & r, int64_t n) const override {
        return chunked_session::same_length(batch, r, n) && SessionScheduler::fits(batch, r, n);
    }
};

//
// model
//

class ZipformerStreaming : public Model {
public:
    ZipformerStreaming(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        s_.p = load_params(ml);
        if (device) {
            load_weights(ml, device, s_, weights_);
        }
    }

    const char * arch() const override { return "zipformer-asr-streaming"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }
    ModelCapabilities capabilities() const override { return {true, true, false}; } // transcription, realtime, speech

    std::string describe() const override {
        const Params & p = s_.p;
        uint32_t layers = 0;
        for (uint32_t n : p.n_layers) layers += n;
        std::string out = std::to_string(p.dim.size()) + " stacks, " + std::to_string(layers) + " layers, dim up to " +
                          std::to_string(p.max_dim()) + ", vocab " + std::to_string(p.vocab_size) + ", chunk " +
                          std::to_string(p.chunk_frames()) + " fbank frames (" + std::to_string(p.chunk_samples()) +
                          " samples), " + std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " + ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        SchedulerParams asr; // units: PCM samples in, text bytes out
        asr.chunk     = s_.p.chunk_samples(); // the runner regroups samples into fbank windows
        asr.max_slots = 16;
        return {{
            {"asr", SchedulerKind::Session, asr, ""},
        }};
    }

    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        if (stage.name == "asr") return std::make_unique<ZipformerStreamingAsrSessionScheduler>(stage.params);
        throw std::invalid_argument("zipformer-asr-streaming has no stage " + stage.name);
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "asr") return std::make_unique<ZipformerStreamingAsrModelRunner>(s_, stage.params.max_slots);
        throw std::invalid_argument("zipformer-asr-streaming has no stage " + stage.name);
    }

private:
    Shared                   s_;
    std::unique_ptr<Weights> weights_;
    size_t                   n_tensors_;
};

} // namespace
} // namespace zipformer_asr_streaming

std::unique_ptr<Model> load_zipformer_asr_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    return zipformer_asr_streaming::matches(ml) ? std::make_unique<zipformer_asr_streaming::ZipformerStreaming>(ml, device) : nullptr;
}

} // namespace vwedjat
