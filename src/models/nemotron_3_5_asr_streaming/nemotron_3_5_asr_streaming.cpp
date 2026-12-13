// Nemotron 3.5 ASR Streaming 0.6B: cache-aware FastConformer encoder + RNNT head.
//
// Pipeline:  asr [session]  PCM chunk -> Encoder (cache per slot) -> Decoder (RNNT greedy) -> text
//
// Checkpoints:
//   - GGUF: NVIDIA publishes nemotron-3.5-asr-streaming-0.6b.q8_0.gguf in
//     https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
//   - safetensors folder: config.json = the NeMo model config as JSON. hparams only:
//     TODO: weights (the official model.safetensors uses transformers names and config)

#include "models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.hpp"

#include <vwedjat/metrics.hpp>
#include <vwedjat/model.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vwedjat {
namespace nemotron_3_5_asr_streaming {
namespace {

//
// hparams
//

//                      GGUF                                        config.json
const Key kArch        {"general.architecture",                     "target"};
const Key kHead        {"asr.head_type",                            nullptr};
const Key kSampleRate  {"asr.preprocessor.sample_rate",             "preprocessor.sample_rate"};
const Key kMels        {"asr.preprocessor.features",                "preprocessor.features"};
const Key kFft         {"asr.preprocessor.n_fft",                   "preprocessor.n_fft"};
const Key kWinSize     {"asr.preprocessor.window_size",             "preprocessor.window_size"};   // seconds
const Key kWinStride   {"asr.preprocessor.window_stride",           "preprocessor.window_stride"}; // seconds
const Key kPreemph     {"asr.preprocessor.preemph",                 "preprocessor.preemph"};
const Key kDither      {"asr.preprocessor.dither",                  "preprocessor.dither"};
const Key kLogGuard    {"asr.preprocessor.log_zero_guard_value",    "preprocessor.log_zero_guard_value"};
const Key kHannPeriod  {"asr.preprocessor.hann_periodic",           nullptr};
const Key kLayers      {"asr.encoder.n_layers",                     "encoder.n_layers"};
const Key kEmbd        {"asr.encoder.d_model",                      "encoder.d_model"};
const Key kHeads       {"asr.encoder.n_heads",                      "encoder.n_heads"};
const Key kFf          {"asr.encoder.d_ff",                         nullptr};
const Key kConvKernel  {"asr.encoder.conv_kernel_size",             "encoder.conv_kernel_size"};
const Key kSubsampling {"asr.encoder.subsampling_factor",           "encoder.subsampling_factor"};
const Key kSubChannels {"asr.encoder.subsampling_conv_channels",    "encoder.subsampling_conv_channels"};
const Key kPosEmbMax   {"asr.encoder.pos_emb_max_len",              "encoder.pos_emb_max_len"};
const Key kUseBias     {"asr.encoder.use_bias",                     "encoder.use_bias"};
const Key kXScaling    {"asr.encoder.xscaling",                     "encoder.xscaling"};
const Key kConvNorm    {"asr.encoder.conv_norm",                    "encoder.conv_norm_type"};
const Key kConvCtx     {"asr.encoder.conv_context",                 nullptr};
const Key kQ8Layout    {"asr.encoder.q8_layout",                    nullptr};
const Key kQkvQ8Layout {"asr.encoder.qkv_q8_layout",                nullptr};
const Key kCache       {"asr.encoder.cache_supported",              nullptr};
const Key kAttStyle    {nullptr,                                    "encoder.att_context_style"};
const Key kLeftCtx     {"asr.encoder.train_left_ctx",               "encoder.att_context_size.0"};
const Key kRightCtx    {"asr.encoder.train_right_ctx",              "encoder.att_context_size.1"};
const Key kVocab       {"asr.rnnt.vocab_size",                      "decoder.vocab_size"};
const Key kBlank       {"asr.rnnt.blank_id",                        nullptr};
const Key kPredEmbd    {"asr.rnnt.pred_embed_dim",                  nullptr};
const Key kPredHidden  {"asr.rnnt.pred_hidden",                     nullptr};
const Key kPredLayers  {"asr.rnnt.pred_num_layers",                 nullptr};
const Key kJointDim    {"asr.rnnt.joint_dim",                       nullptr};
const Key kMaxSymbols  {"asr.rnnt.max_symbols_per_step",            nullptr};
const Key kPrompts     {"asr.rnnt.num_prompts",                     "num_prompts"};
const Key kPromptDict  {"asr.rnnt.prompt_dictionary",               nullptr};
const Key kTokVocab    {"asr.tokenizer.vocab",                      nullptr};

bool matches(const ModelLoader & ml) {
    if (ml.format() == Format::GGUF) {
        return ml.get_str(kArch, "") == "asr" && ml.get_str(kHead, "") == "rnnt";
    }
    // NeMo config: target = "nemo.collections.asr.models.EncDecRNNTBPEModel" (or a subclass)
    return ml.get_str(kArch, "").find("RNNT") != std::string::npos;
}

// What the pipeline needs. The hparams that only shape the weights are optional
// here (0 when absent) and checked by load_weights().
Params load_params(const ModelLoader & ml) {
    Params p;
    p.sample_rate   = ml.get_u32(kSampleRate);
    p.n_mels        = ml.get_u32(kMels);
    p.n_fft         = ml.get_u32(kFft, 0);
    p.hop_length    = uint32_t(std::lround(ml.get_f32(kWinStride, 0.01f) * float(p.sample_rate)));
    p.win_length    = uint32_t(std::lround(ml.get_f32(kWinSize, 0.025f) * float(p.sample_rate)));
    p.preemph       = ml.get_f32(kPreemph, 0.0f);
    p.dither        = ml.get_f32(kDither, 0.0f);
    p.log_zero_guard = ml.get_f32(kLogGuard, 1.0f / 16777216.0f); // NeMo's default, 2^-24
    p.hann_periodic = ml.get_bool(kHannPeriod, false);

    p.n_layer       = ml.get_u32(kLayers);
    p.n_embd        = ml.get_u32(kEmbd);
    p.n_head        = ml.get_u32(kHeads, 0);
    p.n_ff          = ml.get_u32(kFf, 0);
    p.conv_kernel   = ml.get_u32(kConvKernel, 0);
    p.subsampling   = ml.get_u32(kSubsampling);
    p.sub_channels  = ml.get_u32(kSubChannels, 0);
    p.pos_emb_max   = ml.get_u32(kPosEmbMax, 0);
    p.left_context  = ml.get_u32(kLeftCtx, 0);
    p.right_context = ml.get_u32(kRightCtx, 0);
    p.xscaling      = ml.get_bool(kXScaling, true);

    p.vocab_size    = ml.get_u32(kVocab);
    p.blank_id      = ml.get_u32(kBlank, p.vocab_size > 0 ? p.vocab_size - 1 : 0);
    p.pred_embd     = ml.get_u32(kPredEmbd, 0);
    p.pred_hidden   = ml.get_u32(kPredHidden, 0);
    p.pred_layers   = ml.get_u32(kPredLayers, 0);
    p.joint_dim     = ml.get_u32(kJointDim, 0);
    p.max_symbols   = ml.get_u32(kMaxSymbols, 10);
    p.n_prompts     = ml.get_u32(kPrompts, 0);

    // the one hparam spelled differently in the two formats
    const bool streaming = ml.format() == Format::GGUF
        ? ml.get_bool(kCache, false)
        : ml.get_str(kAttStyle, "") == "chunked_limited";

    if (!streaming) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: expected a cache-aware (streaming) checkpoint");
    }
    if (p.sample_rate == 0 || p.n_mels == 0 || p.subsampling == 0 || p.hop_length == 0) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: invalid audio hparams");
    }
    return p;
}

// Variants of the architecture this code does not implement. Each would load
// without error and compute garbage, so refuse them here.
void check_supported(const ModelLoader & ml, const Params & p) {
    auto refuse = [&](const std::string & why) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: " + ml.path() + ": " + why);
    };
    if (ml.format() != Format::GGUF) {
        refuse("weights load from GGUF only for now (use NVIDIA's .gguf)");
    }
    // A converter can store encoder Q8_0 tensors in a "planar" layout for custom CUDA
    // kernels: same type tag, different bytes. Only ggml's own block layout works here.
    for (const Key & key : {kQ8Layout, kQkvQ8Layout}) {
        const std::string layout = ml.get_str(key, "block_q8_0");
        if (layout != "block_q8_0") refuse(std::string(key.gguf) + " = " + layout + "; convert with --q8-layout block");
    }
    if (ml.get_bool(kUseBias, false)) refuse("encoder linear biases (use_bias) are not supported");
    if (ml.get_str(kConvNorm, "layer_norm") != "layer_norm") refuse("only conv_norm = layer_norm is supported");
    if (ml.get_str(kConvCtx, "causal") != "causal") refuse("only conv_context = causal is supported");
    if (p.subsampling == 0 || (p.subsampling & (p.subsampling - 1)) != 0) refuse("subsampling must be a power of 2");

    const std::pair<const char *, uint32_t> needed[] = {
        {"asr.preprocessor.n_fft", p.n_fft},          {"asr.encoder.n_heads", p.n_head},
        {"asr.encoder.d_ff", p.n_ff},                 {"asr.encoder.conv_kernel_size", p.conv_kernel},
        {"asr.encoder.subsampling_conv_channels", p.sub_channels},
        {"asr.encoder.pos_emb_max_len", p.pos_emb_max}, {"asr.rnnt.pred_embed_dim", p.pred_embd},
        {"asr.rnnt.pred_hidden", p.pred_hidden},      {"asr.rnnt.pred_num_layers", p.pred_layers},
        {"asr.rnnt.joint_dim", p.joint_dim},
    };
    for (const auto & [key, value] : needed) {
        if (value == 0) refuse(std::string("missing hparam ") + key);
    }
    if (p.n_embd % p.n_head != 0) refuse("d_model is not a multiple of n_heads");
}

// Everything the runners share: hparams, weights, filterbank, vocab, prompts.
void load_weights(ModelLoader & ml, ggml_backend_dev_t device, Shared & s,
                  std::unique_ptr<Weights> & weights) {
    check_supported(ml, s.p);

    s.vocab = ml.get_str_array(kTokVocab);
    if (s.vocab.size() + 1 != s.p.vocab_size || s.p.blank_id != s.vocab.size()) {
        throw std::runtime_error("nemotron-3.5-asr-streaming: tokenizer has " + std::to_string(s.vocab.size()) +
                                 " pieces, expected vocab_size - 1 = " + std::to_string(s.p.vocab_size - 1) +
                                 " with blank last");
    }
    // "lang:id" aliases ("en-US:0", "en:0", "auto:101"), not one language per id
    if (s.p.n_prompts > 0) {
        for (const std::string & entry : ml.get_str_array(kPromptDict)) {
            const size_t colon = entry.rfind(':');
            int id = -1;
            try {
                id = colon == std::string::npos ? -1 : std::stoi(entry.substr(colon + 1));
            } catch (const std::exception &) {
            }
            if (id < 0 || uint32_t(id) >= s.p.n_prompts) {
                throw std::runtime_error("nemotron-3.5-asr-streaming: " + ml.path() + ": asr.rnnt.prompt_dictionary entry '" +
                                         entry + "' is not lang:id with id < " + std::to_string(s.p.n_prompts));
            }
            s.prompt_ids[entry.substr(0, colon)] = id;
        }
    }

    s.mel_fb = ml.read_host("preprocessor.fb", {s.p.n_fft / 2 + 1, s.p.n_mels});
    s.enc    = EncoderWeights::declare(ml, s.p);
    s.dec    = DecoderWeights::declare(ml, s.p);
    weights  = ml.load(device);
    s.device = device;
}

//
// stage runner
//

// Each item is one PCM chunk of one stream; item.slot picks that stream's state.
// The encoder consumes mel frames in NeMo's cache-aware geometry: a first chunk of
// first_chunk_mel() frames, then chunk_mel() frames that overlap the previous chunk
// by pre_encode_cache. Output: the text decoded from the item.
class AsrModelRunner : public ModelRunner {
public:
    AsrModelRunner(const Shared & s, int max_slots) : s_(s), streams_(size_t(max_slots)) {
        if (!s.device) return; // loaded without weights: run_batch fails
        features_ = std::make_unique<Features>(s);
        gr_       = std::make_unique<GraphRunner>(s.device);
        encoder_  = std::make_unique<Encoder>(s, *gr_, max_slots);
        decoder_  = std::make_unique<Decoder>(s, *gr_, max_slots);

        // TODO: the language from the request ("language" param) once stages see request params
        const auto it = s.prompt_ids.find("auto");
        prompt_ = it == s.prompt_ids.end() ? -1 : it->second;
    }

    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> & inputs) override {
        if (!encoder_) throw std::runtime_error("nemotron-3.5-asr-streaming: the model was loaded without weights");

        // TODO: one encoder graph for the items whose chunks have the same shape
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
                feed(st, inputs[i].pcm);
                while (int64_t(st.mel.size() / s_.p.n_mels) >= next_chunk(st)) step(item.slot, st, tokens);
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
        std::vector<float> audio;            // samples the front end still needs
        int64_t            audio_base = 0;   // stream index of audio[0]
        int64_t            n_mel = 0;        // mel frames produced so far
        std::vector<float> mel;              // mel frames not consumed yet, n_mels each
        bool               first = true;     // the next chunk is the stream's first
        int                cache_filled = 0; // encoder frames in the attention cache
    };

    int64_t next_chunk(const Stream & st) const { return st.first ? s_.p.first_chunk_mel() : s_.p.chunk_mel(); }

    // New mel frames: only those whose window lies on real samples. The first
    // frames see n_fft / 2 zeros in front, as torch.stft(center=True).
    void feed(Stream & st, const std::vector<float> & pcm) {
        const Params & p = s_.p;
        const int64_t half = p.n_fft / 2, hop = p.hop_length;
        st.audio.insert(st.audio.end(), pcm.begin(), pcm.end());

        const int64_t end   = st.audio_base + int64_t(st.audio.size());
        const int64_t i_max = end >= half ? (end - half) / hop + 1 : 0;
        if (i_max > st.n_mel) {
            metrics::Span span("features");
            std::vector<float> frames;
            int64_t first_frame = 0;
            if (st.n_mel * hop < half) {
                features_->compute(st.audio.data(), st.audio.size(), /*pad_left =*/ true, frames);
            } else {
                const int64_t off = st.n_mel * hop - half - st.audio_base;
                features_->compute(st.audio.data() + off, st.audio.size() - size_t(off), /*pad_left =*/ false, frames);
                first_frame = st.n_mel;
            }
            const int64_t skip = st.n_mel - first_frame;
            const int64_t take = std::min<int64_t>(int64_t(frames.size() / p.n_mels) - skip, i_max - st.n_mel);
            if (take > 0) {
                st.mel.insert(st.mel.end(), frames.begin() + skip * p.n_mels, frames.begin() + (skip + take) * p.n_mels);
                st.n_mel += take;
            }
        }

        // keep the left context of the next frame
        const int64_t keep = std::max<int64_t>(0, st.n_mel * hop - half);
        if (keep > st.audio_base) {
            st.audio.erase(st.audio.begin(), st.audio.begin() + (keep - st.audio_base));
            st.audio_base = keep;
        }
    }

    // one encoder chunk, then greedy decoding of its frames
    void step(int slot, Stream & st, std::vector<int32_t> & tokens) {
        const Params & p = s_.p;
        const int64_t n = next_chunk(st);
        encoder_->forward(slot, st.mel.data(), int(n), st.cache_filled, prompt_, enc_);
        const int T = int(p.chunk_enc());
        st.cache_filled = std::min(st.cache_filled + T, int(p.left_context));
        const auto shown = decoder_->greedy(slot, enc_.data(), T);
        tokens.insert(tokens.end(), shown.begin(), shown.end());

        // keep pre_encode_cache frames of overlap for the next chunk
        const int64_t overlap = p.pre_encode_cache;
        if (st.first) {
            st.first = false;
            if (n < overlap) { // no history yet: the missing overlap is zeros
                st.mel.insert(st.mel.begin(), size_t(overlap - n) * p.n_mels, 0.0f);
            } else {
                st.mel.erase(st.mel.begin(), st.mel.begin() + (n - overlap) * p.n_mels);
            }
        } else {
            st.mel.erase(st.mel.begin(), st.mel.begin() + p.chunk_frames() * p.n_mels);
        }
    }

    // End of stream: zero mel frames let the last real frames see their full right
    // context, and give the predictor a silent frame to emit pending tokens.
    void finish(int slot, Stream & st, std::vector<int32_t> & tokens) {
        const Params & p = s_.p;
        if (st.mel.empty()) return;
        st.mel.resize(st.mel.size() + size_t(p.chunk_mel() + p.chunk_frames()) * p.n_mels, 0.0f);
        while (int64_t(st.mel.size() / p.n_mels) >= next_chunk(st)) step(slot, st, tokens);
    }

    const Shared &               s_;
    std::unique_ptr<Features>    features_;
    std::unique_ptr<GraphRunner> gr_;
    std::unique_ptr<Encoder>     encoder_;
    std::unique_ptr<Decoder>     decoder_;
    std::vector<Stream>          streams_;
    std::vector<float>           enc_;    // encoder output of the current chunk
    int                          prompt_ = -1;
};

//
// model
//

class NemotronAsr : public Model {
public:
    NemotronAsr(ModelLoader & ml, ggml_backend_dev_t device) : n_tensors_(ml.tensors().size()) {
        s_.p = load_params(ml);
        if (device) {
            load_weights(ml, device, s_, weights_);
        }
    }

    const char * arch() const override { return "nemotron-3.5-asr-streaming"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return s_.p.sample_rate; }

    std::string describe() const override {
        const Params & p = s_.p;
        std::string out = std::to_string(p.n_layer) + " layers, d_model " + std::to_string(p.n_embd) +
               ", vocab " + std::to_string(p.vocab_size) +
               ", chunk " + std::to_string(p.chunk_frames()) + " mel frames (" +
               std::to_string(p.chunk_samples()) + " samples), " +
               std::to_string(p.n_prompts) + " language prompts, " +
               std::to_string(n_tensors_) + " tensors";
        if (weights_) {
            out += "; weights: " + std::to_string(weights_->count()) + " tensors, " +
                   std::to_string(weights_->bytes() >> 20) + " MiB on " +
                   ggml_backend_dev_name(weights_->device());
        }
        return out;
    }

    PipelineConfig pipeline_config() const override {
        SchedulerParams asr; // units: PCM samples in, text bytes out
        asr.chunk     = s_.p.chunk_samples(); // the runner regroups samples into the encoder's mel chunks
        asr.max_slots = 16;                   // encoder caches: n_layer * left_context * n_embd * 12 bytes per slot
        return {{
            {"asr", SchedulerKind::Session, asr, ""},
        }};
    }

    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig & stage) const override {
        if (stage.name == "asr") return std::make_unique<AsrModelRunner>(s_, stage.params.max_slots);
        throw std::invalid_argument("nemotron-3.5-asr-streaming has no stage " + stage.name);
    }

private:
    Shared                   s_;        // the runners hold references: the model outlives them
    std::unique_ptr<Weights> weights_;  // null when loaded without weights
    size_t                   n_tensors_;
};

} // namespace
} // namespace nemotron_3_5_asr_streaming

std::unique_ptr<Model> load_nemotron_3_5_asr_streaming(ModelLoader & ml, ggml_backend_dev_t device) {
    return nemotron_3_5_asr_streaming::matches(ml) ? std::make_unique<nemotron_3_5_asr_streaming::NemotronAsr>(ml, device) : nullptr;
}

} // namespace vwedjat
