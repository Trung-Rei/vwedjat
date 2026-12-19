// Writes tiny checkpoints in both formats and checks that each loads into the right model.

#include <vwedjat/schedulers.hpp>
#include <vwedjat/model.hpp>
#include <vwedjat/pipeline.hpp>

#include <gguf.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace vwedjat;
namespace fs = std::filesystem;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

// HF-style folder: config.json + model.safetensors holding one F32 tensor of 4 values
static std::string write_safetensors_dir(const fs::path & dir, const std::string & config) {
    fs::create_directories(dir);
    std::ofstream(dir / "config.json") << config;

    const std::string header = R"({"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}})";
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((n >> (8 * i)) & 0xff));
    out << header << std::string(16, '\0');
    return dir.string();
}

static std::string write_nemotron_gguf(const fs::path & dir) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str (g, "general.architecture", "asr");
    gguf_set_val_str (g, "asr.head_type", "rnnt");
    gguf_set_val_u32 (g, "asr.preprocessor.sample_rate", 16000);
    gguf_set_val_u32 (g, "asr.preprocessor.features", 128);
    gguf_set_val_u32 (g, "asr.encoder.n_layers", 24);
    gguf_set_val_u32 (g, "asr.encoder.d_model", 1024);
    gguf_set_val_u32 (g, "asr.encoder.subsampling_factor", 8);
    gguf_set_val_bool(g, "asr.encoder.cache_supported", true);
    gguf_set_val_u32 (g, "asr.encoder.train_right_ctx", 1);
    gguf_set_val_u32 (g, "asr.rnnt.vocab_size", 1024);
    const std::string path = (dir / "nemotron.gguf").string();
    CHECK(gguf_write_to_file(g, path.c_str(), true));
    gguf_free(g);
    return path;
}

// the scheduler of each stage, by name: the model's own, <model>_<stage>_<core>
static std::vector<std::string> scheduler_names(const Model & m) {
    std::vector<std::string> names;
    for (const StageConfig & stage : m.pipeline_config().stages) names.push_back(stage_scheduler(m, stage)->name());
    return names;
}

static void check_nemotron(const Model & m) {
    CHECK(std::string(m.arch()) == "nemotron-3.5-asr-streaming");
    CHECK(m.task() == Task::ASR);
    CHECK(m.sample_rate() == 16000);
    const PipelineConfig config = m.pipeline_config();
    CHECK(config.stages.size() == 1);
    CHECK(config.stages[0].name == "asr" && config.stages[0].scheduler == SchedulerKind::Session);
    CHECK(config.stages[0].params.chunk == 16 * 160); // (1 + 1) * 8 mel frames of 160 samples
    CHECK(scheduler_names(m) == std::vector<std::string>{"nemotron_asr_session_scheduler"});
    CHECK(m.capabilities().transcription && m.capabilities().realtime && !m.capabilities().speech);
    PipelineRunner runner(m);                         // every stage gets a model runner
}

int main(int argc, char ** argv) {
    const fs::path dir = argc > 1 ? argv[1] : ".";

    // the fake checkpoints have hparams but no tensors
    LoadOptions header_only;
    header_only.weights = false;

    // Nemotron, GGUF
    check_nemotron(*load_model(write_nemotron_gguf(dir), header_only));

    // Nemotron, safetensors with transformers' config.json and processor_config.json
    const std::string nemotron_st = write_safetensors_dir(dir / "nemotron_st", R"({
        "model_type": "nemotron3_5_asr", "vocab_size": 1024,
        "encoder_config": {"model_type": "nemotron_asr_streaming_encoder", "num_hidden_layers": 24,
                           "hidden_size": 1024, "subsampling_factor": 8, "sliding_window": 71,
                           "default_num_lookahead_tokens": 1}
    })");
    std::ofstream(fs::path(nemotron_st) / "processor_config.json") << R"({
        "feature_extractor": {"sampling_rate": 16000, "feature_size": 128, "hop_length": 160, "win_length": 400}
    })";
    check_nemotron(*load_model(nemotron_st, header_only));

    // Zipformer2, safetensors with the config.json of tools/convert/zipformer_to_safetensors.py:
    // encoder.causal picks the streaming or the offline model
    auto zipformer_config = [](bool causal) {
        return std::string(R"({
            "architecture": "zipformer2-transducer", "sample_rate": 16000,
            "fbank": {"num_mel_bins": 80},
            "encoder": {"num_encoder_layers": [2, 2, 3, 4, 3, 2], "downsampling_factor": [1, 2, 4, 8, 4, 2],
                        "feedforward_dim": [512, 768, 1024, 1536, 1024, 768], "num_heads": [4, 4, 4, 8, 4, 4],
                        "encoder_dim": [192, 256, 384, 512, 384, 256], "cnn_module_kernel": [31, 31, 15, 15, 15, 31],
                        "query_head_dim": 32, "value_head_dim": 12, "pos_head_dim": 4, "pos_dim": 48,
                        "output_downsampling_factor": 2, )") +
               (causal ? R"("causal": true, "chunk_size": 16, "left_context_frames": 128)" : R"("causal": false)") + R"(},
            "decoder": {"vocab_size": 500, "decoder_dim": 512, "context_size": 2, "blank_id": 0},
            "joiner": {"joiner_dim": 512}
        })";
    };
    auto check_zipformer = [](const Model & m, const char * arch) {
        CHECK(std::string(m.arch()) == arch);
        CHECK(m.task() == Task::ASR);
        CHECK(m.sample_rate() == 16000);
        PipelineRunner runner(m);
        return m.pipeline_config();
    };
    const PipelineConfig streaming = check_zipformer(
        *load_model(write_safetensors_dir(dir / "zipformer_streaming", zipformer_config(true)), header_only),
        "zipformer-asr-streaming");
    CHECK(streaming.stages.size() == 1);
    CHECK(scheduler_names(*load_model((dir / "zipformer_streaming").string(), header_only)) ==
          std::vector<std::string>{"zipformer_streaming_asr_session_scheduler"});
    CHECK(load_model((dir / "zipformer_streaming").string(), header_only)->capabilities().realtime);
    CHECK(streaming.stages[0].name == "asr" && streaming.stages[0].scheduler == SchedulerKind::Session);
    CHECK(streaming.stages[0].params.chunk == 32 * 160); // 2 * chunk_size fbank frames of 160 samples
    CHECK(!streaming.audio_chunking.enabled); // a stream takes its audio as it comes
    const auto offline = load_model(write_safetensors_dir(dir / "zipformer_offline", zipformer_config(false)), header_only);
    const PipelineConfig offline_config = check_zipformer(*offline, "zipformer-asr-offline");
    // the encoder on one thread, the greedy search on another
    CHECK(offline_config.stages.size() == 2);
    CHECK(offline_config.stages[0].name == "encoder" && offline_config.stages[0].next == "decoder");
    CHECK(offline_config.stages[1].name == "decoder" && offline_config.stages[1].next.empty());
    CHECK(offline_config.stages[0].scheduler == SchedulerKind::Simple && offline_config.stages[1].scheduler == SchedulerKind::Simple);
    CHECK(scheduler_names(*offline) == (std::vector<std::string>{"zipformer_offline_encoder_simple_scheduler",
                                                                 "zipformer_offline_decoder_simple_scheduler"}));
    CHECK(offline->capabilities().transcription && !offline->capabilities().realtime); // waits for whole utterances
    CHECK(offline_config.audio_chunking.enabled); // the server splits long uploads into utterances
    const SchedulerParams params = offline_config.stages[0].params;
    {
        // the offline stage batches whole requests while the batch padded to its longest fits
        const int64_t s = 16000, budget = params.max_batch_units;
        CHECK(budget == 240 * s);
        const int64_t secs[5] = {40, 80, 40, 100, 4};
        auto batch_of = [&](int64_t second) {
            const auto sched = stage_scheduler(*offline, offline_config.stages[0]);
            CHECK(std::string(sched->name()) == "zipformer_offline_encoder_simple_scheduler");
            for (int i = 0; i < 5; ++i) {
                const RequestId id = sched->submit();
                CHECK(id == i);
                // the first is still receiving: not ready
                sched->push_input(id, (i == 1 ? second : secs[i]) * s, /*close=*/i != 0);
            }
            ScheduleBatch batch;
            CHECK(sched->next_batch(batch));
            return batch;
        };
        // 80 s, then 40 s (2 x 80 = 160 s), then 100 s would make 3 x 100 = 300 s: the batch
        // ends there, the 4 s request after it waits rather than pass the 100 s one
        ScheduleBatch batch = batch_of(80);
        CHECK(batch.items.size() == 2 && batch.items[0].id == 1 && batch.items[1].id == 2);
        CHECK(batch.items[0].n_units == 80 * s && batch.items[0].pos == 0);
        // a request longer than the budget runs alone
        batch = batch_of(300);
        CHECK(batch.items.size() == 1 && batch.items[0].id == 1);
    }

    // CosyVoice3, safetensors
    auto tts = load_model(write_safetensors_dir(dir / "cosyvoice3_st", R"({
        "model_type": "cosyvoice3", "sample_rate": 24000, "token_rate": 25,
        "llm": {"n_layer": 24, "n_embd": 896, "speech_vocab_size": 6561}
    })"), header_only);
    CHECK(std::string(tts->arch()) == "cosyvoice-3-tts-streaming");
    CHECK(tts->task() == Task::TTS);
    CHECK(tts->sample_rate() == 24000);
    const PipelineConfig config = tts->pipeline_config();
    CHECK(config.stages.size() == 3);
    CHECK(config.stages[0].scheduler == SchedulerKind::Simple           && config.stages[0].next == "tts_engine");
    CHECK(config.stages[1].scheduler == SchedulerKind::Omni             && config.stages[1].next == "vocoder");
    CHECK(config.stages[2].scheduler == SchedulerKind::StreamingVocoder && config.stages[2].next.empty());
    CHECK(scheduler_names(*tts) == (std::vector<std::string>{"cosyvoice3_preprocessing_simple_scheduler",
                                                             "cosyvoice3_tts_engine_omni_scheduler",
                                                             "cosyvoice3_vocoder_streaming_vocoder_scheduler"}));
    CHECK(tts->capabilities().speech && !tts->capabilities().transcription && !tts->capabilities().realtime);
    PipelineRunner runner(*tts);

    // unknown format
    bool threw = false;
    try { load_model((dir / "model.bin").string(), header_only); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    return 0;
}
