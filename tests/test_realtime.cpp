// GET /v1/realtime: live transcription over a WebSocket. Without a checkpoint, the error
// when no model that transcribes live audio is served (none, or an offline one). With VWEDJAT_TEST_NEMOTRON=<.gguf or folder> and
// VWEDJAT_TEST_NEMOTRON_WAV=<16 kHz WAV>, the WAV sent in 100 ms frames gives text before
// it is committed, and the deltas add up to the final transcript (and to
// VWEDJAT_TEST_NEMOTRON_TEXT when set).

#include <vwedjat/vwedjat.hpp>

#include "serve/audio.hpp"
#include "serve/openai_api.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::serve;
using nlohmann::json;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static std::string base64(const std::string & bytes) {
    static const char * abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (const unsigned char c : bytes) {
        acc = (acc << 8) | c;
        bits += 8;
        while (bits >= 6) out += abc[(acc >> (bits -= 6)) & 63];
    }
    if (bits) out += abc[(acc << (6 - bits)) & 63];
    while (out.size() % 4) out += '=';
    return out;
}

// the server of `models` on a free local port, for the length of `fn(port)`
template <class Fn>
static void with_server(std::vector<ServedModel> & models, Fn fn) {
    httplib::Server app;
    create_app(app, models);
    const int port = app.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server([&] { app.listen_after_bind(); });
    fn(port);
    app.stop();
    server.join();
}

static json next_event(httplib::ws::WebSocketClient & ws) {
    std::string msg;
    CHECK(ws.read(msg) == httplib::ws::Text);
    return json::parse(msg);
}

// an offline ASR model: transcription only
struct WholeAsrRunner : ModelRunner {
    std::vector<ModelRunnerOutput> run_batch(const ScheduleBatch & batch, const std::vector<StagePayload> &) override {
        std::vector<ModelRunnerOutput> out;
        for (const auto & item : batch.items) out.push_back({item.id, StagePayload{}, true});
        return out;
    }
};

struct WholeAsrSimpleScheduler : SimpleScheduler {
    using SimpleScheduler::SimpleScheduler;
    const char * name() const override { return "whole_asr_simple_scheduler"; }
};

struct WholeAsr : Model {
    const char * arch() const override { return "whole-asr"; }
    Task         task() const override { return Task::ASR; }
    uint32_t     sample_rate() const override { return 16000; }
    std::string  describe() const override { return ""; }
    ModelCapabilities capabilities() const override { return {true, false, false}; }
    PipelineConfig pipeline_config() const override { return {{{"asr", SchedulerKind::Simple, SchedulerParams{}, ""}}}; }
    std::unique_ptr<Scheduler> create_scheduler(const StageConfig & stage) const override {
        return std::make_unique<WholeAsrSimpleScheduler>(stage.params);
    }
    std::unique_ptr<ModelRunner> create_model_runner(const StageConfig &) const override {
        return std::make_unique<WholeAsrRunner>();
    }
};

static void expect_refused(std::vector<ServedModel> & models, const std::string & query) {
    with_server(models, [&](int port) {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/realtime" + query);
        CHECK(ws.connect());
        const json event = next_event(ws);
        CHECK(event["type"] == "error");
        CHECK(event["error"]["message"] ==
              "no model that transcribes live audio is loaded");
    });
}

static void test_no_model() {
    std::vector<ServedModel> none;
    expect_refused(none, "");

    std::vector<ServedModel> offline(1);
    offline[0].name   = "whole";
    offline[0].model  = std::make_unique<WholeAsr>();
    offline[0].runner = std::make_unique<PipelineRunner>(*offline[0].model);
    offline[0].runner->start();
    offline[0].client = std::make_unique<Client>(*offline[0].runner);
    expect_refused(offline, "?model=whole");
    offline[0].client.reset();
    offline[0].runner->stop();
}

static void test_nemotron(const char * model_path, const char * wav_path) {
    std::ifstream file(wav_path, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());

    LoadOptions opts;
    opts.device = "CPU";
    std::vector<ServedModel> models(1);
    models[0].name   = "nemotron";
    models[0].model  = load_model(model_path, opts);
    models[0].runner = std::make_unique<PipelineRunner>(*models[0].model);
    models[0].runner->start();
    models[0].client = std::make_unique<Client>(*models[0].runner);
    CHECK(audio.sample_rate == int(models[0].model->sample_rate()));

    with_server(models, [&](int port) {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/realtime?model=nemotron");
        ws.set_read_timeout(120);
        CHECK(ws.connect());
        json event = next_event(ws);
        CHECK(event["type"] == "transcription_session.created");
        CHECK(event["session"]["input_sample_rate"] == audio.sample_rate);

        // 100 ms frames: the first as base64 JSON, the rest as binary PCM16
        const size_t frame = size_t(audio.sample_rate) / 10;
        for (size_t i = 0; i < audio.samples.size(); i += frame) {
            const std::vector<float> part(audio.samples.begin() + std::ptrdiff_t(i),
                                          audio.samples.begin() + std::ptrdiff_t(std::min(audio.samples.size(), i + frame)));
            const std::string pcm = encode_pcm16(part);
            CHECK(i == 0 ? ws.send(json{{"type", "input_audio_buffer.append"}, {"audio", base64(pcm)}}.dump())
                         : ws.send(pcm.data(), pcm.size()));
        }
        // text arrives while the stream is still open
        std::string deltas;
        event = next_event(ws);
        CHECK(event["type"] == "conversation.item.input_audio_transcription.delta");
        deltas += event["delta"].get<std::string>();

        CHECK(ws.send(json{{"type", "input_audio_buffer.commit"}}.dump()));
        for (;;) {
            event = next_event(ws);
            if (event["type"] == "conversation.item.input_audio_transcription.delta") {
                deltas += event["delta"].get<std::string>();
                continue;
            }
            CHECK(event["type"] == "conversation.item.input_audio_transcription.completed");
            break;
        }
        const std::string transcript = event["transcript"];
        std::printf("realtime: %s\n", transcript.c_str());
        CHECK(transcript == deltas);
        if (const char * expected = std::getenv("VWEDJAT_TEST_NEMOTRON_TEXT")) CHECK(transcript == expected);
    });
    models[0].client.reset();
    models[0].runner->stop();
}

int main() {
    test_no_model();
    const char * model = std::getenv("VWEDJAT_TEST_NEMOTRON");
    const char * wav   = std::getenv("VWEDJAT_TEST_NEMOTRON_WAV");
    if (model && wav) {
        init_backends();
        test_nemotron(model, wav);
    } else {
        std::printf("skipped the live transcription (set VWEDJAT_TEST_NEMOTRON and VWEDJAT_TEST_NEMOTRON_WAV)\n");
    }
    std::printf("test_realtime: ok\n");
    return 0;
}
