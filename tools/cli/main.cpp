// vwedjat: command line (sglang_omni/cli/). Options are long only, named as in vLLM / sglang.
//
//   vwedjat serve --model M [--format F] [--quant Q] [--served-model-name N] [--model M ...]
//                 [--device D] [--host H] [--port P] [--threads N] [--enable-metrics] [--no-webui]
//                 [--trace FILE] [--max-audio-clip-s S] [--max-total-audio-s S] [--max-concurrent-chunks N]
//   vwedjat transcribe --model M [--format F] [--quant Q] [--device D] AUDIO.wav
//   vwedjat bench --model M [--format F] [--quant Q] [--device D] [--streams N] [--rounds R]
//                 [--realtime] (AUDIO.wav | --text T)
//   vwedjat inspect --model M [--format F] [--quant Q]
//   vwedjat devices
//
// M is a local .gguf file or model folder, or a Hugging Face repo "user/name"; --format,
// --quant, --revision and --download-dir apply to repos.

#include <vwedjat/vwedjat.hpp>

#ifdef VWEDJAT_HAS_SERVER
#include <vwedjat/serve.hpp>

#include "serve/audio.hpp"
#include "serve/model_source.hpp"

namespace vwedjat {
int bench(int argc, char ** argv); // bench.cpp
}
#endif

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace vwedjat;

static int usage(FILE * out, int code) {
    std::fprintf(out,
        "usage: vwedjat <command> [options]\n"
        "\n"
        "commands:\n"
        "  serve                            OpenAI-compatible server\n"
        "        --model M                  model to serve; repeat it to serve several\n"
        "        --served-model-name NAME   its id in the API (default: M)\n"
        "        --device NAME              device for the weights, from `vwedjat devices`\n"
        "                                   (default: the first GPU, else the CPU)\n"
        "        --host HOST                address to listen on (default 127.0.0.1)\n"
        "        --port PORT                port (default 8080)\n"
        "        --threads N                HTTP threads = concurrent requests (default 16)\n"
        "        --enable-metrics           Prometheus metrics at GET /metrics\n"
        "        --no-webui                 no web page at GET / to try the models\n"
        "        --trace FILE               Chrome trace of stage batches and model steps (ui.perfetto.dev)\n"
        "        --max-audio-clip-s S       transcriptions longer than this are split into chunks of at most\n"
        "                                   S seconds, each a request, cut at quiet points (default 30;\n"
        "                                   models that take whole utterances)\n"
        "        --max-total-audio-s S      refuse longer transcriptions, 0 = no limit (default 3600)\n"
        "        --max-concurrent-chunks N  chunks of one transcription in flight at once (default 8)\n"
        "  transcribe --model M AUDIO.wav\n"
        "                                   stream a WAV file (at the model's rate) through an ASR model\n"
        "  bench --model M (AUDIO.wav | --text TEXT)\n"
        "                                   latency and throughput, client side and per stage / model step\n"
        "        --streams N                requests at once per round (default 1)\n"
        "        --rounds R                 measured rounds (default 3), after one warm-up round\n"
        "        --realtime                 ASR: feed the audio at its pace (default: as fast as possible)\n"
        "        --no-warmup                measure the first round too\n"
        "        --trace FILE               Chrome trace of the measured rounds\n"
        "  inspect --model M                model, hparams and pipeline of a checkpoint (no weights read)\n"
        "  devices                          ggml devices of this build\n"
        "\n"
        "every command that loads a model also takes:\n"
        "        --format F                 gguf or safetensors, when the repo has both\n"
        "        --quant Q                  GGUF file of the repo (e.g. q8_0), when it has several\n"
        "        --revision REV             branch, tag or commit of a Hugging Face repo (default main)\n"
        "        --download-dir DIR         where repos are downloaded (default ~/.cache/vwedjat)\n"
        "        --device NAME              (not inspect)\n"
        "\n"
        "M is a local .gguf file, a model folder (config.json + *.safetensors), or a Hugging Face\n"
        "repo user/name. When the repo has more than one choice and --format / --quant does not\n"
        "pick one, the error lists them. HF_TOKEN is used for private repos.\n");
    return code;
}

static int devices() {
    init_backends();
    for (const auto & dev : list_devices()) {
        std::cout << dev.name << " (" << dev.type << "): " << dev.description << '\n';
    }
    return 0;
}

static int inspect(int argc, char ** argv) {
    std::string source, format, quant, revision = "main", download_dir;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model")              source = value();
        else if (a == "--format")        format = value();
        else if (a == "--quant")         quant = value();
        else if (a == "--revision")      revision = value();
        else if (a == "--download-dir")  download_dir = value();
        else throw std::invalid_argument("unknown option " + a);
    }
    if (source.empty()) throw std::invalid_argument("inspect needs --model");
#ifdef VWEDJAT_HAS_SERVER
    const std::string path = serve::resolve_model_path({source, format, quant}, revision, download_dir);
#else
    // Hugging Face downloads live in the server library
    if (!format.empty() || !quant.empty()) throw std::invalid_argument("--format and --quant need the server build");
    const std::string & path = source;
#endif
    LoadOptions opts;
    opts.weights = false;
    const auto model = load_model(path, opts);
    std::cout << "arch:        " << model->arch() << '\n'
              << "task:        " << to_string(model->task()) << '\n'
              << "sample_rate: " << model->sample_rate() << '\n'
              << "details:     " << model->describe() << '\n'
              << "pipeline:\n";
    for (const auto & stage : model->pipeline_config().stages) {
        std::cout << "  " << stage.name << " [" << stage_batch_policy(*model, stage)->name() << "]"
                  << (stage.next.empty() ? "" : " -> " + stage.next) << '\n';
    }
    return 0;
}

#ifdef VWEDJAT_HAS_SERVER
static int serve(int argc, char ** argv) {
    ServerArgs args;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        // --format, --quant and --served-model-name belong to the --model before them
        auto last = [&]() -> ServerModel & {
            if (args.models.empty()) throw std::invalid_argument(a + " comes after its --model");
            return args.models.back();
        };
        if (a == "--model")                   args.models.push_back({value(), "", "", ""});
        else if (a == "--format")             last().format = value();
        else if (a == "--quant")              last().quant = value();
        else if (a == "--served-model-name")  last().served_model_name = value();
        else if (a == "--revision")      args.revision = value();
        else if (a == "--download-dir")  args.download_dir = value();
        else if (a == "--device")        args.device = value();
        else if (a == "--host")          args.host = value();
        else if (a == "--port")          args.port = std::stoi(value());
        else if (a == "--threads")       args.n_threads = std::stoi(value());
        else if (a == "--enable-metrics") args.enable_metrics = true;
        else if (a == "--no-webui")      args.webui = false;
        else if (a == "--trace")         args.trace_path = value();
        else if (a == "--max-audio-clip-s")      args.audio_chunking.max_audio_clip_s = std::stod(value());
        else if (a == "--max-total-audio-s")     args.audio_chunking.max_total_audio_s = std::stod(value());
        else if (a == "--max-concurrent-chunks") args.audio_chunking.max_concurrent_chunks = std::stoi(value());
        else throw std::invalid_argument("unknown option " + a);
    }
    return launch_server(args);
}

// Feeds the file in 160 ms pieces, as a live client would, and prints the text as it comes.
static int transcribe(int argc, char ** argv) {
    serve::ModelSource src;
    std::string device, wav_path, revision = "main", download_dir;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model")              src.model = value();
        else if (a == "--format")        src.format = value();
        else if (a == "--quant")         src.quant = value();
        else if (a == "--device")        device = value();
        else if (a == "--revision")      revision = value();
        else if (a == "--download-dir")  download_dir = value();
        else if (!a.empty() && a[0] == '-') throw std::invalid_argument("unknown option " + a);
        else if (wav_path.empty())       wav_path = a;
        else throw std::invalid_argument("more than one audio file");
    }
    if (src.model.empty() || wav_path.empty()) throw std::invalid_argument("transcribe needs --model and AUDIO.wav");

    std::ifstream file(wav_path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + wav_path);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());

    LoadOptions opts;
    opts.device = device;
    const auto model = load_model(serve::resolve_model_path(src, revision, download_dir), opts);
    if (model->task() != Task::ASR) throw std::runtime_error(src.model + " is not an ASR model");
    if (uint32_t(audio.sample_rate) != model->sample_rate()) {
        throw std::runtime_error(wav_path + " is " + std::to_string(audio.sample_rate) + " Hz, the model takes " +
                                 std::to_string(model->sample_rate()) + " Hz");
    }
    std::fprintf(stderr, "%s: %s\n", model->arch(), model->describe().c_str());

    PipelineRunner runner(*model);
    runner.start();
    Client client(runner);
    const std::string id = client.open_session();
    const size_t piece = size_t(audio.sample_rate) * 160 / 1000;
    for (size_t i = 0; i < audio.samples.size(); i += piece) {
        StagePayload chunk;
        chunk.pcm.assign(audio.samples.begin() + long(i),
                         audio.samples.begin() + long(std::min(audio.samples.size(), i + piece)));
        client.append_session(id, chunk);
    }
    client.close_session(id);
    for (;;) {
        const StreamItem item = client.recv(id);
        if (!item.error.empty()) throw std::runtime_error(item.error);
        std::cout << item.data.text << std::flush;
        if (item.done) break;
    }
    std::cout << '\n';
    return 0;
}
#endif

int main(int argc, char ** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    try {
        if (cmd == "devices" && argc == 2) return devices();
        if (cmd == "inspect") return inspect(argc, argv);
#ifdef VWEDJAT_HAS_SERVER
        if (cmd == "serve") return ::serve(argc, argv); // not the vwedjat::serve namespace
        if (cmd == "bench") return bench(argc, argv);
        if (cmd == "transcribe") return transcribe(argc, argv);
#else
        if (cmd == "serve" || cmd == "bench" || cmd == "transcribe") {
            std::fprintf(stderr, "error: built without the server (VWEDJAT_BUILD_SERVER=OFF)\n");
            return 1;
        }
#endif
    } catch (const std::invalid_argument & e) {
        std::fprintf(stderr, "error: %s\n\n", e.what());
        return usage(stderr, 2);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    if (cmd == "-h" || cmd == "--help") return usage(stdout, 0);
    return usage(stderr, 2);
}
