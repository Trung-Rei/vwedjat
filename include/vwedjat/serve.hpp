#pragma once

// OpenAI-compatible HTTP server (sglang_omni/serve/). `vwedjat serve` calls launch_server().

#include <vwedjat/config.hpp>

#include <string>
#include <vector>

namespace vwedjat {

// One model to serve, as the command line gives it.
struct ServerModel {
    std::string model;             // a local path or a Hugging Face repo "user/name"
    std::string format;            // repo files: "gguf" or "safetensors"; empty when the repo has one kind
    std::string quant;             // repo GGUF file, e.g. "q8_0"; empty when the repo has one GGUF
    std::string served_model_name; // the id in the API; empty = model
};

struct ServerArgs {
    std::vector<ServerModel> models;            // one pipeline per model
    std::string              revision = "main"; // of the Hugging Face repos
    std::string              download_dir;      // where repos are downloaded; empty = ~/.cache/vwedjat
    std::string              host      = "127.0.0.1";
    int                      port      = 8080;
    int                      n_threads = 16;    // HTTP threads; each open request holds one
    std::string              device;            // where the weights go; empty = first GPU, else CPU
    bool                     enable_metrics = false; // GET /metrics, Prometheus text format
    bool                     webui = true;      // GET /: a page to try the models in a browser
    std::string              trace_path;        // Chrome trace of stage batches and model spans; empty = none
    AudioChunkingConfig      audio_chunking;    // long uploads to POST /v1/audio/transcriptions
};

// Loads the models, starts their pipelines and serves until SIGINT / SIGTERM.
// Returns the process exit code.
int launch_server(const ServerArgs & args);

} // namespace vwedjat
