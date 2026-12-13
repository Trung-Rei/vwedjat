#pragma once

// Where a model comes from. --model is a local path or a Hugging Face repo; for a
// repo, --format and --quant pick its files and are needed only when it has more
// than one choice. Nothing is guessed: a missing or unknown choice is an error that
// lists what the repo has.
//
//   --model models/nemotron.q8_0.gguf                         a local file or folder
//   --model nvidia/nemotron-3.5-asr-streaming-0.6b --format gguf
//                                                              GGUF and safetensors in the repo
//   --model unsloth/X-GGUF --quant Q4_K_M                     several GGUF files
//   --model dotieuthien/zipformer-streaming-en                 only config.json + *.safetensors
//
// --quant matches a whole token of the GGUF path, case ignored, as llama.cpp does
// (so F16 does not match BF16). Files are downloaded once into the download dir;
// HF_TOKEN is sent when set.

#include <cstdint>
#include <string>
#include <vector>

namespace vwedjat::serve {

struct ModelSource {
    std::string model;  // a local path or "user/name"
    std::string format; // "", "gguf" or "safetensors"
    std::string quant;  // "" or e.g. "q8_0"
};

// "user/name" that is not an existing path or a .gguf / .safetensors file name.
bool is_hf_repo(const std::string & model);

struct HfFile {
    std::string path; // in the repo
    uint64_t    size = 0;
};

// What to download from a repo and what to load afterwards.
struct HfPlan {
    std::vector<HfFile> files;
    std::string         load; // the GGUF file, or "" for the repo folder (config.json + safetensors)
};

// Throws std::invalid_argument listing what the repo has when the choice is missing,
// unknown or matches more than one file.
HfPlan plan_hf_download(const std::vector<HfFile> & repo_files, const ModelSource & src);

// $VWEDJAT_CACHE, else ~/.cache/vwedjat (%LOCALAPPDATA%\vwedjat on Windows)
std::string default_download_dir();

// A local path to load: src.model itself, or the files downloaded from the repo it
// names. Throws std::runtime_error when the download fails.
std::string resolve_model_path(const ModelSource & src, const std::string & revision = "main",
                               const std::string & download_dir = "");

} // namespace vwedjat::serve
