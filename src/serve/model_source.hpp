#pragma once

// Where a model comes from. --model is a local path or a Hugging Face repo, with the
// GGUF file as a tag (repo:QUANT, as vLLM and llama.cpp name it); --load-format picks
// GGUF or safetensors when the repo has both. Both are needed only when the repo has
// more than one choice. Nothing is guessed: a missing or unknown choice is an error that
// lists what the repo has.
//
//   --model models/nemotron.q8_0.gguf                         a local file or folder
//   --model nvidia/nemotron-3.5-asr-streaming-0.6b --load-format gguf
//                                                              GGUF and safetensors in the repo
//   --model unsloth/X-GGUF:Q4_K_M                             several GGUF files
//   --model dotieuthien/zipformer-streaming-en                 only config.json + *.safetensors
//
// The tag matches a whole token of the GGUF path, case ignored, as llama.cpp does (so
// F16 does not match BF16), and implies --load-format gguf. Files are downloaded once into the Hugging Face cache
// (as huggingface_hub lays it out, so vLLM and the Python tools share them); HF_TOKEN
// is sent when set.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vwedjat::serve {

struct ModelSource {
    std::string model;       // a local path, "user/name" or "user/name:QUANT"
    std::string load_format; // "" or "auto", "gguf", "safetensors"
};

// "user/name" or "user/name:QUANT" that is not an existing path or a .gguf /
// .safetensors file name.
bool is_hf_repo(const std::string & model);

// "user/name:QUANT" -> {"user/name", "QUANT"}; no tag -> {model, ""}
std::pair<std::string, std::string> split_quant_tag(const std::string & model);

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

// The cache of huggingface_hub: $HF_HUB_CACHE, else $HF_HOME/hub, else
// $XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub.
std::string default_download_dir();

// A repo's folder in that cache: <cache>/models--user--name. Files are in
// snapshots/<commit>/, and refs/<revision> holds the commit of a branch or tag.
std::string hf_repo_dir(const std::string & cache, const std::string & repo);

// A local path to load: src.model itself, or the files downloaded from the repo it
// names. Throws std::runtime_error when the download fails.
std::string resolve_model_path(const ModelSource & src, const std::string & revision = "main",
                               const std::string & download_dir = "");

} // namespace vwedjat::serve
