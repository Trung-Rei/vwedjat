// --model: local paths vs Hugging Face repos, and which repo files --format / --quant pick.
// No network: the repo listings are written out here.

#include "serve/model_source.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using namespace vwedjat::serve;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// the error message, or "" when no std::invalid_argument is thrown
static std::string error_of(const std::vector<HfFile> & files, const ModelSource & src) {
    try {
        plan_hf_download(files, src);
    } catch (const std::invalid_argument & e) {
        return e.what();
    }
    return "";
}

static bool contains(const std::string & s, const std::string & part) {
    return s.find(part) != std::string::npos;
}

int main() {
    // what is a repo id
    CHECK(is_hf_repo("nvidia/nemotron-3.5-asr-streaming-0.6b"));
    CHECK(!is_hf_repo("nvidia/nemotron-3.5-asr-streaming-0.6b:q8_0")); // no tag syntax: --quant
    CHECK(!is_hf_repo("models/x.gguf"));                                // a weights file, even when missing
    CHECK(!is_hf_repo("/abs/path.gguf"));
    CHECK(!is_hf_repo("model.gguf"));
    CHECK(!is_hf_repo("a/b/c"));
    CHECK(!is_hf_repo("."));

    // NVIDIA's Nemotron repo (abridged): one GGUF, safetensors, a .nemo, docs and images
    const std::string nv = "nvidia/nemotron-3.5-asr-streaming-0.6b";
    const std::vector<HfFile> nemotron = {
        {".gitattributes", 1}, {"README.md", 1}, {"config.json", 2}, {"generation_config.json", 1},
        {"model.safetensors", 2552}, {"nemotron-3.5-asr-streaming-0.6b.nemo", 2368},
        {"nemotron-3.5-asr-streaming-0.6b.q8_0.gguf", 742}, {"processor_config.json", 1},
        {"tokenizer.json", 1}, {"tokenizer_config.json", 1}, {"arch_slide10.png", 1},
    };
    // both formats: --format is needed
    CHECK(contains(error_of(nemotron, {nv, "", ""}), "--format gguf or --format safetensors"));
    // the only GGUF file needs no --quant
    HfPlan p = plan_hf_download(nemotron, {nv, "gguf", ""});
    CHECK(p.files.size() == 1 && p.load == "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf");
    CHECK(plan_hf_download(nemotron, {nv, "GGUF", "Q8_0"}).load == p.load);
    // a quant it does not have: the error lists the ones it has
    const std::string missing = error_of(nemotron, {nv, "gguf", "q4_k_m"});
    CHECK(contains(missing, "no --quant q4_k_m") && contains(missing, "q8_0"));
    // safetensors: weights, configs, tokenizer; not the .nemo, the GGUF, docs or images
    p = plan_hf_download(nemotron, {nv, "safetensors", ""});
    CHECK(p.load.empty() && p.files.size() == 5);
    CHECK(contains(error_of(nemotron, {nv, "safetensors", "q8_0"}), "--quant picks a GGUF file"));
    CHECK(contains(error_of(nemotron, {nv, "onnx", ""}), "--format is gguf or safetensors"));

    // a safetensors-only repo needs neither flag
    const std::vector<HfFile> zipformer = {
        {"README.md", 1}, {"bpe.model", 1}, {"config.json", 1}, {"model.safetensors", 262}, {".gitattributes", 1},
    };
    p = plan_hf_download(zipformer, {"dotieuthien/zipformer-streaming-en", "", ""});
    CHECK(p.load.empty() && p.files.size() == 3);
    CHECK(contains(error_of(zipformer, {"dotieuthien/zipformer-streaming-en", "gguf", ""}), "no GGUF"));

    // several GGUF files: --quant is needed, matched as a whole token (f16 is not bf16);
    // imatrix and mmproj files are not models
    const std::vector<HfFile> many = {
        {"Model-BF16.gguf", 10}, {"Model-F16.gguf", 10}, {"Model-Q4_K_M.gguf", 4}, {"Model-Q8_0.gguf", 8},
        {"imatrix_unsloth.gguf", 1}, {"mmproj-F16.gguf", 1},
    };
    const std::string none = error_of(many, {"u/m", "", ""});
    CHECK(contains(none, "add --quant") && contains(none, "q4_k_m") && !contains(none, "imatrix"));
    CHECK(plan_hf_download(many, {"u/m", "", "f16"}).load == "Model-F16.gguf");
    CHECK(plan_hf_download(many, {"u/m", "", "bf16"}).load == "Model-BF16.gguf");
    CHECK(plan_hf_download(many, {"u/m", "", "Q4_K_M"}).load == "Model-Q4_K_M.gguf");
    CHECK(contains(error_of(many, {"u/m", "", "q4_k"}), "no --quant q4_k")); // not a prefix of q4_k_m

    // one quant in two files: refused, never the first one
    const std::vector<HfFile> twice = {{"a/M-Q8_0.gguf", 8}, {"b/M-Q8_0.gguf", 8}};
    CHECK(contains(error_of(twice, {"u/m", "", "q8_0"}), "matches several files"));

    // split GGUF files are refused
    const std::vector<HfFile> split = {{"M-Q8_0-00001-of-00002.gguf", 5}, {"M-Q8_0-00002-of-00002.gguf", 5}};
    CHECK(contains(error_of(split, {"u/m", "", "q8_0"}), "split"));

    // --format / --quant on a local path are refused, not ignored
    bool refused = false;
    try {
        resolve_model_path({"models/x.gguf", "", "q8_0"});
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    CHECK(refused && resolve_model_path({"models/x.gguf", "", ""}) == "models/x.gguf");

    std::printf("test_model_source: ok\n");
    return 0;
}
