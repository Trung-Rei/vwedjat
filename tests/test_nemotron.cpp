// Nemotron ASR pieces that need no checkpoint (log-mel, detokenize), and with the
// official checkpoints of https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b:
//   VWEDJAT_TEST_NEMOTRON=<the .gguf>
//   VWEDJAT_TEST_NEMOTRON_SAFETENSORS=<folder with model.safetensors, config.json,
//                                      processor_config.json, tokenizer.json>
//   VWEDJAT_TEST_NEMOTRON_WAV=<16 kHz mono WAV>
// a transcription through the pipeline for each checkpoint given: two streams at once
// must agree, and with VWEDJAT_TEST_NEMOTRON_TEXT=<expected transcript> match it
// exactly. With both checkpoints: the computed positional encoding and mel filterbank
// match the ones the GGUF stores, every weight matches across the formats, and so do
// the transcripts.

#include <vwedjat/vwedjat.hpp>

#include "core/graph.hpp"
#include "core/model_loader.hpp"
#include "layers/mel.hpp"
#include "models/nemotron_3_5_asr_streaming/nemotron_3_5_asr_streaming.hpp"

#ifdef VWEDJAT_TEST_HAS_WAV
#include "serve/audio.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace vwedjat;
using namespace vwedjat::nemotron_3_5_asr_streaming;

constexpr double kPi = 3.14159265358979323846;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static Params front_end_params() {
    Params p;
    p.sample_rate    = 16000;
    p.n_mels         = 8;
    p.n_fft          = 512;
    p.hop_length     = 160;
    p.win_length     = 400;
    p.preemph        = 0.97f;
    p.log_zero_guard = 1.0f / 16777216.0f;
    return p;
}

// The same front end in double precision with a direct DFT.
static std::vector<double> reference_mel(const Params & p, const std::vector<float> & fb, const std::vector<float> & x) {
    const int n_fft = int(p.n_fft), hop = int(p.hop_length), win = int(p.win_length), n_bins = n_fft / 2 + 1;
    std::vector<double> padded(size_t(n_fft / 2), 0.0);
    for (size_t i = 0; i < x.size(); ++i) padded.push_back(x[i] - (i ? p.preemph * x[i - 1] : 0.0f));
    padded.insert(padded.end(), size_t(n_fft / 2), 0.0);
    const int n_frames = int((padded.size() - size_t(n_fft)) / size_t(hop) + 1);
    const int woff = (n_fft - win) / 2;
    std::vector<double> out;
    for (int f = 0; f < n_frames; ++f) {
        std::vector<double> power(static_cast<size_t>(n_bins));
        for (int k = 0; k < n_bins; ++k) {
            double re = 0, im = 0;
            for (int i = 0; i < win; ++i) {
                const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * i / (win - 1)));
                const double v = padded[size_t(f * hop + woff + i)] * w;
                re += v * std::cos(2.0 * kPi * k * (woff + i) / n_fft);
                im -= v * std::sin(2.0 * kPi * k * (woff + i) / n_fft);
            }
            power[size_t(k)] = re * re + im * im;
        }
        for (uint32_t m = 0; m < p.n_mels; ++m) {
            double acc = 0;
            for (int k = 0; k < n_bins; ++k) acc += fb[size_t(m) * n_bins + k] * power[size_t(k)];
            out.push_back(std::log(acc + p.log_zero_guard));
        }
    }
    return out;
}

static void test_features() {
    Shared s;
    s.p = front_end_params();
    const int n_bins = int(s.p.n_fft / 2 + 1);
    s.mel_fb.assign(size_t(n_bins) * s.p.n_mels, 0.0f);
    for (uint32_t m = 0; m < s.p.n_mels; ++m) { // triangles over bins 4m .. 4m + 40
        for (int k = 0; k < 41; ++k) s.mel_fb[size_t(m) * n_bins + 4 * m + k] = 1.0f - std::fabs(k - 20) / 20.0f;
    }
    std::vector<float> x(4000);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.3f * std::sin(0.05f * i) + 0.1f * std::sin(0.31f * i + 1.0f);

    Features fe(s);
    std::vector<float> got;
    const int n = fe.compute(x.data(), x.size(), /*pad_left =*/ true, got);
    const std::vector<double> want = reference_mel(s.p, s.mel_fb, x);
    CHECK(n == int(x.size() / s.p.hop_length) + 1);
    CHECK(got.size() == want.size());
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
    CHECK(worst < 1e-3); // log domain: float FFT vs double DFT

    // without the left padding, the first frame starts at audio[0]: frame f of a call on
    // audio[hop * f0 - n_fft / 2, ...) is frame f0 + f of the whole signal
    const size_t f0 = 10, off = f0 * s.p.hop_length - s.p.n_fft / 2;
    std::vector<float> part;
    fe.compute(x.data() + off, x.size() - off, /*pad_left =*/ false, part);
    double drift = 0;
    for (size_t m = 0; m < s.p.n_mels; ++m) drift = std::max(drift, double(std::fabs(part[m] - got[f0 * s.p.n_mels + m])));
    CHECK(drift < 1e-3); // only pre-emphasis of the window's first sample differs, outside the window
}

static void test_detokenize() {
    Shared s;
    s.p.blank_id = 8;
    s.vocab = {"<unk>", "\xE2\x96\x81hello", "\xE2\x96\x81world", ".", "\xE2\x96\x81.", "<en-US>", "\xE2\x96\x81", ",",
               "\xE2\x96\x81<en>"};
    s.p.blank_id = uint32_t(s.vocab.size());
    s.p.pred_hidden = 1;
    s.p.pred_layers = 1;

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) { init_backends(); cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); }
    CHECK(cpu);
    GraphRunner gr(cpu, 1);
    Decoder dec(s, gr, 2);

    // a language tag between words leaves one space; "▁." sticks to the word; no trailing space
    CHECK(dec.detokenize(0, {5, 1, 8, 2, 4, 6}) == "hello world.");
    // the space after "." is written with the next word
    CHECK(dec.detokenize(0, {1}) == " hello");
    CHECK(dec.detokenize(0, {7}) == ",");
    // another slot starts its own stream: no leading space
    CHECK(dec.detokenize(1, {6, 2}) == "world");
    dec.reset_slot(0);
    CHECK(dec.detokenize(0, {1}) == "hello");
}

// max |a - b|
static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, double(std::fabs(a[i] - b[i])));
    return worst;
}

// What both formats must agree on, without running the model.
static void test_formats_agree(const char * gguf_path, const char * st_path) {
    auto gguf = ModelLoader::open(gguf_path);
    auto st   = ModelLoader::open(st_path);
    st->rename(Format::Safetensors, hf_tensor_names());

    // the positional encoding and mel filterbank NVIDIA's GGUF stores, against ours
    const TensorInfo * pe_info = gguf->find_tensor("encoder.pos_enc.pe");
    CHECK(pe_info);
    const int64_t d = pe_info->shape[0], max_len = (pe_info->shape[1] + 1) / 2;
    const std::vector<float> pe_file = gguf->read_host("encoder.pos_enc.pe", pe_info->shape);
    const std::vector<float> pe      = rel_pos_encoding(d, max_len);
    // float32 sin of position * frequency: near position 0, which a streaming window
    // reaches, the two agree closely; the far rows differ by the rounding of large arguments
    std::vector<float> near_file, near;
    for (int64_t r = max_len - 1 - 256; r <= max_len - 1 + 256; ++r) {
        near_file.insert(near_file.end(), pe_file.begin() + r * d, pe_file.begin() + (r + 1) * d);
        near.insert(near.end(), pe.begin() + r * d, pe.begin() + (r + 1) * d);
    }
    std::printf("nemotron: pe max diff %.2e (positions within 256: %.2e)\n", max_diff(pe, pe_file), max_diff(near, near_file));
    CHECK(max_diff(near, near_file) < 1e-4); // the float32 ulp of a 256 argument is 1.5e-5
    CHECK(max_diff(pe, pe_file) < 2e-3);

    const TensorInfo * fb_info = gguf->find_tensor("preprocessor.fb");
    CHECK(fb_info);
    const std::vector<float> fb = layers::mel_filter_bank(fb_info->shape[0], fb_info->shape[1], 0.0, 8000.0, 16000.0,
                                                          layers::MelNorm::Slaney, layers::MelScale::Slaney);
    const double fb_diff = max_diff(fb, gguf->read_host("preprocessor.fb", fb_info->shape));
    std::printf("nemotron: mel filterbank max diff %.2e\n", fb_diff);
    CHECK(fb_diff < 1e-7);

    // vocab and language prompts
    CHECK(gguf->get_str_array({"asr.tokenizer.vocab", nullptr}) == st->get_str_array({nullptr, "tokenizer.json:model.vocab"}));
    auto prompts_gguf = gguf->get_str_int_map({"asr.rnnt.prompt_dictionary", nullptr});
    auto prompts_st   = st->get_str_int_map({nullptr, "processor_config.json:prompt_dictionary"});
    std::sort(prompts_gguf.begin(), prompts_gguf.end());
    std::sort(prompts_st.begin(), prompts_st.end());
    std::printf("nemotron: %zu / %zu language prompts\n", prompts_gguf.size(), prompts_st.size());
    for (const auto & entry : prompts_gguf) {
        CHECK(std::find(prompts_st.begin(), prompts_st.end(), entry) != prompts_st.end());
    }

    // every weight: the GGUF's (Q8_0 / F16, dequantized) against the safetensors' (F32),
    // under the GGUF name and shape, so the renaming and the shapes are checked too
    size_t n = 0;
    for (const TensorInfo & t : gguf->tensors()) {
        if (t.name == "encoder.pos_enc.pe" || t.name == "preprocessor.fb") continue;
        const std::vector<float> want = gguf->read_host(t.name, t.shape);
        const std::vector<float> got  = st->read_host(t.name, t.shape);
        double scale = 0;
        for (float v : got) scale = std::max(scale, double(std::fabs(v)));
        // Q8_0 rounds to 1/127 of each block's largest value
        const double tol = t.type == GGML_TYPE_Q8_0 ? scale / 127.0 : t.type == GGML_TYPE_F16 ? scale * 1e-3 : 0.0;
        const double diff = max_diff(want, got);
        if (diff > tol + 1e-7) std::fprintf(stderr, "%s (%s): max diff %.3e > %.3e\n", t.name.c_str(), t.dtype.c_str(), diff, tol);
        CHECK(diff <= tol + 1e-7);
        ++n;
    }
    std::printf("nemotron: %zu weights match across GGUF and safetensors\n", n);
    CHECK(n == st->tensors().size()); // and the safetensors has nothing else
}

// The transcript of `wav` through the pipeline, "" when skipped.
static std::string transcribe(const char * model_path, const char * wav) {
#ifdef VWEDJAT_TEST_HAS_WAV
    std::ifstream file(wav, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());

    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(model_path, opts);
    CHECK(audio.sample_rate == int(model->sample_rate()));
    PipelineRunner runner(*model);
    runner.start();
    Client client(runner);

    // two streams at once, in 160 ms pieces: separate slots must not share state
    std::string ids[2] = {client.open_session(), client.open_session()};
    const size_t piece = size_t(audio.sample_rate) * 160 / 1000;
    for (size_t i = 0; i < audio.samples.size(); i += piece) {
        StagePayload chunk;
        chunk.pcm.assign(audio.samples.begin() + std::ptrdiff_t(i),
                         audio.samples.begin() + std::ptrdiff_t(std::min(audio.samples.size(), i + piece)));
        for (const auto & id : ids) client.append_session(id, chunk);
    }
    std::string text[2];
    for (int k = 0; k < 2; ++k) {
        client.close_session(ids[k]);
        for (;;) {
            const StreamItem item = client.recv(ids[k]);
            CHECK(item.error.empty());
            text[k] += item.data.text;
            if (item.done) break;
        }
    }
    std::printf("nemotron (%s): %s\n", model_path, text[0].c_str());
    CHECK(!text[0].empty());
    CHECK(text[0] == text[1]);
    if (const char * expected = std::getenv("VWEDJAT_TEST_NEMOTRON_TEXT")) {
        if (text[0] != expected) std::fprintf(stderr, "expected: %s\n", expected);
        CHECK(text[0] == expected);
    }
    return text[0];
#else
    (void) model_path;
    (void) wav;
    std::printf("skipped the transcription (built without the server's WAV reader)\n");
    return "";
#endif
}

static void test_checkpoints() {
    const char * gguf = std::getenv("VWEDJAT_TEST_NEMOTRON");
    const char * st   = std::getenv("VWEDJAT_TEST_NEMOTRON_SAFETENSORS");
    const char * wav  = std::getenv("VWEDJAT_TEST_NEMOTRON_WAV");
    if (gguf && st) {
        test_formats_agree(gguf, st);
    } else {
        std::printf("skipped the format comparison (set VWEDJAT_TEST_NEMOTRON and VWEDJAT_TEST_NEMOTRON_SAFETENSORS)\n");
    }
    if (!wav || (!gguf && !st)) {
        std::printf("skipped the transcription (set VWEDJAT_TEST_NEMOTRON_WAV and a checkpoint)\n");
        return;
    }
    const std::string a = gguf ? transcribe(gguf, wav) : "";
    const std::string b = st ? transcribe(st, wav) : "";
    if (gguf && st) CHECK(a == b);
}

int main() {
    test_features();
    test_detokenize();
    test_checkpoints();
    std::printf("test_nemotron: ok\n");
    return 0;
}
