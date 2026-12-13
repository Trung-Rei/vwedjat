// Nemotron ASR pieces that need no checkpoint (log-mel, detokenize), and with
//   VWEDJAT_TEST_NEMOTRON=<official .gguf> VWEDJAT_TEST_NEMOTRON_WAV=<16 kHz mono WAV>
// a transcription through the pipeline: two streams at once must agree, and with
// VWEDJAT_TEST_NEMOTRON_TEXT=<expected transcript> match it exactly.

#include <vwedjat/vwedjat.hpp>

#include "core/graph.hpp"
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

static void test_transcribe() {
    const char * gguf = std::getenv("VWEDJAT_TEST_NEMOTRON");
    const char * wav  = std::getenv("VWEDJAT_TEST_NEMOTRON_WAV");
    if (!gguf || !wav) {
        std::printf("skipped the transcription (set VWEDJAT_TEST_NEMOTRON and VWEDJAT_TEST_NEMOTRON_WAV)\n");
        return;
    }
#ifdef VWEDJAT_TEST_HAS_WAV
    std::ifstream file(wav, std::ios::binary);
    CHECK(file);
    std::stringstream bytes;
    bytes << file.rdbuf();
    const Audio audio = decode_wav(bytes.str());

    LoadOptions opts;
    opts.device = "CPU";
    const auto model = load_model(gguf, opts);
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
    std::printf("nemotron: %s\n", text[0].c_str());
    CHECK(!text[0].empty());
    CHECK(text[0] == text[1]);
    if (const char * expected = std::getenv("VWEDJAT_TEST_NEMOTRON_TEXT")) {
        if (text[0] != expected) std::fprintf(stderr, "expected: %s\n", expected);
        CHECK(text[0] == expected);
    }
#else
    std::printf("skipped the transcription (built without the server's WAV reader)\n");
#endif
}

int main() {
    test_features();
    test_detokenize();
    test_transcribe();
    std::printf("test_nemotron: ok\n");
    return 0;
}
