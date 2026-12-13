// Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.

#include "layers/mel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace vwedjat::layers {

namespace {

// Slaney: linear below 1 kHz, logarithmic above
constexpr double kMinLogHz  = 1000.0;
constexpr double kMinLogMel = 15.0;

} // namespace

double hertz_to_mel(double hz, MelScale scale) {
    switch (scale) {
        case MelScale::Htk:   return 2595.0 * std::log10(1.0 + hz / 700.0);
        case MelScale::Kaldi: return 1127.0 * std::log(1.0 + hz / 700.0);
        case MelScale::Slaney:
            return hz >= kMinLogHz ? kMinLogMel + std::log(hz / kMinLogHz) * (27.0 / std::log(6.4)) : 3.0 * hz / 200.0;
    }
    return 0.0;
}

double mel_to_hertz(double mel, MelScale scale) {
    switch (scale) {
        case MelScale::Htk:   return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
        case MelScale::Kaldi: return 700.0 * (std::exp(mel / 1127.0) - 1.0);
        case MelScale::Slaney:
            return mel >= kMinLogMel ? kMinLogHz * std::exp(std::log(6.4) / 27.0 * (mel - kMinLogMel)) : 200.0 * mel / 3.0;
    }
    return 0.0;
}

std::vector<float> mel_filter_bank(int64_t n_freq, int64_t n_mels, double min_hz, double max_hz, double sample_rate,
                                   MelNorm norm, MelScale scale) {
    if (n_freq < 2 || n_mels < 1 || min_hz > max_hz) {
        throw std::invalid_argument("mel_filter_bank: n_freq " + std::to_string(n_freq) + ", n_mels " +
                                    std::to_string(n_mels) + ", min_hz " + std::to_string(min_hz) + " > max_hz " +
                                    std::to_string(max_hz) + "?");
    }
    // n_mels + 2 edges, evenly spaced on the mel scale
    const double mel_min = hertz_to_mel(min_hz, scale), mel_max = hertz_to_mel(max_hz, scale);
    std::vector<double> edges(size_t(n_mels + 2));
    for (size_t i = 0; i < edges.size(); ++i) {
        // np.linspace: start + i * step, the last point exactly stop
        const double step = (mel_max - mel_min) / double(n_mels + 1);
        edges[i] = mel_to_hertz(i + 1 == edges.size() ? mel_max : mel_min + double(i) * step, scale);
    }
    // FFT bin frequencies: np.linspace(0, sample_rate // 2, n_freq)
    const double nyquist = std::floor(sample_rate / 2.0);
    std::vector<double> bins(static_cast<size_t>(n_freq));
    for (int64_t f = 0; f < n_freq; ++f) {
        bins[size_t(f)] = f + 1 == n_freq ? nyquist : double(f) * (nyquist / double(n_freq - 1));
    }

    std::vector<float> fb(size_t(n_freq * n_mels));
    for (int64_t m = 0; m < n_mels; ++m) {
        const double left = edges[size_t(m)], center = edges[size_t(m + 1)], right = edges[size_t(m + 2)];
        // computed in float64, cast to float32, then normalized: as transformers with dtype=np.float32
        const double enorm = norm == MelNorm::Slaney ? 2.0 / (right - left) : 1.0;
        for (int64_t f = 0; f < n_freq; ++f) {
            const double down = (bins[size_t(f)] - left) / (center - left);  // -slopes[m] / diff[m]
            const double up   = (right - bins[size_t(f)]) / (right - center); //  slopes[m+2] / diff[m+1]
            const float  tri  = float(std::max(0.0, std::min(down, up)));
            fb[size_t(m * n_freq + f)] = norm == MelNorm::Slaney ? float(double(tri) * enorm) : tri;
        }
    }
    return fb;
}

} // namespace vwedjat::layers
