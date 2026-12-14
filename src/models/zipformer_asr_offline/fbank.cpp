// Copyright    2022-2023  Xiaomi Corp.        (authors: Daniel Povey, Zengwei Yao, Wei Kang, Fangjun Kuang)
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Kaldi filterbank, as kaldi-native-fbank / kaldifeat compute it for icefall's
// decoding: snip_edges = false, remove DC, pre-emphasis, povey window,
// power spectrum, triangular bins on Kaldi's mel scale, log.

#include "models/zipformer_asr_offline/zipformer_asr_offline.hpp"

#include <cfloat>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace vwedjat::zipformer_asr_offline {

namespace {

constexpr double kPi = 3.14159265358979323846;

float mel_scale(float hz) { return 1127.0f * std::log(1.0f + hz / 700.0f); }

// in-place radix-2 FFT; tw[k] = exp(-2 pi i k / n), k < n / 2
void fft(std::vector<std::complex<double>> & a, const std::vector<std::complex<double>> & tw) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const size_t step = n / len;
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < len / 2; ++k) {
                const std::complex<double> u = a[i + k], v = a[i + k + len / 2] * tw[k * step];
                a[i + k]           = u + v;
                a[i + k + len / 2] = u - v;
            }
        }
    }
}

} // namespace

Fbank::Fbank(const Params & p) : p_(p) {
    const int len = int(p.frame_length());
    n_fft_ = 1;
    while (n_fft_ < len) n_fft_ <<= 1; // round_to_power_of_two

    twiddle_.resize(size_t(n_fft_ / 2));
    for (int k = 0; k < n_fft_ / 2; ++k) {
        const double ang = -2.0 * kPi * double(k) / double(n_fft_);
        twiddle_[size_t(k)] = {std::cos(ang), std::sin(ang)};
    }

    window_.resize(size_t(len));
    for (int i = 0; i < len; ++i) {
        window_[size_t(i)] = float(std::pow(0.5 - 0.5 * std::cos(2.0 * kPi * i / (len - 1)), 0.85));
    }

    // Kaldi MelBanks: the fft bins 0 .. n_fft / 2 - 1 (not the Nyquist bin)
    const int   bins    = n_fft_ / 2;
    const float nyquist = 0.5f * float(p.sample_rate);
    const float high    = p.high_freq > 0.0f ? p.high_freq : nyquist + p.high_freq;
    if (p.low_freq < 0.0f || high <= p.low_freq || high > nyquist) {
        throw std::runtime_error("zipformer-asr-offline: fbank low_freq " + std::to_string(p.low_freq) + " / high_freq " +
                                 std::to_string(p.high_freq) + " outside 0 .. " + std::to_string(nyquist) + " Hz");
    }
    const float bin_hz = float(p.sample_rate) / float(n_fft_);
    const float mel_lo = mel_scale(p.low_freq), mel_hi = mel_scale(high);
    const float delta  = (mel_hi - mel_lo) / float(p.n_mels + 1);
    banks_.assign(size_t(p.n_mels) * size_t(bins), 0.0f);
    bank_range_.assign(size_t(p.n_mels), {0, 0});
    for (uint32_t m = 0; m < p.n_mels; ++m) {
        const float left = mel_lo + float(m) * delta, center = left + delta, right = center + delta;
        auto & [lo, hi] = bank_range_[m];
        for (int k = 0; k < bins; ++k) {
            const float mel = mel_scale(bin_hz * float(k));
            if (mel > left && mel < right) {
                banks_[size_t(m) * size_t(bins) + size_t(k)] =
                    mel <= center ? (mel - left) / (center - left) : (right - mel) / (right - center);
                if (hi == 0) lo = k;
                hi = k + 1;
            }
        }
    }
}

std::vector<float> Fbank::frame_dft() const {
    const int64_t len = p_.frame_length(), bins = n_fft_ / 2;
    std::vector<float> out(size_t(2 * bins * len));
    std::vector<double> r(static_cast<size_t>(len)), q(static_cast<size_t>(len));
    for (int64_t k = 0; k < bins; ++k) {
        for (int part = 0; part < 2; ++part) {
            // bin k as a weighting of the windowed frame: cos, then -sin
            for (int64_t i = 0; i < len; ++i) {
                const double a = 2.0 * kPi * double(k * i) / double(n_fft_);
                r[size_t(i)] = (part == 0 ? std::cos(a) : -std::sin(a)) * double(window_[size_t(i)]);
            }
            // pre-emphasis y[i] = x[i] - p x[i - 1], y[0] = (1 - p) x[0]: the weight of x[j]
            const double pe = p_.preemph;
            for (int64_t j = 0; j < len; ++j) {
                q[size_t(j)] = r[size_t(j)] * (j == 0 ? 1.0 - pe : 1.0) - (j + 1 < len ? pe * r[size_t(j + 1)] : 0.0);
            }
            // DC removal x - mean(x): every weight loses the mean of the weights
            double sum = 0.0;
            for (double v : q) sum += v;
            const double mean = p_.remove_dc_offset ? sum / double(len) : 0.0;
            for (int64_t i = 0; i < len; ++i) out[size_t((2 * k + part) * len + i)] = float(q[size_t(i)] - mean);
        }
    }
    return out;
}

int64_t Fbank::first_sample(int64_t frame) const {
    const int64_t shift = p_.frame_shift(), len = p_.frame_length();
    return frame * shift + shift / 2 - len / 2;
}

int64_t Fbank::frames_ready(int64_t n_samples, bool ended) const {
    const int64_t shift = p_.frame_shift(), len = p_.frame_length();
    int64_t n = (n_samples + shift / 2) / shift;
    if (ended) return n;
    while (n > 0 && first_sample(n - 1) + len > n_samples) --n; // windows inside the samples so far
    return n;
}

void Fbank::compute(const std::vector<float> & audio, int64_t audio_base, int64_t n_total, int64_t first, int64_t last,
                    std::vector<float> & out) const {
    const int64_t len = p_.frame_length();
    const int     bins = n_fft_ / 2;
    const int64_t n_have = audio_base + int64_t(audio.size());
    std::vector<double>               frame(static_cast<size_t>(len));
    std::vector<std::complex<double>> spec(static_cast<size_t>(n_fft_));
    std::vector<double>               power(static_cast<size_t>(bins));

    for (int64_t f = first; f < last; ++f) {
        const int64_t start = first_sample(f);
        for (int64_t i = 0; i < len; ++i) {
            int64_t s = start + i;
            if (s < 0) s = -s - 1; // reflect at the start
            if (n_total >= 0 && s >= n_total) s = 2 * n_total - 1 - s; // and at the end
            if (s < audio_base || s >= n_have) {
                throw std::logic_error("zipformer-asr-offline: fbank frame " + std::to_string(f) + " needs sample " +
                                       std::to_string(s) + ", have " + std::to_string(audio_base) + " .. " +
                                       std::to_string(n_have));
            }
            frame[size_t(i)] = audio[size_t(s - audio_base)];
        }
        if (p_.remove_dc_offset) {
            double mean = 0.0;
            for (double v : frame) mean += v;
            mean /= double(len);
            for (double & v : frame) v -= mean;
        }
        if (p_.preemph != 0.0f) {
            for (int64_t i = len - 1; i > 0; --i) frame[size_t(i)] -= p_.preemph * frame[size_t(i - 1)];
            frame[0] -= p_.preemph * frame[0];
        }
        for (int64_t i = 0; i < n_fft_; ++i) {
            spec[size_t(i)] = i < len ? frame[size_t(i)] * window_[size_t(i)] : 0.0;
        }
        fft(spec, twiddle_);
        for (int k = 0; k < bins; ++k) power[size_t(k)] = std::norm(spec[size_t(k)]);
        for (uint32_t m = 0; m < p_.n_mels; ++m) {
            const float * w = &banks_[size_t(m) * size_t(bins)];
            double e = 0.0;
            // the bins outside the triangle have weight 0: skipping them leaves the sum unchanged
            for (int k = bank_range_[m].first; k < bank_range_[m].second; ++k) e += w[k] * power[size_t(k)];
            out.push_back(std::log(std::max(float(e), FLT_EPSILON)));
        }
    }
}

} // namespace vwedjat::zipformer_asr_offline
