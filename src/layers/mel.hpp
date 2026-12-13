// Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.
// SPDX-License-Identifier: Apache-2.0
//
// Modified for vwedjat.
//
// Mel filterbank, computed rather than read from a checkpoint (safetensors checkpoints
// do not store it). Same arguments and values as transformers.audio_utils.mel_filter_bank.

#pragma once

#include <cstdint>
#include <vector>

namespace vwedjat::layers {

enum class MelScale { Htk, Kaldi, Slaney };
enum class MelNorm  { None, Slaney }; // Slaney: divide each filter by its band width (area normalization)

double hertz_to_mel(double hz, MelScale scale);
double mel_to_hertz(double mel, MelScale scale);

// Triangular filters, float32 as transformers returns them with dtype=np.float32 (with
// norm=Slaney and scale=Slaney that is bit-exact with librosa.filters.mel). Layout:
// n_mels rows of n_freq values, i.e. ggml shape {n_freq, n_mels}; transformers'
// (n_freq, n_mels) matrix transposed. n_freq = n_fft / 2 + 1.
std::vector<float> mel_filter_bank(int64_t n_freq, int64_t n_mels, double min_hz, double max_hz, double sample_rate,
                                   MelNorm norm, MelScale scale);

} // namespace vwedjat::layers
