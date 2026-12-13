// Flow matching: speech tokens -> mel frames (DiT estimator, ODE solver steps).

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <stdexcept>

namespace vwedjat::cosyvoice_3_tts_streaming {

Flow::Flow(const Params & p) : p_(p) {}

std::vector<float> Flow::forward(int slot, const std::vector<int32_t> & tokens) {
    (void) slot;
    (void) tokens;
    // TODO: token embedding + upsampling, estimator over N solver steps, keep the causal tail per slot
    throw std::logic_error("cosyvoice-3-tts-streaming: Flow::forward not implemented");
}

void Flow::reset_slot(int slot) {
    (void) slot;
    // TODO
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
