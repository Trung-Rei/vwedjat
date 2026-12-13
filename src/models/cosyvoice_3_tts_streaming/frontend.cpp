// Text frontend: normalization (numbers, symbols, per language) + tokenizer.

#include "models/cosyvoice_3_tts_streaming/cosyvoice_3_tts_streaming.hpp"

#include <stdexcept>

namespace vwedjat::cosyvoice_3_tts_streaming {

Frontend::Frontend(const Params & p) : p_(p) {}

std::vector<int32_t> Frontend::tokenize(const std::string & text) const {
    (void) text;
    // TODO: normalize, then tokenize with the LLM's text vocab
    throw std::logic_error("cosyvoice-3-tts-streaming: Frontend::tokenize not implemented");
}

} // namespace vwedjat::cosyvoice_3_tts_streaming
