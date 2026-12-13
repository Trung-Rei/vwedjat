// Text frontend: normalization (numbers, symbols, per language) + tokenizer.

#include "models/fun_cosyvoice3_tts_streaming/fun_cosyvoice3_tts_streaming.hpp"

#include <stdexcept>

namespace vwedjat::fun_cosyvoice3_tts_streaming {

Frontend::Frontend(const Params & p) : p_(p) {}

std::vector<int32_t> Frontend::tokenize(const std::string & text) const {
    (void) text;
    // TODO: normalize, then tokenize with the LLM's text vocab
    throw std::logic_error("fun-cosyvoice3-tts-streaming: Frontend::tokenize not implemented");
}

} // namespace vwedjat::fun_cosyvoice3_tts_streaming
