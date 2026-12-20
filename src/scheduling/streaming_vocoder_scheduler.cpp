#include <vwedjat/schedulers.hpp>

#include <algorithm>

namespace vwedjat {

int64_t StreamingVocoderScheduler::chunk_of(const Request & r) const {
    return r.n_past == 0 && params().first_chunk > 0 ? params().first_chunk : params().chunk;
}

bool StreamingVocoderScheduler::is_ready(const Request & r) const {
    return r.n_pending >= chunk_of(r) || (r.input_closed && r.n_pending > 0);
}

int64_t StreamingVocoderScheduler::step_units(const Request & r) const {
    return std::min(chunk_of(r), r.n_pending);
}

bool StreamingVocoderScheduler::before(const Request & a, const Request & b) const {
    if ((a.n_past == 0) != (b.n_past == 0)) return a.n_past == 0; // no audio out yet
    return a.last_step < b.last_step;
}

} // namespace vwedjat
