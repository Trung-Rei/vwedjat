#include <vwedjat/schedulers.hpp>

#include <algorithm>

namespace vwedjat {

bool SessionScheduler::is_ready(const Request & r) const {
    return r.phase == Phase::Decode || r.n_pending >= params().chunk || (r.input_closed && r.n_pending > 0);
}

int64_t SessionScheduler::step_units(const Request & r) const {
    return std::min(params().chunk, r.n_pending);
}

bool SessionScheduler::joins(const ScheduleBatch & batch, const Request & r, int64_t n) const {
    if (r.phase == Phase::Decode) return true;
    for (const BatchItem & item : batch.items) {
        if (item.phase == Phase::Prefill) return item.n_units == n; // different length: next step
    }
    return true;
}

} // namespace vwedjat
