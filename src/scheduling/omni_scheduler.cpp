#include <vwedjat/schedulers.hpp>

#include <algorithm>

namespace vwedjat {

int64_t OmniScheduler::prefill_units(const Request & r) const {
    return std::min(r.n_pending, params().prefill_chunk);
}

Clock::duration OmniScheduler::select(const std::vector<const Request *> & candidates, Clock::time_point,
                                      ScheduleBatch & out) {
    int64_t budget = params().max_batch_units;
    auto full = [&] { return budget <= 0 || int(out.items.size()) >= params().max_batch_size; };

    // 1. decode: one token each
    for (const Request * r : candidates) {
        if (full()) return {};
        if (r->phase == Phase::Decode) {
            out.items.push_back({r->id, r->slot, Phase::Decode, r->n_generated, 1});
            budget -= 1;
        }
    }

    // 2. prefill with what is left
    for (const Request * r : candidates) {
        if (full()) return {};
        if (r->phase == Phase::Prefill && r->n_pending > 0) {
            const int64_t n = std::min(prefill_units(*r), budget);
            out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, n});
            budget -= n;
        }
    }
    return {};
}

} // namespace vwedjat
