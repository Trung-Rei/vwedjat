#include <vwedjat/schedulers.hpp>

#include <algorithm>

namespace vwedjat {

Clock::duration StreamingSimpleScheduler::select(const std::vector<const Request *> & candidates, Clock::time_point now,
                                                 ScheduleBatch & out) {
    std::vector<const Request *> ready;
    for (const Request * r : candidates) {
        if (is_ready(*r)) ready.push_back(r);
    }
    if (ready.empty()) return {};
    std::stable_sort(ready.begin(), ready.end(), [this](const Request * a, const Request * b) { return before(*a, *b); });
    const Clock::duration wait = hold(ready, now);
    if (wait > Clock::duration::zero()) return wait;

    int64_t budget = params().max_batch_units;
    for (const Request * r : ready) {
        if (int(out.items.size()) >= params().max_batch_seqs) break;
        if (r->phase == Phase::Decode) { // end-of-stream flush: takes no input
            if (!joins(out, *r, 1)) continue;
            out.items.push_back({r->id, r->slot, Phase::Decode, r->n_past, 1});
            continue;
        }
        const int64_t n = step_units(*r);
        if (!joins(out, *r, n)) continue;
        if (n > budget && !out.empty()) break;
        out.items.push_back({r->id, r->slot, Phase::Prefill, r->n_past, n});
        budget -= n;
    }
    return {};
}

} // namespace vwedjat
