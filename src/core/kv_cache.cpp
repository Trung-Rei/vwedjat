#include "core/kv_cache.hpp"

#include <ggml-alloc.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vwedjat {

namespace {

// rows of a slot's tensor: a head's, or those of one dimension of a head
int64_t head_rows(const KVGroupConfig & c, KVLayout layout) {
    return layout == KVLayout::DimFirst ? c.n_heads : c.n_heads * c.head_dim;
}

// elements of n positions of such a row
int64_t row_size(const KVGroupConfig & c, KVLayout layout, int64_t n) {
    return layout == KVLayout::DimFirst ? c.head_dim * n : n;
}

int64_t slot_size(const KVGroupConfig & c) { return c.head_dim * c.capacity * c.n_heads; }

ggml_tensor * new_rows(ggml_context * ctx, int64_t n) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_set_input(t);
    return t;
}

void set(ggml_tensor * t, const std::vector<int32_t> & data) {
    if (ggml_nelements(t) != int64_t(data.size())) throw std::logic_error("KVCachePool: the rows of another graph");
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

} // namespace

KVCachePool::KVCachePool(std::string name, ggml_backend_dev_t device, int max_slots, int padding_slots, std::vector<KVGroupConfig> groups)
    : name_(std::move(name)), max_slots_(max_slots), padding_slots_(padding_slots) {
    if (max_slots < 1 || padding_slots < 0 || groups.empty()) {
        refuse(std::to_string(max_slots) + " slots and " + std::to_string(padding_slots) + " for padding, of " + std::to_string(groups.size()) +
               " groups");
    }
    size_t n_tensors = 0;
    for (const KVGroupConfig & c : groups) {
        if (c.n_layers < 1 || c.n_heads < 1 || c.head_dim < 1 || c.capacity < 1 || c.block < 1 || c.capacity % c.block != 0) {
            refuse(c.name + ": " + std::to_string(c.n_layers) + " layers of " + std::to_string(c.n_heads) + " heads of " +
                   std::to_string(c.head_dim) + ", " + std::to_string(c.capacity) + " positions in blocks of " + std::to_string(c.block));
        }
        if (c.type != GGML_TYPE_F32 && c.type != GGML_TYPE_F16 && c.type != GGML_TYPE_BF16) {
            refuse(c.name + ": a cache of " + ggml_type_name(c.type));
        }
        const int64_t rows = std::max(head_rows(c, c.k_layout), head_rows(c, c.v_layout)) * (c.capacity / c.block) * n_slots();
        if (rows > std::numeric_limits<int32_t>::max()) refuse(c.name + ": " + std::to_string(rows) + " rows, a graph addresses 2^31 - 1");
        n_tensors += 2 * size_t(c.n_layers);
    }

    ctx_.reset(ggml_init({ggml_tensor_overhead() * n_tensors, nullptr, /*no_alloc =*/ true}));
    if (!ctx_) throw std::runtime_error(name_ + ": cannot create a ggml context for the KV cache");
    for (KVGroupConfig & c : groups) {
        const auto tensor = [&](KVLayout layout) {
            const bool dim_first = layout == KVLayout::DimFirst;
            return ggml_new_tensor_4d(ctx_.get(), c.type, dim_first ? c.head_dim : c.capacity, dim_first ? c.capacity : c.head_dim,
                                      c.n_heads, n_slots());
        };
        Group g;
        for (int64_t l = 0; l < c.n_layers; ++l) {
            KVPair layer;
            layer.k = tensor(c.k_layout);
            layer.v = tensor(c.v_layout);
            g.layers.push_back(layer);
        }
        g.slots.resize(size_t(max_slots));
        g.config = std::move(c);
        groups_.push_back(std::move(g));
    }

    // The memory is the device's, so an operation it lacks cannot fall back to the CPU.
    for (size_t i = 0; i < groups_.size(); ++i) {
        const KVGroupConfig & c = groups_[i].config;
        const std::unique_ptr<ggml_context, FreeContext> probe(ggml_init({ggml_tensor_overhead() * 32, nullptr, /*no_alloc =*/ true}));
        if (!probe) throw std::runtime_error(name_ + ": cannot create a ggml context for the KV cache");
        ggml_context * ctx = probe.get();
        const KVPair past = read(ctx, read_rows(ctx, int(i), 1, c.capacity), state(int(i), 0));
        KVPair kv;
        for (ggml_tensor ** t : {&kv.k, &kv.v}) *t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.head_dim * c.block * c.n_heads);
        const KVPair now = write(ctx, write_rows(ctx, int(i), 1, c.block), 0, kv);
        for (const ggml_tensor * op : {past.k->src[0], past.v->src[0], now.k, now.v}) { // a read is a reshape of its GET_ROWS
            if (!ggml_backend_dev_supports_op(device, op)) {
                throw std::runtime_error(name_ + ": " + ggml_backend_dev_name(device) + " has no " + ggml_op_name(op->op) + " for the " +
                                         ggml_type_name(c.type) + " cache of " + c.name);
            }
        }
    }

    buf_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), ggml_backend_dev_buffer_type(device)));
    if (!buf_) {
        throw std::runtime_error(name_ + ": cannot allocate a KV cache of " + std::to_string(n_slots()) + " slots of " +
                                 std::to_string(slot_bytes()) + " bytes on " + ggml_backend_dev_name(device) + "; lower max_slots");
    }
    ggml_backend_buffer_clear(buf_.get(), 0);
}

void KVCachePool::refuse(const std::string & what) const { throw std::logic_error(name_ + ": KV cache: " + what); }

const KVCachePool::Group & KVCachePool::at(int group) const {
    if (group < 0 || size_t(group) >= groups_.size()) refuse("group " + std::to_string(group) + " of " + std::to_string(groups_.size()));
    return groups_[size_t(group)];
}

void KVCachePool::check_slot(int slot) const {
    if (slot < 0 || slot >= max_slots_) refuse("slot " + std::to_string(slot) + " outside its " + std::to_string(max_slots_) + " slots");
}

const KVCachePool::SlotState & KVCachePool::at(int group, int slot) const {
    const Group & g = at(group);
    check_slot(slot);
    return g.slots[size_t(slot)];
}

size_t KVCachePool::bytes() const { return ggml_backend_buffer_get_size(buf_.get()); }

size_t KVCachePool::slot_bytes() const {
    size_t n = 0;
    for (const Group & g : groups_) n += 2 * size_t(g.config.n_layers) * ggml_row_size(g.config.type, slot_size(g.config));
    return n;
}

int64_t KVCachePool::length(int group, int slot) const { return at(group, slot).length; }
int64_t KVCachePool::next(int group, int slot) const { return at(group, slot).next; }

void KVCachePool::reset(int slot) {
    check_slot(slot);
    for (Group & g : groups_) {
        for (const KVPair & layer : g.layers) {
            for (ggml_tensor * t : {layer.k, layer.v}) ggml_backend_tensor_memset(t, 0, size_t(slot) * t->nb[3], t->nb[3]);
        }
        g.slots[size_t(slot)] = SlotState{};
    }
}

void KVCachePool::reset_at(int group, int slot, int64_t position) {
    const KVGroupConfig & c = at(group).config;
    if (c.history != KVHistory::SlidingWindow || position < 0 || position >= c.capacity || position % c.block != 0) {
        refuse(c.name + ": a ring from position " + std::to_string(position) + " of " + std::to_string(c.capacity) + " in blocks of " +
               std::to_string(c.block));
    }
    reset(slot);
    groups_[size_t(group)].slots[size_t(slot)].next = position;
}

KVReadRows KVCachePool::read_rows(ggml_context * ctx, int group, int64_t n_batch, int64_t n_positions) const {
    const KVGroupConfig & c = at(group).config;
    if (n_batch < 1 || n_positions < 1 || n_positions > c.capacity) {
        refuse(c.name + ": a read of " + std::to_string(n_positions) + " positions of " + std::to_string(c.capacity) + " for " +
               std::to_string(n_batch) + " items");
    }
    KVReadRows rows{group, n_batch, n_positions, nullptr, nullptr};
    if (n_positions == c.capacity) {
        rows.k = rows.v = new_rows(ctx, n_batch); // a slot is a row
        return rows;
    }
    rows.k = new_rows(ctx, n_batch * head_rows(c, c.k_layout));
    rows.v = c.v_layout == c.k_layout ? rows.k : new_rows(ctx, n_batch * head_rows(c, c.v_layout));
    return rows;
}

KVWriteRows KVCachePool::write_rows(ggml_context * ctx, int group, int64_t n_batch, int64_t n_positions) const {
    const KVGroupConfig & c = at(group).config;
    if (n_batch < 1 || n_positions < 1 || n_positions > c.capacity || n_positions % c.block != 0) {
        refuse(c.name + ": a write of " + std::to_string(n_positions) + " positions to " + std::to_string(c.capacity) + " in blocks of " +
               std::to_string(c.block) + " for " + std::to_string(n_batch) + " items");
    }
    KVWriteRows rows{group, n_batch, n_positions, nullptr, nullptr};
    const int64_t blocks = n_positions / c.block * n_batch;
    rows.k = new_rows(ctx, blocks * head_rows(c, c.k_layout));
    rows.v = c.v_layout == c.k_layout ? rows.k : new_rows(ctx, blocks * head_rows(c, c.v_layout));
    return rows;
}

KVPair KVCachePool::state(int group, int layer) const {
    const Group & g = at(group);
    if (layer < 0 || size_t(layer) >= g.layers.size()) {
        refuse(g.config.name + ": layer " + std::to_string(layer) + " of " + std::to_string(g.layers.size()));
    }
    return g.layers[size_t(layer)];
}

KVPair KVCachePool::read(ggml_context * ctx, const KVReadRows & rows, KVPair state) const {
    const KVGroupConfig & c = at(rows.group).config;
    const int64_t n = rows.n_positions;
    const auto one = [&](ggml_tensor * t, ggml_tensor * ids, KVLayout layout) {
        const int64_t per_slot = head_rows(c, layout);
        ggml_tensor * table = n == c.capacity ? ggml_reshape_2d(ctx, t, slot_size(c), n_slots())
                                              : ggml_view_2d(ctx, t, row_size(c, layout, n), per_slot * n_slots(),
                                                             ggml_row_size(c.type, row_size(c, layout, c.capacity)), 0);
        const bool dim_first = layout == KVLayout::DimFirst;
        return ggml_reshape_4d(ctx, ggml_get_rows(ctx, table, ids), dim_first ? c.head_dim : n, dim_first ? n : c.head_dim, c.n_heads,
                               rows.n_batch);
    };
    KVPair out;
    out.k = one(state.k, rows.k, c.k_layout);
    out.v = one(state.v, rows.v, c.v_layout);
    return out;
}

KVPair KVCachePool::write(ggml_context * ctx, const KVWriteRows & rows, int layer, KVPair kv) const {
    const KVGroupConfig & c = at(rows.group).config;
    const KVPair to = state(rows.group, layer);
    const auto one = [&](ggml_tensor * t, ggml_tensor * from, ggml_tensor * ids, KVLayout layout) {
        const int64_t row = row_size(c, layout, c.block);
        if (ggml_nelements(from) != row * ids->ne[0]) {
            refuse(c.name + ": " + std::to_string(ggml_nelements(from)) + " elements for a write of " + std::to_string(row * ids->ne[0]));
        }
        ggml_tensor * table = ggml_reshape_2d(ctx, t, row, slot_size(c) * n_slots() / row);
        return ggml_set_rows(ctx, table, ggml_reshape_2d(ctx, from, row, ids->ne[0]), ids);
    };
    KVPair out;
    out.k = one(to.k, kv.k, rows.k, c.k_layout);
    out.v = one(to.v, kv.v, rows.v, c.v_layout);
    return out;
}

void KVCachePool::check_batch(const std::vector<int> & slots, int64_t n_batch) const {
    if (slots.empty() || int64_t(slots.size()) > n_batch || (int64_t(slots.size()) < n_batch && padding_slots_ == 0)) {
        refuse(std::to_string(slots.size()) + " slots for a graph of " + std::to_string(n_batch) + " items" +
               (padding_slots_ > 0 ? "" : ", and no padding slot"));
    }
    std::vector<bool> taken(size_t(max_slots_), false);
    for (const int slot : slots) {
        check_slot(slot);
        if (taken[size_t(slot)]) refuse("slot " + std::to_string(slot) + " is in the batch twice");
        taken[size_t(slot)] = true;
    }
}

// n positions from the slot's next one are free (or, in a ring, to go over)
void KVCachePool::check_write(const Group & g, int slot, int64_t n) const {
    const KVGroupConfig & c = g.config;
    const SlotState & st = g.slots[size_t(slot)];
    bool ok = n >= 1 && n <= c.capacity;
    switch (c.history) {
        case KVHistory::Append:        ok = ok && st.length + n <= c.capacity && n % c.block == 0; break;
        case KVHistory::Static:        ok = ok && st.length == 0; break;
        case KVHistory::SlidingWindow: ok = ok && n % c.block == 0; break;
    }
    if (!ok) {
        refuse(c.name + ": slot " + std::to_string(slot) + " holds " + std::to_string(st.length) + " of " + std::to_string(c.capacity) +
               " positions in blocks of " + std::to_string(c.block) + " and cannot take " + std::to_string(n) + " more" +
               (c.history == KVHistory::Static ? ": it is written once" : ""));
    }
}

void KVCachePool::set_rows(const KVReadRows & rows, const std::vector<int> & slots) const {
    const KVGroupConfig & c = at(rows.group).config;
    check_batch(slots, rows.n_batch);
    const auto fill = [&](ggml_tensor * t, int64_t per_slot) {
        std::vector<int32_t> ids(size_t(rows.n_batch * per_slot));
        int32_t * id = ids.data();
        for (int64_t b = 0; b < rows.n_batch; ++b) {
            const int64_t slot = b < int64_t(slots.size()) ? slots[size_t(b)] : max_slots_;
            for (int64_t r = 0; r < per_slot; ++r) *id++ = int32_t(slot * per_slot + r);
        }
        set(t, ids);
    };
    const bool whole = rows.n_positions == c.capacity;
    fill(rows.k, whole ? 1 : head_rows(c, c.k_layout));
    if (rows.v != rows.k) fill(rows.v, head_rows(c, c.v_layout));
}

void KVCachePool::set_rows(const KVWriteRows & rows, const std::vector<int> & slots) const {
    const Group & g = at(rows.group);
    const KVGroupConfig & c = g.config;
    check_batch(slots, rows.n_batch);
    for (const int slot : slots) check_write(g, slot, rows.n_positions);
    const int64_t blocks = c.capacity / c.block, n_blocks = rows.n_positions / c.block, n_real = int64_t(slots.size());
    if ((rows.n_batch - n_real) * n_blocks > padding_slots_ * blocks) {
        refuse(c.name + ": " + std::to_string(rows.n_batch - n_real) + " padding items write " + std::to_string(n_blocks) +
               " blocks each, the padding slots have " + std::to_string(padding_slots_ * blocks));
    }
    const auto fill = [&](ggml_tensor * t, int64_t per_slot) {
        std::vector<int32_t> ids(size_t(rows.n_batch * n_blocks * per_slot));
        int32_t * id = ids.data();
        for (int64_t b = 0; b < rows.n_batch; ++b) {
            const bool    real = b < n_real;
            // the padding slots are one run of blocks, each written by one item
            const int64_t first = real ? g.slots[size_t(slots[size_t(b)])].next / c.block : (b - n_real) * n_blocks;
            for (int64_t i = 0; i < n_blocks; ++i) {
                const int64_t slot  = real ? slots[size_t(b)] : max_slots_ + (first + i) / blocks;
                const int64_t block = (first + i) % blocks; // only a ring gets past its slot's end
                const int64_t at = slot * per_slot * blocks + block;
                for (int64_t r = 0; r < per_slot; ++r) id[r] = int32_t(at + r * blocks);
                id += per_slot;
            }
        }
        set(t, ids);
    };
    fill(rows.k, head_rows(c, c.k_layout));
    if (rows.v != rows.k) fill(rows.v, head_rows(c, c.v_layout));
}

void KVCachePool::commit(int group, int slot, int64_t n) {
    const KVGroupConfig & c = at(group).config;
    check_slot(slot);
    check_write(groups_[size_t(group)], slot, n);
    SlotState & st = groups_[size_t(group)].slots[size_t(slot)];
    st.length = std::min(st.length + n, c.capacity);
    st.next   = c.history == KVHistory::SlidingWindow ? (st.next + n) % c.capacity : st.length;
}

} // namespace vwedjat
