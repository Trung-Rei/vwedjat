#pragma once

// Attention keys and values that outlive a graph: fixed device memory, a row per scheduler slot.
//
// A runner that needs them owns a subclass, which says what the model caches:
//
//     class MyDecoderKVCachePool : public KVCachePool {
//     public:
//         enum Group { kSelf, kCross };
//         MyDecoderKVCachePool(const Params & p, ggml_backend_dev_t device, int max_slots);
//     };
//
// Building a graph (once per shape):
//
//     KVReadRows  past = pool.read_rows(ctx, kSelf, n_batch, pool.capacity(kSelf));
//     KVWriteRows next = pool.write_rows(ctx, kSelf, n_batch, n_tokens);
//     for each layer: KVPair now = pool.write(ctx, next, layer, {k, v});  // expand both into the graph
//                     KVPair all = pool.read(ctx, past, now);             // or of pool.state(kSelf, layer)
//
// Running it (every step):
//
//     pool.set_rows(past, slots);
//     pool.set_rows(next, slots);
//     gr.compute(gf);
//     for each slot: pool.commit(kSelf, slot, n_tokens);
//
// The scheduler owns the slots: call reset() when SlotRequests::is_new() says that a slot has
// a new request. Masks, positions and attention are the model's. One thread, as GraphRunner.

#include <ggml-backend.h>
#include <ggml.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vwedjat {

enum class KVHistory {
    Append,        // grows by each write, never past the capacity: self-attention
    Static,        // written once per request: cross-attention
    SlidingWindow, // a ring: a write goes over the oldest block
};

// A slot's memory, innermost dimension first. A model picks what its products read, so that
// a cache is used as it lies.
enum class KVLayout {
    DimFirst,      // [head_dim, capacity, n_heads]
    PositionFirst, // [capacity, head_dim, n_heads]
};

struct KVGroupConfig {
    std::string name;                 // for messages
    KVHistory   history  = KVHistory::Append;
    int64_t     n_layers = 0;
    int64_t     n_heads  = 0;         // K/V heads
    int64_t     head_dim = 0;
    int64_t     capacity = 0;         // positions per slot
    // Positions that a write stores side by side; writes and the capacity are multiples of it.
    // A chunk of a ring, or the capacity of a group written whole, takes fewer rows than 1.
    int64_t     block    = 1;
    ggml_type   type     = GGML_TYPE_F32; // or F16, BF16 where the device can; graphs read and write F32
    KVLayout    k_layout = KVLayout::DimFirst;
    KVLayout    v_layout = KVLayout::DimFirst;
};

struct KVPair {
    ggml_tensor * k = nullptr, * v = nullptr;
};

// Inputs of a graph: which rows of a group each batch item reads or writes, the same for
// every layer. k and v can be one tensor.
struct KVReadRows {
    int           group       = 0;
    int64_t       n_batch     = 0;
    int64_t       n_positions = 0;    // physical positions 0 .. n_positions - 1 of each slot
    ggml_tensor * k = nullptr, * v = nullptr;
};
struct KVWriteRows {
    int           group       = 0;
    int64_t       n_batch     = 0;
    int64_t       n_positions = 0;
    ggml_tensor * k = nullptr, * v = nullptr;
};

class KVCachePool {
public:
    KVCachePool(const KVCachePool &) = delete;
    KVCachePool & operator=(const KVCachePool &) = delete;

    int     max_slots() const { return max_slots_; }
    size_t  bytes() const;                  // device memory of the pool, padding slots included
    size_t  slot_bytes() const;             // K and V of one slot, all groups
    int64_t capacity(int group) const { return at(group).config.capacity; }

    // A new request has the slot: every group is empty, and zero, so that not even a NaN
    // of the previous request can get past a mask.
    void reset(int slot);

    int64_t length(int group, int slot) const; // positions held, at most the capacity
    int64_t next(int group, int slot) const;   // physical position of the next write; in a full ring, the oldest

    // --- Building a graph ---

    // Inputs for n_batch items. Reading the whole capacity takes a row per item; reading
    // less takes one per head (DimFirst) or per head and dimension (PositionFirst).
    KVReadRows  read_rows(ggml_context * ctx, int group, int64_t n_batch, int64_t n_positions) const;
    KVWriteRows write_rows(ggml_context * ctx, int group, int64_t n_batch, int64_t n_positions) const;

    // The cache of a layer, all slots.
    KVPair state(int group, int layer) const;

    // The items' caches out of `state`, in the group's layout:
    // [head_dim, n_positions, n_heads, n_batch] or [n_positions, head_dim, n_heads, n_batch].
    // Take write()'s result as `state` to read what the same graph writes.
    KVPair read(ggml_context * ctx, const KVReadRows & rows, KVPair state) const;

    // Stores k and v and returns the caches after it. Their elements in memory order are
    // DimFirst      [head_dim, block, n_heads, n_positions / block, n_batch],
    // PositionFirst [block, head_dim, n_heads, n_positions / block, n_batch]:
    // with a block of 1, a projection's [head_dim, n_heads, positions, batch] as it is.
    // Nothing reads the result of the last write: expand it into the graph.
    KVPair write(ggml_context * ctx, const KVWriteRows & rows, int layer, KVPair kv) const;

    // --- Running it ---

    // Fills the inputs of an allocated graph for these slots, each at most once. The batch's
    // items past them read the first padding slot, and write a block each of the padding slots:
    // ggml_set_rows leaves rows that overlap undefined. Changes no slot: a step that fails
    // leaves the lengths as they were, and the same step can run again.
    void set_rows(const KVReadRows & rows, const std::vector<int> & slots) const;
    void set_rows(const KVWriteRows & rows, const std::vector<int> & slots) const;

    // The step that wrote n positions of this slot succeeded. Once per step, not per layer.
    // n can be less than the graph wrote (a padded batch), but not more. Append and
    // SlidingWindow take whole blocks, so that the next write starts on one: with a block of 1,
    // any n that fits; the last tokens of a longer block cannot be left out. Static takes any
    // n up to the capacity: nothing follows.
    void commit(int group, int slot, int64_t n);

protected:
    // name: the model and stage, for messages. padding_slots: more slots, for the items that
    // fill a batch up to the shape of its graph: enough for a write of each, a slot has
    // capacity / block blocks.
    KVCachePool(std::string name, ggml_backend_dev_t device, int max_slots, int padding_slots, std::vector<KVGroupConfig> groups);
    ~KVCachePool() = default; // not virtual: a runner owns the subclass

    // reset(), with the next write of a ring at physical position `position`.
    void reset_at(int group, int slot, int64_t position);

private:
    struct SlotState {
        int64_t length = 0;
        int64_t next   = 0;
    };
    struct Group {
        KVGroupConfig          config;
        std::vector<KVPair>    layers;
        std::vector<SlotState> slots;
    };
    struct FreeContext { void operator()(ggml_context * ctx) const { ggml_free(ctx); } };
    struct FreeBuffer { void operator()(ggml_backend_buffer_t buf) const { ggml_backend_buffer_free(buf); } };

    const Group &     at(int group) const;
    const SlotState & at(int group, int slot) const;
    [[noreturn]] void refuse(const std::string & what) const; // std::logic_error
    void              check_slot(int slot) const;
    void              check_batch(const std::vector<int> & slots, int64_t n_batch) const;
    void              check_write(const Group & g, int slot, int64_t n) const;
    int64_t           n_slots() const { return int64_t(max_slots_) + padding_slots_; }

    std::string                                          name_;
    int                                                  max_slots_ = 0;
    int                                                  padding_slots_ = 0;
    std::vector<Group>                                   groups_;
    std::unique_ptr<ggml_context, FreeContext>           ctx_;
    std::unique_ptr<ggml_backend_buffer, FreeBuffer>     buf_;
};

} // namespace vwedjat
