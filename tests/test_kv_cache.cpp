// KVCachePool: what graphs read back is compared with a plain model of the cache, for the
// shapes of an encoder-decoder's decoder and of a streaming encoder, at small sizes.

#include <vwedjat/model.hpp>
#include <vwedjat/model_runner.hpp>

#include "core/backend.hpp"
#include "core/graph.hpp"
#include "core/kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vwedjat;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

// a contract broken by the caller, with `part` in its message
static bool refused(const std::function<void()> & f, const std::string & part) {
    try {
        f();
    } catch (const std::logic_error & e) {
        if (std::string(e.what()).find(part) != std::string::npos) return true;
        std::fprintf(stderr, "unexpected message: %s\n", e.what());
    }
    return false;
}

// Self-attention that grows, and cross-attention written once with more heads and another layout.
class DecoderPool : public KVCachePool {
public:
    enum Group { kSelf, kCross };
    static constexpr int kLayers = 2, kSelfHeads = 2, kCrossHeads = 4, kDim = 4, kText = 10, kSource = 6;

    DecoderPool(ggml_backend_dev_t device, int max_slots, ggml_type type = GGML_TYPE_F32)
        : KVCachePool("test decoder", device, max_slots, /*padding_slots =*/ 0, groups(type)) {}

private:
    static std::vector<KVGroupConfig> groups(ggml_type type) {
        KVGroupConfig self, cross;
        self.name     = "self-attention";
        self.history  = KVHistory::Append;
        self.n_layers = kLayers;
        self.n_heads  = kSelfHeads;
        self.head_dim = kDim;
        self.capacity = kText;
        self.type     = type;
        cross          = self;
        cross.name     = "cross-attention";
        cross.history  = KVHistory::Static;
        cross.n_heads  = kCrossHeads;
        cross.capacity = kSource;
        cross.block    = kSource; // written whole
        cross.v_layout = KVLayout::PositionFirst;
        return {self, cross};
    }
};

// A ring of chunks, as a streaming encoder with a limited left context keeps.
class RingPool : public KVCachePool {
public:
    static constexpr int kLayers = 2, kHeads = 2, kDim = 4, kBlock = 3, kBlocks = 4, kRing = kBlock * kBlocks;

    RingPool(ggml_backend_dev_t device, int max_slots, int padding_slots = 1)
        : KVCachePool("test encoder", device, max_slots, padding_slots, {group()}) {}
    void start(int slot, int64_t position) { reset_at(0, slot, position); }

private:
    static KVGroupConfig group() {
        KVGroupConfig c;
        c.name     = "ring";
        c.history  = KVHistory::SlidingWindow;
        c.n_layers = kLayers;
        c.n_heads  = kHeads;
        c.head_dim = kDim;
        c.capacity = kRing;
        c.block    = kBlock;
        c.v_layout = KVLayout::PositionFirst;
        return c;
    }
};

// The value of one element, different for every place and owner (owners of sequences longer
// than 16 are further apart), and exact in F16 for owners up to 3.
static float value(int owner, int layer, int64_t position, int64_t head, int64_t dim, bool v) {
    return float((((owner * 16 + position) * 2 + layer) * 4 + head) * 4 + dim) * (v ? -1.0f : 1.0f);
}

struct Shape {
    int64_t   heads, dim, capacity, block;
    int       layers;
    KVLayout  v_layout;
};
static const Shape kSelfShape  = {DecoderPool::kSelfHeads, DecoderPool::kDim, DecoderPool::kText, 1, DecoderPool::kLayers, KVLayout::DimFirst};
static const Shape kCrossShape = {DecoderPool::kCrossHeads, DecoderPool::kDim, DecoderPool::kSource, DecoderPool::kSource, DecoderPool::kLayers, KVLayout::PositionFirst};
static const Shape kRingShape  = {RingPool::kHeads, RingPool::kDim, RingPool::kRing, RingPool::kBlock, RingPool::kLayers, KVLayout::PositionFirst};

// A graph that writes n_write positions of every item and reads n_read, before or after the write.
struct StepGraph {
    int                      group = 0;
    Shape                    shape;
    int64_t                  n_batch = 0, n_write = 0, n_read = 0;
    ggml_cgraph *            gf = nullptr;
    KVReadRows               past;
    KVWriteRows              next;
    std::vector<KVPair>      in, out;
};

static StepGraph build(GraphRunner & gr, uint64_t key, const KVCachePool & pool, int group, const Shape & shape, int64_t n_batch,
                       int64_t n_write, int64_t n_read, bool read_after) {
    StepGraph g;
    g.group   = group;
    g.shape   = shape;
    g.n_batch = n_batch;
    g.n_write = n_write;
    g.n_read  = n_read;
    ggml_context * ctx = gr.begin(key, 256);
    g.past = pool.read_rows(ctx, group, n_batch, n_read);
    g.next = pool.write_rows(ctx, group, n_batch, n_write);
    std::vector<ggml_tensor *> outs, stores;
    for (int l = 0; l < shape.layers; ++l) {
        KVPair in;
        for (ggml_tensor ** t : {&in.k, &in.v}) {
            *t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, shape.heads * shape.dim * n_write * n_batch);
            ggml_set_input(*t);
        }
        const KVPair now = pool.write(ctx, g.next, l, in);
        KVPair out = pool.read(ctx, g.past, read_after ? now : pool.state(group, l));
        for (ggml_tensor ** t : {&out.k, &out.v}) {
            *t = ggml_cont(ctx, *t);
            ggml_set_output(*t);
            outs.push_back(*t);
        }
        stores.push_back(now.k);
        stores.push_back(now.v);
        g.in.push_back(in);
        g.out.push_back(out);
    }
    g.gf = gr.graph(outs[0]);
    for (ggml_tensor * t : outs) ggml_build_forward_expand(g.gf, t);
    for (ggml_tensor * t : stores) ggml_build_forward_expand(g.gf, t);
    gr.alloc(g.gf);
    return g;
}

struct Item {
    int     slot;
    int     owner;    // whose values are written
    int64_t position; // logical position of the first
};

using Cache = std::vector<std::vector<float>>; // [layer * 2 + (v)][n_batch, heads, n_read, dim], whatever the layout

// Computes the graph for these items and returns what it read, without a commit. The items
// past them, if any, are filled with NaN: they must not reach the others.
static Cache compute(GraphRunner & gr, const StepGraph & g, const KVCachePool & pool, const std::vector<Item> & items) {
    std::vector<int> slots;
    for (const Item & item : items) slots.push_back(item.slot);
    pool.set_rows(g.past, slots);
    pool.set_rows(g.next, slots);
    const Shape & s = g.shape;
    for (int l = 0; l < s.layers; ++l) {
        for (const bool v : {false, true}) {
            std::vector<float> data;
            const bool dim_first = !v || s.v_layout == KVLayout::DimFirst;
            for (int64_t b = 0; b < g.n_batch; ++b) {
                const bool real = b < int64_t(items.size());
                const auto put = [&](int64_t p, int64_t h, int64_t d) {
                    data.push_back(real ? value(items[size_t(b)].owner, l, items[size_t(b)].position + p, h, d, v) : NAN);
                };
                for (int64_t first = 0; first < g.n_write; first += s.block) {
                    for (int64_t h = 0; h < s.heads; ++h) {
                        if (dim_first) {
                            for (int64_t p = 0; p < s.block; ++p) for (int64_t d = 0; d < s.dim; ++d) put(first + p, h, d);
                        } else {
                            for (int64_t d = 0; d < s.dim; ++d) for (int64_t p = 0; p < s.block; ++p) put(first + p, h, d);
                        }
                    }
                }
            }
            ggml_tensor * t = v ? g.in[size_t(l)].v : g.in[size_t(l)].k;
            CHECK(ggml_nbytes(t) == data.size() * sizeof(float));
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        }
    }
    gr.compute(g.gf);

    Cache cache;
    for (int l = 0; l < s.layers; ++l) {
        for (const bool v : {false, true}) {
            const ggml_tensor * t = v ? g.out[size_t(l)].v : g.out[size_t(l)].k;
            const bool dim_first = !v || s.v_layout == KVLayout::DimFirst;
            CHECK(t->ne[0] == (dim_first ? s.dim : g.n_read) && t->ne[1] == (dim_first ? g.n_read : s.dim));
            CHECK(t->ne[2] == s.heads && t->ne[3] == g.n_batch);
            std::vector<float> raw(size_t(ggml_nelements(t))), data;
            ggml_backend_tensor_get(t, raw.data(), 0, ggml_nbytes(t));
            for (int64_t b = 0; b < g.n_batch; ++b) for (int64_t h = 0; h < s.heads; ++h) for (int64_t p = 0; p < g.n_read; ++p) for (int64_t d = 0; d < s.dim; ++d) {
                const int64_t inner = dim_first ? p * s.dim + d : d * g.n_read + p;
                data.push_back(raw[size_t((b * s.heads + h) * g.n_read * s.dim + inner)]);
            }
            cache.push_back(std::move(data));
        }
    }
    return cache;
}

struct Place {
    int     owner    = -1; // -1: empty, zero
    int64_t position = 0;
};

// Item b's cache holds these places, by physical position; the others past the list are not looked at.
static bool holds(const StepGraph & g, const Cache & cache, int64_t b, const std::vector<Place> & places) {
    const Shape & s = g.shape;
    CHECK(int64_t(places.size()) <= g.n_read);
    for (int l = 0; l < s.layers; ++l) for (const bool v : {false, true}) {
        const std::vector<float> & data = cache[size_t(l * 2 + (v ? 1 : 0))];
        for (int64_t h = 0; h < s.heads; ++h) for (size_t p = 0; p < places.size(); ++p) for (int64_t d = 0; d < s.dim; ++d) {
            const float got  = data[size_t(((b * s.heads + h) * g.n_read + int64_t(p)) * s.dim + d)];
            const float want = places[p].owner < 0 ? 0.0f : value(places[p].owner, l, places[p].position, h, d, v);
            if (!(got == want)) {
                std::fprintf(stderr, "item %d, layer %d, %s, head %d, position %d, dim %d: %g, expected %g\n", int(b), l, v ? "V" : "K",
                             int(h), int(p), int(d), double(got), double(want));
                return false;
            }
        }
    }
    return true;
}

// positions 0 .. n - 1 of an owner, then zeros
static std::vector<Place> prefix(int owner, int64_t n, int64_t total) {
    std::vector<Place> places(static_cast<size_t>(total));
    for (int64_t p = 0; p < n; ++p) places[size_t(p)] = {owner, p};
    return places;
}

static void test_memory(ggml_backend_dev_t device) {
    // 2 layers, K and V: self 2 heads x 4 x 10 positions, cross 4 heads x 4 x 6 positions
    const size_t elements = 2 * 2 * (2 * 4 * 10 + 4 * 4 * 6);
    const DecoderPool f32(device, 3), f16(device, 3, GGML_TYPE_F16);
    CHECK(f32.max_slots() == 3 && f32.capacity(DecoderPool::kSelf) == 10 && f32.capacity(DecoderPool::kCross) == 6);
    CHECK(f32.slot_bytes() == elements * 4 && f16.slot_bytes() == elements * 2);
    // the buffer pads each of the 8 tensors to the device's alignment
    const size_t slack = 8 * ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(device));
    CHECK(f32.bytes() >= 3 * f32.slot_bytes() && f32.bytes() <= 3 * f32.slot_bytes() + slack);

    const RingPool ring(device, 3); // and the padding slot
    CHECK(ring.slot_bytes() == size_t(2 * 2 * 2 * 4 * 12 * 4));
    CHECK(ring.bytes() >= 4 * ring.slot_bytes() && ring.bytes() <= 4 * ring.slot_bytes() + slack);
}

// Requests of different lengths in slots that are not in order, prompts and single tokens.
static void test_append(ggml_backend_dev_t device, ggml_type type) {
    GraphRunner gr(device, 1);
    DecoderPool pool(device, 5, type);
    const int kSelf = DecoderPool::kSelf;
    const StepGraph prompt = build(gr, 1, pool, kSelf, kSelfShape, 1, 4, 10, true);
    const StepGraph step   = build(gr, 2, pool, kSelf, kSelfShape, 3, 1, 10, true);
    const uint64_t generation = gr.generation(2);

    CHECK(holds(prompt, compute(gr, prompt, pool, {{4, 1, 0}}), 0, prefix(1, 4, 10)));
    pool.commit(kSelf, 4, 4);
    std::map<int, int64_t> length = {{4, 4}, {0, 0}, {2, 0}};
    const std::map<int, int> owner = {{4, 1}, {0, 2}, {2, 3}};
    const std::vector<std::vector<int>> orders = {{4, 0, 2}, {2, 4, 0}, {0, 2, 4}, {2, 0, 4}};
    for (const std::vector<int> & order : orders) {
        std::vector<Item> items;
        for (const int slot : order) items.push_back({slot, owner.at(slot), length.at(slot)});
        const Cache cache = compute(gr, step, pool, items);
        for (size_t b = 0; b < order.size(); ++b) {
            const int slot = order[b];
            CHECK(holds(step, cache, int64_t(b), prefix(owner.at(slot), length.at(slot) + 1, 10)));
            pool.commit(kSelf, slot, 1);
            CHECK(pool.length(kSelf, slot) == ++length.at(slot) && pool.next(kSelf, slot) == length.at(slot));
        }
    }
    CHECK(gr.generation(2) == generation); // the same allocated graph for every order and length
    CHECK(pool.length(kSelf, 1) == 0 && pool.length(DecoderPool::kCross, 4) == 0);

    // slot 4 holds 8: 2 fill it, 3 do not fit and one more does not either
    const StepGraph two = build(gr, 3, pool, kSelf, kSelfShape, 1, 2, 10, true), three = build(gr, 4, pool, kSelf, kSelfShape, 1, 3, 10, true);
    CHECK(refused([&] { pool.set_rows(three.next, {4}); }, "holds 8 of 10"));
    CHECK(refused([&] { pool.commit(kSelf, 4, 3); }, "holds 8 of 10"));
    CHECK(holds(two, compute(gr, two, pool, {{4, 1, 8}}), 0, prefix(1, 10, 10)));
    pool.commit(kSelf, 4, 2);
    CHECK(pool.length(kSelf, 4) == 10);
    CHECK(refused([&] { pool.set_rows(two.next, {4}); }, "holds 10 of 10"));
    CHECK(refused([&] { pool.commit(kSelf, 4, 1); }, "holds 10 of 10"));
}

// Reading a prefix only: the graph's read is that much smaller.
static void test_span(ggml_backend_dev_t device) {
    GraphRunner gr(device, 1);
    DecoderPool pool(device, 3);
    for (const int group : {int(DecoderPool::kSelf), int(DecoderPool::kCross)}) {
        const Shape & shape = group == DecoderPool::kSelf ? kSelfShape : kCrossShape;
        const int64_t n = group == DecoderPool::kSelf ? 3 : shape.capacity;
        const StepGraph g = build(gr, uint64_t(group), pool, group, shape, 2, n, 4, true);
        const Cache cache = compute(gr, g, pool, {{2, 1, 0}, {0, 2, 0}});
        CHECK(holds(g, cache, 0, prefix(1, std::min<int64_t>(n, 4), 4)));
        CHECK(holds(g, cache, 1, prefix(2, std::min<int64_t>(n, 4), 4)));
        CHECK(int64_t(cache[0].size()) == shape.heads * shape.dim * 4 * 2);
    }
}

// Sources of different lengths, written once, next to a self-attention that moves on.
static void test_static(ggml_backend_dev_t device) {
    GraphRunner gr(device, 1);
    DecoderPool pool(device, 4);
    const int kSelf = DecoderPool::kSelf, kCross = DecoderPool::kCross;
    const StepGraph source = build(gr, 1, pool, kCross, kCrossShape, 2, 6, 6, true);
    const StepGraph step   = build(gr, 2, pool, kSelf, kSelfShape, 2, 1, 10, true);
    const Cache cache = compute(gr, source, pool, {{3, 1, 0}, {1, 2, 0}});
    CHECK(holds(source, cache, 0, prefix(1, 6, 6)) && holds(source, cache, 1, prefix(2, 6, 6)));
    pool.commit(kCross, 3, 6);
    pool.commit(kCross, 1, 2); // the rest was padding
    CHECK(pool.length(kCross, 3) == 6 && pool.length(kCross, 1) == 2 && pool.length(kSelf, 3) == 0);
    CHECK(refused([&] { pool.set_rows(source.next, {0, 3}); }, "written once"));
    CHECK(refused([&] { pool.commit(kCross, 1, 1); }, "written once"));

    for (int64_t t = 0; t < 3; ++t) {
        compute(gr, step, pool, {{1, 2, t}, {3, 1, t}});
        for (const int slot : {1, 3}) pool.commit(kSelf, slot, 1);
    }
    CHECK(pool.length(kSelf, 1) == 3 && pool.length(kCross, 1) == 2);
    ggml_context * ctx = gr.begin(3, 32); // the source is as it was
    const KVReadRows rows = pool.read_rows(ctx, kCross, 1, 6);
    ggml_tensor * k = ggml_cont(ctx, pool.read(ctx, rows, pool.state(kCross, 1)).k);
    ggml_set_output(k);
    ggml_cgraph * gf = gr.graph(k);
    gr.alloc(gf);
    pool.set_rows(rows, {3});
    gr.compute(gf);
    std::vector<float> got(size_t(ggml_nelements(k)));
    ggml_backend_tensor_get(k, got.data(), 0, ggml_nbytes(k));
    CHECK(got.back() == value(1, 1, 5, 3, 3, false));
}

// Streams at different points of their rings, round it several times, in padded batches.
static void test_ring(ggml_backend_dev_t device) {
    GraphRunner gr(device, 1);
    RingPool pool(device, 3);
    const int64_t block = RingPool::kBlock, ring = RingPool::kRing;
    const StepGraph g = build(gr, 1, pool, 0, kRingShape, 4, block, ring, /*read_after =*/ false); // reads what the write goes over
    std::vector<std::vector<Place>> want(3, std::vector<Place>(size_t(ring)));
    std::vector<int64_t> written(3, 0);
    pool.start(1, 2 * block); // a ring can start anywhere
    const int64_t first[3] = {0, 2 * block, 0};
    for (int step = 0; step < 15; ++step) {
        std::vector<Item> items;
        for (int i = 0; i < 3; ++i) {
            const int slot = (step + 2 * i) % 3;
            if ((step + slot) % 4 != 3) items.push_back({slot, 4 * slot + 4, written[size_t(slot)]}); // some sit a step out
        }
        const Cache cache = compute(gr, g, pool, items);
        for (size_t b = 0; b < items.size(); ++b) {
            const int slot = items[b].slot;
            CHECK(holds(g, cache, int64_t(b), want[size_t(slot)]));
            const int64_t at = (first[slot] + written[size_t(slot)]) % ring;
            CHECK(pool.next(0, slot) == at);
            for (int64_t p = 0; p < block; ++p) want[size_t(slot)][size_t(at + p)] = {items[b].owner, written[size_t(slot)] + p};
            written[size_t(slot)] += block;
            pool.commit(0, slot, block);
            CHECK(pool.length(0, slot) == std::min(written[size_t(slot)], ring));
        }
    }
    CHECK(written[0] > 2 * ring);

    // a write of several blocks can go round the end
    pool.start(0, 3 * block);
    const StepGraph two = build(gr, 2, pool, 0, kRingShape, 1, 2 * block, ring, true);
    std::vector<Place> places(static_cast<size_t>(ring));
    for (int64_t p = 0; p < 2 * block; ++p) places[size_t((3 * block + p) % ring)] = {5, p};
    CHECK(holds(two, compute(gr, two, pool, {{0, 5, 0}}), 0, places));
    pool.commit(0, 0, 2 * block);
    CHECK(pool.next(0, 0) == block);

    CHECK(refused([&] { pool.commit(0, 0, 2); }, "blocks of 3"));
    CHECK(refused([&] { pool.start(0, 1); }, "a ring from position 1"));
    CHECK(refused([&] { pool.start(0, ring); }, "a ring from position 12"));
    CHECK(refused([&] { pool.start(3, 0); }, "slot 3 outside"));
}

// Every item of a batch writes rows of its own, those that fill it up too: ggml leaves two
// writes to one row undefined.
static void test_padding(ggml_backend_dev_t device) {
    GraphRunner gr(device, 1);
    RingPool pool(device, 9, 2); // 2 padding slots of 4 blocks
    const auto values = [](const ggml_tensor * t) {
        std::vector<int32_t> ids(size_t(ggml_nelements(t)));
        ggml_backend_tensor_get(t, ids.data(), 0, ggml_nbytes(t));
        return ids;
    };
    for (const int64_t blocks : {1, 2}) {
        const StepGraph g = build(gr, uint64_t(blocks), pool, 0, kRingShape, 9, blocks * RingPool::kBlock, RingPool::kRing, true);
        for (int n_real = 9 - int(8 / blocks); n_real <= 9; ++n_real) {
            std::vector<Item> items;
            for (int i = 0; i < n_real; ++i) {
                items.push_back({(i * 2 + 1) % 9, 1, 0});
                pool.reset(items.back().slot);
            }
            std::vector<int> slots;
            for (const Item & item : items) slots.push_back(item.slot);
            pool.set_rows(g.next, slots); // looked at before the graph runs: it can use the memory again
            for (const ggml_tensor * t : {g.next.k, g.next.v}) {
                const std::vector<int32_t> ids = values(t);
                const int64_t rows_per_slot = (t == g.next.k ? RingPool::kHeads : RingPool::kHeads * RingPool::kDim) * RingPool::kBlocks;
                CHECK(std::set<int32_t>(ids.begin(), ids.end()).size() == ids.size());
                CHECK(*std::min_element(ids.begin(), ids.end()) >= 0 && *std::max_element(ids.begin(), ids.end()) < 11 * rows_per_slot);
                for (size_t i = ids.size() / 9 * size_t(n_real); i < ids.size(); ++i) CHECK(ids[i] >= 9 * rows_per_slot); // no request's
            }
            const Cache cache = compute(gr, g, pool, items); // the others write NaN
            for (int i = 0; i < n_real; ++i) CHECK(holds(g, cache, i, prefix(1, blocks * RingPool::kBlock, RingPool::kRing)));
        }
        std::vector<int> few;
        for (int i = 0; i < 9 - int(8 / blocks) - 1; ++i) few.push_back(i);
        if (!few.empty()) CHECK(refused([&] { pool.set_rows(g.next, few); }, "the padding slots have 8"));
    }
}

// Blocks of several positions: a write ends on a block, so that the next one can start.
class BlockPool : public KVCachePool {
public:
    BlockPool(ggml_backend_dev_t device, KVHistory history) : KVCachePool("test blocks", device, 1, 0, {group(history)}) {}

private:
    static KVGroupConfig group(KVHistory history) {
        KVGroupConfig c;
        c.name     = "blocks";
        c.history  = history;
        c.n_layers = 1;
        c.n_heads  = 1;
        c.head_dim = 4;
        c.capacity = 12;
        c.block    = 4;
        return c;
    }
};

static void test_blocks(ggml_backend_dev_t device) {
    GraphRunner gr(device, 1);
    for (const KVHistory history : {KVHistory::Append, KVHistory::SlidingWindow}) {
        BlockPool pool(device, history);
        const KVWriteRows rows = build(gr, 1, pool, 0, {1, 4, 12, 4, 1, KVLayout::DimFirst}, 1, 4, 12, true).next;
        for (int64_t length = 0; length < 12; length += 4) {
            for (const int64_t part : {1, 3, 5}) CHECK(refused([&] { pool.commit(0, 0, part); }, "blocks of 4"));
            CHECK(pool.length(0, 0) == length); // a refused commit changes nothing, and the next write goes on
            pool.set_rows(rows, {0});
            pool.commit(0, 0, 4);
        }
        if (history == KVHistory::Append) CHECK(refused([&] { pool.set_rows(rows, {0}); }, "holds 12 of 12"));
    }
    BlockPool source(device, KVHistory::Static); // written once: it can end anywhere
    source.commit(0, 0, 5);
    CHECK(source.length(0, 0) == 5);
}

// A step that is not committed can run again; a slot whose request ended has nothing of it left.
static void test_reuse(ggml_backend_dev_t device) {
    GraphRunner gr(device, 1);
    DecoderPool pool(device, 2);
    SlotRequests requests;
    const int kSelf = DecoderPool::kSelf, kCross = DecoderPool::kCross;
    const StepGraph source = build(gr, 1, pool, kCross, kCrossShape, 1, 6, 6, true);
    const StepGraph three  = build(gr, 2, pool, kSelf, kSelfShape, 1, 3, 10, true);
    const auto admit = [&](int slot, RequestId id) {
        if (requests.is_new(slot, id)) pool.reset(slot);
    };

    admit(0, 100);
    admit(1, 101);
    compute(gr, source, pool, {{0, 1, 0}});
    pool.commit(kCross, 0, 6);
    for (const int slot : {0, 1}) {
        compute(gr, three, pool, {{slot, slot + 1, 0}});
        pool.commit(kSelf, slot, 3);
    }
    admit(0, 100); // the same request: kept
    CHECK(pool.length(kSelf, 0) == 3 && pool.length(kCross, 0) == 6);

    compute(gr, three, pool, {{0, 7, 3}}); // fails after the device wrote: no commit
    CHECK(pool.length(kSelf, 0) == 3);
    std::vector<Place> want = prefix(1, 6, 10);
    CHECK(holds(three, compute(gr, three, pool, {{0, 1, 3}}), 0, want)); // and again
    compute(gr, three, pool, {{0, 7, 3}});

    // the request is cancelled with that step's NaN or values in its slot; the next one starts clean
    ggml_backend_tensor_memset(pool.state(kSelf, 1).v, 0xff, 0, pool.state(kSelf, 1).v->nb[3]);
    admit(0, 102);
    CHECK(pool.length(kSelf, 0) == 0 && pool.length(kCross, 0) == 0 && pool.next(kSelf, 0) == 0);
    CHECK(holds(three, compute(gr, three, pool, {{0, 3, 0}}), 0, prefix(3, 3, 10)));
    CHECK(holds(source, compute(gr, source, pool, {{0, 3, 0}}), 0, prefix(3, 6, 6)));
    CHECK(pool.length(kSelf, 1) == 3); // the other slot is untouched
    CHECK(holds(three, compute(gr, three, pool, {{1, 2, 3}}), 0, prefix(2, 6, 10)));
}

static void test_refusals(ggml_backend_dev_t device) {
    GraphRunner gr(device, 1);
    DecoderPool pool(device, 3);
    RingPool ring(device, 3);
    const StepGraph step   = build(gr, 1, pool, DecoderPool::kSelf, kSelfShape, 2, 1, 10, true);
    const StepGraph padded = build(gr, 2, ring, 0, kRingShape, 2, 3, 12, false);
    for (const auto & fill : std::vector<std::function<void(const std::vector<int> &)>>{
             [&](const std::vector<int> & slots) { pool.set_rows(step.past, slots); },
             [&](const std::vector<int> & slots) { pool.set_rows(step.next, slots); }}) {
        CHECK(refused([&] { fill({1, 1}); }, "slot 1 is in the batch twice"));
        CHECK(refused([&] { fill({0, 3}); }, "slot 3 outside its 3 slots"));
        CHECK(refused([&] { fill({-1, 0}); }, "slot -1 outside"));
        CHECK(refused([&] { fill({0}); }, "no padding slot"));
        CHECK(refused([&] { fill({0, 1, 2}); }, "3 slots for a graph of 2 items"));
    }
    ring.set_rows(padded.next, {2}); // the other item takes the padding slot
    CHECK(refused([&] { ring.set_rows(padded.next, {}); }, "0 slots"));
    CHECK(refused([&] { ring.commit(0, 3, 3); }, "slot 3 outside")); // which has no state
    CHECK(refused([&] { pool.reset(3); }, "slot 3 outside"));
    CHECK(refused([&] { (void) pool.length(2, 0); }, "group 2 of 2"));
    CHECK(refused([&] { (void) pool.state(0, 2); }, "layer 2 of 2"));
    CHECK(refused([&] { pool.commit(0, 0, 0); }, "cannot take 0"));

    ggml_context * ctx = gr.begin(3, 64);
    CHECK(refused([&] { pool.read_rows(ctx, 0, 1, 11); }, "a read of 11 positions"));
    CHECK(refused([&] { pool.write_rows(ctx, 0, 1, 11); }, "a write of 11 positions"));
    CHECK(refused([&] { ring.write_rows(ctx, 0, 1, 4); }, "blocks of 3"));
    const KVWriteRows rows = pool.write_rows(ctx, 0, 1, 2);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    CHECK(refused([&] { pool.write(ctx, rows, 0, {t, t}); }, "8 elements for a write of 16"));

    CHECK(refused([&] { DecoderPool(device, 0); }, "0 slots"));
    CHECK(refused([&] { DecoderPool(device, 1, GGML_TYPE_Q8_0); }, "a cache of q8_0"));
}

int main() {
    init_backends(); // a build with loadable backends has no device before this
    std::vector<ggml_backend_dev_t> devices = {ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)};
    if (find_device("") != devices[0]) devices.push_back(find_device("")); // the GPU, where there is one
    for (ggml_backend_dev_t device : devices) {
        test_memory(device);
        test_append(device, GGML_TYPE_F32);
        test_append(device, GGML_TYPE_F16);
        test_span(device);
        test_static(device);
        test_ring(device);
        test_padding(device);
        test_blocks(device);
        test_reuse(device);
        test_refusals(device);
        std::printf("test_kv_cache: ok on %s\n", ggml_backend_dev_name(device));
    }
    return 0;
}
