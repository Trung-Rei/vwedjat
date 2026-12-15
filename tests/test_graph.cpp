// GraphRunner: graph memory per key, and computing an allocated graph again.

#include <vwedjat/model.hpp>

#include "core/graph.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace vwedjat;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

struct Square {
    ggml_cgraph * gf;
    ggml_tensor * x, * y;
};

// y = x * x for n values, in the memory of `key`
static Square build(GraphRunner & gr, uint64_t key, int n) {
    ggml_context * ctx = gr.begin(key, 16);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);
    ggml_tensor * y = ggml_sqr(ctx, x);
    ggml_set_output(y);
    ggml_cgraph * gf = gr.graph(y);
    gr.alloc(gf);
    return {gf, x, y};
}

static std::vector<float> run(GraphRunner & gr, const Square & g, const std::vector<float> & in) {
    ggml_backend_tensor_set(g.x, in.data(), 0, ggml_nbytes(g.x));
    gr.compute(g.gf);
    std::vector<float> out(in.size());
    ggml_backend_tensor_get(g.y, out.data(), 0, ggml_nbytes(g.y));
    return out;
}

int main() {
    init_backends(); // a build with loadable backends has no device before this
    GraphRunner gr(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), 1);

    // an allocated graph computes again on new inputs, until the next begin()
    const Square a = build(gr, 1, 3);
    const uint64_t generation = gr.generation();
    CHECK(run(gr, a, {1, 2, 3}) == (std::vector<float>{1, 4, 9}));
    CHECK(run(gr, a, {4, 5, 6}) == (std::vector<float>{16, 25, 36}));
    CHECK(gr.generation() == generation);

    // another key: other memory, and the first graph is no longer allocated
    const Square b = build(gr, 2, 2);
    CHECK(gr.generation() != generation);
    CHECK(b.x != a.x);
    CHECK(run(gr, b, {3, 4}) == (std::vector<float>{9, 16}));

    // the same key again: the same addresses, whatever ran in between
    const ggml_tensor * x1 = a.x, * y1 = a.y;
    const Square c = build(gr, 1, 3);
    CHECK(c.x == x1 && c.y == y1);
    CHECK(run(gr, c, {2, 2, 2}) == (std::vector<float>{4, 4, 4}));

    std::printf("test_graph: ok\n");
    return 0;
}
