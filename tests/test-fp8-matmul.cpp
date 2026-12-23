#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifdef GGML_USE_CUDA
static bool check_output(
        const char * name,
        const std::vector<float> & actual,
        const std::vector<float> & expected,
        float tolerance) {
    for (size_t i = 0; i < actual.size(); ++i) {
        const float limit = tolerance * std::max(1.0f, std::fabs(expected[i]));
        if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > limit) {
            std::fprintf(
                stderr, "%s: value %zu is %g, expected %g (tolerance %g)\n",
                name, i, actual[i], expected[i], limit);
            return false;
        }
    }
    return true;
}

static bool test_type(ggml_backend_t backend, ggml_type type) {
    constexpr int64_t K = 32;
    constexpr int64_t M = 16;
    constexpr int64_t N = 16;

    ggml_init_params params = {
        /*.mem_size   =*/ 2 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, K, M);
    ggml_tensor * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_set_input(weight);
    ggml_set_input(input);

    ggml_tensor * native = ggml_mul_mat(ctx, weight, input);
    ggml_tensor * precise = ggml_mul_mat(ctx, weight, input);
    ggml_prec_set_acc(precise, GGML_PREC_F32);
    ggml_set_output(native);
    ggml_set_output(precise);

    if (!ggml_backend_supports_op(backend, native) ||
        !ggml_backend_supports_op(backend, precise)) {
        std::fprintf(stderr, "backend %s does not support raw FP8 matmul\n", ggml_backend_name(backend));
        ggml_free(ctx);
        return false;
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, native);
    ggml_build_forward_expand(graph, precise);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(alloc, graph);

    const uint8_t weight_codes_e4m3[] = { 0x38, 0xb8, 0x30, 0xb0 };
    const uint8_t weight_codes_e5m2[] = { 0x3c, 0xbc, 0x38, 0xb8 };
    const float weight_values[] = { 1.0f, -1.0f, 0.5f, -0.5f };
    const float input_values[] = { -1.0f, -0.5f, -0.25f, 0.0f, 0.25f, 0.5f, 1.0f };
    const uint8_t * weight_codes =
        type == GGML_TYPE_F8_E4M3 ? weight_codes_e4m3 : weight_codes_e5m2;

    std::vector<uint8_t> weight_data(K * M);
    std::vector<float> input_data(K * N);
    std::vector<float> expected(M * N, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            weight_data[k + m * K] = weight_codes[(k + 3 * m) % 4];
        }
    }
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            input_data[k + n * K] = input_values[(2 * k + n) % 7];
        }
    }
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            float value = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                value += weight_values[(k + 3 * m) % 4] * input_data[k + n * K];
            }
            expected[m + n * M] = value;
        }
    }

    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;

    std::vector<float> native_output(M * N);
    std::vector<float> precise_output(M * N);
    if (computed) {
        ggml_backend_tensor_get(native, native_output.data(), 0, native_output.size() * sizeof(float));
        ggml_backend_tensor_get(precise, precise_output.data(), 0, precise_output.size() * sizeof(float));
    }

    const char * type_name = type == GGML_TYPE_F8_E4M3 ? "E4M3" : "E5M2";
    const bool ok = computed &&
        check_output(type_name, native_output, expected, 1e-4f) &&
        check_output("forced F32 fallback", precise_output, expected, 1e-4f);

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return ok;
}
#endif

#ifdef GGML_USE_METAL
// Decode independently of the Metal kernels using the IEEE binary16 representation.
static double e5m2_value(uint8_t bits) {
    return ggml_fp16_to_fp32(ggml_fp16_t(uint16_t(bits) << 8));
}

struct metal_case {
    const char * name;
    int k;
    int m;
    int n;
    ggml_type input_type = GGML_TYPE_F32;
    int w2 = 1;
    int w3 = 1;
    int x2 = 1;
    int x3 = 1;
    bool all_codes = false;
    bool padded = false;
    bool indexed = false;
};

static bool test_metal_case(ggml_backend_t backend, const metal_case & test) {
    ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    GGML_ASSERT(ctx != nullptr);

    const int kw = test.k + (test.padded ? 3 : 0);
    const int kx = test.k + (test.padded ? 1 : 0);
    ggml_tensor * weight_storage = ggml_new_tensor_4d(ctx, GGML_TYPE_F8_E5M2, kw, test.m, test.w2, test.w3);
    ggml_tensor * input_storage = ggml_new_tensor_4d(ctx, test.input_type, kx, test.n, test.x2, test.x3);
    ggml_set_input(weight_storage);
    ggml_set_input(input_storage);

    ggml_tensor * weight = weight_storage;
    ggml_tensor * input = input_storage;
    if (test.padded) {
        weight = ggml_view_4d(ctx, weight_storage, test.k, test.m, test.w2, test.w3,
                weight_storage->nb[1], weight_storage->nb[2], weight_storage->nb[3], 0);
        input = ggml_view_4d(ctx, input_storage, test.k, test.n, test.x2, test.x3,
                input_storage->nb[1], input_storage->nb[2], input_storage->nb[3], 0);
    }

    ggml_tensor * ids = nullptr;
    ggml_tensor * output;
    if (test.indexed) {
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, test.n, test.x2);
        ggml_set_input(ids);
        output = ggml_mul_mat_id(ctx, weight, input, ids);
    } else {
        output = ggml_mul_mat(ctx, weight, input);
    }

    ggml_set_output(output);
    GGML_ASSERT(output->src[0]->type == GGML_TYPE_F8_E5M2);
    GGML_ASSERT(ggml_backend_supports_op(backend, output));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));

    std::vector<uint8_t> w(ggml_nelements(weight_storage), 0x7c);
    std::vector<float> x(ggml_nelements(input_storage), 128.0f);
    std::vector<int32_t> expert_ids(test.n * test.x2);
    for (int batch = 0; batch < test.w2 * test.w3; ++batch) {
        for (int row = 0; row < test.m; ++row) {
            for (int i = 0; i < test.k; ++i) {
                const int code = (i * 13 + row * 29 + batch * 43) % 60;
                const uint8_t magnitude = 0x10 + code;
                const uint8_t sign = ((row + i / 3 + batch) % 2) ? 0x80 : 0;
                w[kw * (row + test.m * batch) + i] = test.all_codes
                        ? (i == row % test.k ? uint8_t(row) : 0)
                        : (magnitude | sign);
            }
        }
    }
    for (int col = 0; col < test.n * test.x2 * test.x3; ++col) {
        for (int i = 0; i < test.k; ++i) {
            x[kx * col + i] = test.all_codes ? (col % 2 ? -1.0f : 1.0f)
                    : ((i * 7 + col * 13) % 17 - 8) / 19.0f;
        }
    }

    ggml_backend_tensor_set(weight_storage, w.data(), 0, w.size());
    if (test.input_type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> x16(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            x16[i] = ggml_fp32_to_fp16(x[i]);
            x[i] = ggml_fp16_to_fp32(x16[i]);
        }
        ggml_backend_tensor_set(input_storage, x16.data(), 0, x16.size() * sizeof(x16[0]));
    } else {
        ggml_backend_tensor_set(input_storage, x.data(), 0, x.size() * sizeof(x[0]));
    }
    if (ids) {
        for (int col = 0; col < test.n * test.x2; ++col) {
            expert_ids[col] = (col % test.n + col / test.n) % test.w2;
        }
        ggml_backend_tensor_set(ids, expert_ids.data(), 0, expert_ids.size() * sizeof(expert_ids[0]));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    std::vector<float> result(ggml_nelements(output));
    ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(result[0]));
    bool ok = true;
    for (int col = 0; col < test.n * test.x2 * test.x3 && ok; ++col) {
        const int i2 = col / test.n % test.x2;
        const int i3 = col / (test.n * test.x2);
        const int batch = test.indexed ? expert_ids[col] :
                i2 / (test.x2 / test.w2) + test.w2 * (i3 / (test.x3 / test.w3));
        for (int row = 0; row < test.m; ++row) {
            double expected = 0.0;
            double sum_abs = 0.0;
            for (int i = 0; i < test.k; ++i) {
                const double term = e5m2_value(w[kw * (row + test.m * batch) + i]) * x[kx * col + i];
                expected += term;
                sum_abs += std::abs(term);
            }
            const float actual = result[row + test.m * col];
            // The SIMD-group matrix kernel can round F32 activations to F16.
            const double tolerance = test.all_codes ? 0.0 : 5e-4 * sum_abs + 1e-6;
            if (actual == expected || (std::isnan(expected) && std::isnan(actual)) ||
                (std::isfinite(actual) && std::abs(actual - expected) <= tolerance)) {
                continue;
            }
            std::fprintf(stderr, "%s: row %d, column %d: output %g, expected %g (tolerance %g)\n",
                    test.name, row, col, actual, expected, tolerance);
            ok = false;
            break;
        }
    }
    if (ok) {
        std::printf("Metal E5M2 %s: passed (%zu outputs)\n", test.name, result.size());
    }
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return ok;
}

static bool test_metal(ggml_backend_t backend) {
    const metal_case cases[] = {
        { "single element",          1,   1,  1 },
        { "short K",                17,  35, 13 },
        { "scalar MV",              37,  33,  1 },
        { "vector MV",             384,  97,  4 },
        { "aligned MM",             64, 128, 64 },
        { "MM tile tails",          65,  71, 35 },
        { "half activations (short)",  9, 11,  3, GGML_TYPE_F16 },
        { "half activations (MV)",  68,  11,  7, GGML_TYPE_F16 },
        { "half activations (scalar MV)", 35, 11,  8, GGML_TYPE_F16 },
        { "half activations (MM)",  65,  11, 13, GGML_TYPE_F16 },
        { "broadcast MV",          132,  13,  5, GGML_TYPE_F32, 2, 1, 4, 2 },
        { "broadcast MM",          128,  67, 19, GGML_TYPE_F32, 1, 2, 3, 4 },
        { "all byte codes (short)",  1, 256,  1, GGML_TYPE_F32, 1, 1, 1, 1, true },
        { "all byte codes (MV)",   128, 256,  2, GGML_TYPE_F32, 1, 1, 1, 1, true },
        { "all byte codes (aligned MM)", 64, 256, 17, GGML_TYPE_F32, 1, 1, 1, 1, true },
        { "all byte codes (MM tail)",    65, 256, 17, GGML_TYPE_F32, 1, 1, 1, 1, true },
        { "padded rows (MV)",      128,  17,  2, GGML_TYPE_F32, 1, 1, 1, 1, false, true },
        { "padded rows (MM)",      128,  17, 11, GGML_TYPE_F32, 1, 1, 1, 1, false, true },
        { "indexed short K",       16,  17,  2, GGML_TYPE_F32, 3, 1, 7, 1, false, false, true },
        { "indexed scalar MV",     97,  17,  2, GGML_TYPE_F32, 3, 1, 7, 1, false, false, true },
        { "indexed vector MV",    256,  17,  2, GGML_TYPE_F32, 3, 1, 7, 1, false, false, true },
        { "indexed MM",            97,  67,  2, GGML_TYPE_F32, 3, 1, 55, 1, false, false, true },
    };

    ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    GGML_ASSERT(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E5M2, 64, 16);
    ggml_tensor * input = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 12, 64));
    GGML_ASSERT(!ggml_backend_supports_op(backend, ggml_mul_mat(ctx, weight, input)));
    ggml_free(ctx);

    bool ok = true;
    for (const auto & test : cases) {
        ok = test_metal_case(backend, test) && ok;
    }
    return ok;
}
#endif

int main() {
    bool ok = true;
#ifdef GGML_USE_CUDA
    if (ggml_backend_t cuda = ggml_backend_cuda_init(0)) {
        ok = test_type(cuda, GGML_TYPE_F8_E4M3) && test_type(cuda, GGML_TYPE_F8_E5M2) && ok;
        ggml_backend_free(cuda);
    }
#endif
#ifdef GGML_USE_METAL
    if (ggml_backend_t metal = ggml_backend_metal_init()) {
        ok = test_metal(metal) && ok;
        ggml_backend_free(metal);
    }
#endif
    return ok ? 0 : 1;
}
