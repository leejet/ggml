#include "common-context.cuh"
#include "conv-transpose-1d.cuh"
#include "col2im-1d.cuh"

#include <algorithm>

static __global__ void conv_transpose_1d_kernel(
        const float * __restrict__ weight, const float * __restrict__ input, float * __restrict__ dst,
        int64_t K, int64_t OC, int64_t IC, int64_t T_in, int64_t T_out, int s0) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T_out * OC) {
        return;
    }

    const int64_t oc      = idx / T_out;
    const int64_t t       = idx % T_out;
    const int64_t last    = min(t / s0, T_in - 1);
    const int64_t first_k = t - last * s0;
    const int64_t end_k   = min(K, t + 1);

    float sum = 0.0f;
    for (int64_t c = 0; c < IC; ++c) {
        int64_t in_t = last;
        for (int64_t k = first_k; k < end_k; k += s0, --in_t) {
            sum += weight[(c * OC + oc) * K + k] * input[c * T_in + in_t];
        }
    }
    dst[idx] = sum;
}

void ggml_cuda_op_conv_transpose_1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_matrix(src1) && src0->ne[3] == 1);

    const float * weight = (const float *) src0->data;
    const float * input  = (const float *) src1->data;
    float * output       = (float *) dst->data;
    const int64_t K      = src0->ne[0];
    const int64_t OC     = src0->ne[1];
    const int64_t IC     = src0->ne[2];
    const int64_t T_in   = src1->ne[0];
    const int64_t T_out  = dst->ne[0];
    const int s0         = dst->op_params[0];
    GGML_ASSERT(s0 > 0 && dst->op_params[1] == 0 && dst->op_params[2] == 1);

    if (ggml_is_empty(src0) || ggml_is_empty(src1)) {
        CUDA_CHECK(cudaMemsetAsync(output, 0, ggml_nbytes(dst), ctx.stream()));
        return;
    }

    // Tile independent output channels to bound scratch space and keep col2im indices in int range.
    constexpr int64_t max_col_bytes = 16 * 1024 * 1024;
    const int64_t max_channels = max_col_bytes / sizeof(float) / K / T_in;
    const int64_t tile = std::min({OC, max_channels, INT_MAX / T_out});
    const bool fits_gemm = tile > 0 && K <= INT_MAX / OC && IC <= INT_MAX;

    // Small reductions and short tiles don't amortize writing and rereading the columns.
    constexpr int64_t min_input_channels = 8;
    constexpr int64_t min_tile_macs = 8 * 1024 * 1024;
    const bool use_gemm = fits_gemm && IC >= min_input_channels && K * tile * T_in * IC >= min_tile_macs;
    if (!use_gemm) {
        const int block_size = CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE;
        const int64_t blocks = (T_out * OC + block_size - 1) / block_size;
        conv_transpose_1d_kernel<<<blocks, block_size, 0, ctx.stream()>>>(
            weight, input, output, K, OC, IC, T_in, T_out, s0);
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUBLAS_VER_MAJOR >= 11
    constexpr auto compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
#else
    constexpr auto compute_type = CUBLAS_COMPUTE_32F;
#endif
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    ggml_cuda_pool_alloc<float> col(ctx.pool(), K * tile * T_in);
    cublasHandle_t handle = ctx.cublas_handle();
    const int lda = (int) (K * OC);
    for (int64_t oc = 0; oc < OC; oc += tile) {
        const int channels = (int) std::min(tile, OC - oc);
        const int rows     = (int) K * channels;
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                rows, (int) T_in, (int) IC, &alpha,
                weight + oc * K, CUDA_R_32F, lda,
                input, CUDA_R_32F, (int) T_in, &beta,
                col.get(), CUDA_R_32F, rows, compute_type, CUBLAS_GEMM_DEFAULT));
        ggml_cuda_col2im_1d(ctx.stream(), GGML_TYPE_F32, col.get(), output + oc * T_out,
                            (int) T_in, (int) T_out, (int) K, channels, s0, 0);
    }
}
