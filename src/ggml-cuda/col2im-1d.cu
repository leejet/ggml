#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "col2im-1d.cuh"
#include "convert.cuh"

// col2im_1d: scatter-add GEMM columns to 1D signal (gather approach)
// columns: [K*OC, T_in]  ->  output: [T_out, OC]
// Supports F32, F16, BF16 data with F32 accumulator.

template <typename T>
static __global__ void col2im_1d_kernel(
        const T * __restrict__ col,
        T       * __restrict__ dst,
        const int T_in, const uint3 T_out_fd,
        const int OC, const int K, const int K_OC,
        const int s0, const int p0, const int total) {

    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= total) return;

    // dst layout: [T_out, OC], ne[0]=T_out fastest
    const uint2 qr  = fast_div_modulo((uint32_t)idx, T_out_fd);  // qr.x = idx / T_out, qr.y = idx % T_out
    const int oc    = (int)qr.x;
    const int t_out = (int)qr.y;
    const int t_abs = t_out + p0;  // absolute position in uncropped signal

    // Gather: find all (t_in, k) where t_in*s + k == t_abs, 0 <= k < K
    const int t_in_min = t_abs < K ? 0 : (t_abs - K) / s0 + 1;
    int t_in_max = t_abs / s0;
    if (t_in_max >= T_in) t_in_max = T_in - 1;

    float sum = 0.0f;
    for (int t_in = t_in_min; t_in <= t_in_max; t_in++) {
        const int k = t_abs - t_in * s0;
        // col layout: [K*OC, T_in], column index = oc * K + k
        sum += ggml_cuda_cast<float>(col[(oc * K + k) + t_in * K_OC]);
    }

    dst[idx] = ggml_cuda_cast<T>(sum);
}

void ggml_cuda_col2im_1d(cudaStream_t stream, ggml_type type, const void * col, void * dst,
                         int T_in, int T_out, int K, int OC, int s0, int p0) {
    const int K_OC = K * OC;
    const uint3 T_out_fd = init_fastdiv_values((uint32_t)T_out);

    const int total = T_out * OC;
    const int block_size = 256;
    const int num_blocks = (total - 1) / block_size + 1;

    switch (type) {
        case GGML_TYPE_F32: {
            col2im_1d_kernel<<<num_blocks, block_size, 0, stream>>>(
                (const float *)col, (float *)dst,
                T_in, T_out_fd, OC, K, K_OC, s0, p0, total);
        } break;
        case GGML_TYPE_F16: {
            col2im_1d_kernel<<<num_blocks, block_size, 0, stream>>>(
                (const half *)col, (half *)dst,
                T_in, T_out_fd, OC, K, K_OC, s0, p0, total);
        } break;
        case GGML_TYPE_BF16: {
            col2im_1d_kernel<<<num_blocks, block_size, 0, stream>>>(
                (const nv_bfloat16 *)col, (nv_bfloat16 *)dst,
                T_in, T_out_fd, OC, K, K_OC, s0, p0, total);
        } break;
        default:
            GGML_ABORT("col2im_1d: unsupported type");
    }
}

void ggml_cuda_op_col2im_1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int32_t s0 = dst->op_params[0];
    const int32_t OC = dst->op_params[1];
    const int32_t p0 = dst->op_params[2];
    ggml_cuda_col2im_1d(ctx.stream(), src0->type, src0->data, dst->data,
                        src0->ne[1], dst->ne[0], src0->ne[0] / OC, OC, s0, p0);
}
