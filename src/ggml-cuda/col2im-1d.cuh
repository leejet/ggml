#include "common-context.cuh"

void ggml_cuda_col2im_1d(cudaStream_t stream, ggml_type type, const void * col, void * dst,
                         int T_in, int T_out, int K, int OC, int s0, int p0);

void ggml_cuda_op_col2im_1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
