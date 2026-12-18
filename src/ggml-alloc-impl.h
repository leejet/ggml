#pragma once

#include "ggml-alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

// Pending work uses only this backend. Wait before replacing its arena.
bool ggml_gallocr_reserve_n_ordered(ggml_gallocr_t galloc, struct ggml_cgraph * graph,
        const int * node_buffer_ids, const int * leaf_buffer_ids, ggml_backend_t backend);

#ifdef __cplusplus
}
#endif
