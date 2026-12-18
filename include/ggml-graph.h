#ifndef GGML_GRAPH_H
#define GGML_GRAPH_H

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API int ggml_graph_n_leafs(const struct ggml_cgraph * graph);
GGML_API struct ggml_tensor * ggml_graph_leaf(const struct ggml_cgraph * graph, int index);
// Like ggml_graph_add_node, appends metadata without traversing tensor dependencies.
GGML_API void ggml_graph_add_leaf(struct ggml_cgraph * graph, struct ggml_tensor * tensor);
// Returns zero when the tensor has no recorded use count. Includes uses outside graph views.
GGML_API int32_t ggml_graph_use_count(const struct ggml_cgraph * graph, const struct ggml_tensor * tensor);

typedef struct ggml_tensor * (*ggml_graph_tensor_map_fn)(const struct ggml_tensor * tensor, void * user_data);

// Copies forward node/leaf order and recorded use counts, including external consumers.
// The callback must be injective and may return NULL for dependencies outside the
// node/leaf lists. It is called once per tensor in their dependency closure.
// Tensor storage and edges are mapped by the caller.
// The destination must have no gradients and enough capacity. Gradients are not copied.
// Invalid mappings leave the destination unchanged. src and dst must be distinct.
GGML_API bool ggml_graph_cpy_mapped(const struct ggml_cgraph * src, struct ggml_cgraph * dst,
        ggml_graph_tensor_map_fn map, void * user_data);

// Copies recorded counts for tensors in dst's node/leaf lists. Other metadata is unchanged.
// This preserves external consumers when constructing an inference graph segment.
GGML_API bool ggml_graph_cpy_use_counts(const struct ggml_cgraph * src, struct ggml_cgraph * dst);

// Same-queue arena reuse and cross-queue waits are independent capabilities.
GGML_API bool ggml_backend_supports_ordered_submissions(ggml_backend_t backend);
GGML_API bool ggml_backend_supports_device_event_wait(ggml_backend_t backend);

// After a successful async compute, detach a single ordered device submission.
// Returns NULL without changing the scheduler if unsupported. A non-NULL result
// permits reset and allocation of the next graph on the same stream. Keep the
// backend and external storage alive until completion. Free waits if necessary.
typedef struct ggml_backend_submission * ggml_backend_submission_t;
GGML_API ggml_backend_submission_t ggml_backend_sched_defer(ggml_backend_sched_t sched);
// Borrowed until submission_free. Other queues can wait on this event.
GGML_API ggml_backend_event_t ggml_backend_submission_event(ggml_backend_submission_t submission);
GGML_API bool ggml_backend_submission_ready(ggml_backend_submission_t submission);
GGML_API void ggml_backend_submission_free(ggml_backend_submission_t submission);

// Executes nodes [first, last) with the original graph's use counts. No graph ownership
// is transferred. Tensor storage must already be allocated; invalid bounds fail.
GGML_API enum ggml_status ggml_backend_graph_compute_async_range(ggml_backend_t backend,
        struct ggml_cgraph * graph, int first, int last);

#ifdef __cplusplus
}
#endif
#endif
