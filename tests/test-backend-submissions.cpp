#include "ggml-alloc.h"
#include "ggml-graph.h"

#include <cstdio>
#include <vector>

static void test_submissions(ggml_backend_t backend, ggml_backend_t cpu) {
    constexpr int count = 16;
    constexpr int size = 4096;
    const bool ordered = ggml_backend_supports_ordered_submissions(backend);
    const bool waits = ggml_backend_supports_device_event_wait(backend);
    std::printf("%s ordered=%d device_wait=%d\n", ggml_backend_name(backend), ordered, waits);
    ggml_backend_t backends[] = { backend, cpu };
    auto sched = ggml_backend_sched_new(backends, nullptr, backend == cpu ? 1 : 2, 64, false, true);
    auto device = ggml_backend_get_device(backend);
    auto upload = ordered && waits ? ggml_backend_dev_init(device, nullptr) : nullptr;
    GGML_ASSERT(!ordered || !waits || upload);

    auto ctx = ggml_init({ 2*1024*1024, nullptr, true });
    auto x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    auto delta = ggml_dup_tensor(ctx, x);
    auto storage = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(storage);
    std::vector<float> values(size, 0);
    ggml_backend_tensor_set(x, values.data(), 0, size*sizeof(float));
    std::vector<std::vector<float>> inputs;
    std::vector<ggml_backend_event_t> uploads;
    std::vector<ggml_backend_submission_t> submissions;
    for (int i = 1; i <= count; ++i) {
        ggml_backend_sched_reset(sched);
        auto graph = ggml_new_graph_custom(ctx, 64, false);
        auto sum = ggml_add(ctx, x, delta);
        ggml_build_forward_expand(graph, ggml_cpy(ctx, sum, x));
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, graph));
        inputs.emplace_back(size, float(i));
        if (upload) {
            if (!submissions.empty()) {
                ggml_backend_event_wait(upload, ggml_backend_submission_event(submissions.back()));
            }
            ggml_backend_tensor_set_async(upload, delta, inputs.back().data(), 0, size*sizeof(float));
            uploads.push_back(ggml_backend_event_new(device));
            ggml_backend_event_record(uploads.back(), upload);
            ggml_backend_event_wait(backend, uploads.back());
        } else {
            ggml_backend_sched_synchronize(sched);
            ggml_backend_tensor_set(delta, inputs.back().data(), 0, size*sizeof(float));
        }
        GGML_ASSERT(ggml_backend_sched_graph_compute_async(sched, graph) == GGML_STATUS_SUCCESS);
        auto submission = ggml_backend_sched_defer(sched);
        GGML_ASSERT((submission != nullptr) == ordered);
        if (submission) {
            submissions.push_back(submission);
        }
    }
    // Retire completed producers while consumers can still be in flight.
    for (auto submission : submissions) {
        if (!ggml_backend_submission_ready(submission)) {
            ggml_backend_event_synchronize(ggml_backend_submission_event(submission));
        }
        GGML_ASSERT(ggml_backend_submission_ready(submission));
        ggml_backend_submission_free(submission);
    }
    ggml_backend_sched_synchronize(sched);
    ggml_backend_tensor_get(x, values.data(), 0, size*sizeof(float));
    for (float value : values) {
        GGML_ASSERT(value == count*(count + 1)/2);
    }
    for (auto event : uploads) {
        ggml_backend_event_free(event);
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(upload);
    ggml_backend_buffer_free(storage);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    test_submissions(cpu, cpu);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto device = ggml_backend_dev_get(i);
        auto type = ggml_backend_dev_type(device);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            auto backend = ggml_backend_dev_init(device, nullptr);
            GGML_ASSERT(backend);
            test_submissions(backend, cpu);
            ggml_backend_free(backend);
        }
    }
    ggml_backend_free(cpu);
}
