#pragma once
#include <new>

// Use the same tile and kernel selection as individual launches. Only the
// submission changes: graph nodes receive fresh arguments before each replay.
static cudaError_t expert_node(cudaKernelNodeParams& node, unsigned kind,
    const uint8_t* weights, const uint8_t* up, const ExpertQ8Block* input, float* output,
    const PrefillExpertUse* uses, unsigned rows, unsigned columns, unsigned tokens, bool down, bool tensor) {
    auto select = [&](auto kernel, dim3 grid) {
        node.func = reinterpret_cast<void*>(kernel);
        node.gridDim = grid;
    };
#define SELECT(id, elements, bytes) \
    case id: \
        if (columns % elements) return cudaErrorInvalidValue; \
        dispatch_prefill_expert<id, elements, bytes>(weights, up, input, output, uses, \
            rows, columns, tokens, down, nullptr, 0, select, tensor); \
        return cudaSuccess
    switch (kind) {
        Q8_EXPERT_TYPES(SELECT);
        default: return cudaErrorInvalidValue;
    }
#undef SELECT
}

struct ExpertGraph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    cudaGraphNode_t nodes[3]{};

    ~ExpertGraph() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }

    cudaError_t prepare(unsigned kind, unsigned dk, const uint8_t* gate, const uint8_t* up,
                        const uint8_t* down, const ExpertQ8Block* x, float* hidden,
                        ExpertQ8Block* z, float* out, const PrefillExpertUse* uses,
                        unsigned rows, unsigned columns, unsigned n, bool tensor) {
        unsigned blocks = rows / Q8Width;
        bool yes = true, no = false;
        const uint8_t* single = nullptr;
        void* ga[] = {&gate, &up, &x, &hidden, &uses, &rows, &columns, &n, &no};
        void* pack[] = {&hidden, &z, &blocks};
        void* dn[] = {&down, &single, &z, &out, &uses, &columns, &rows, &n, &yes};
        cudaKernelNodeParams p[3]{};
        auto status = expert_node(p[0], kind, gate, up, x, hidden, uses, rows, columns, n, false, tensor);
        if (status != cudaSuccess) return status;
        status = expert_node(p[2], dk, down, nullptr, z, out, uses, columns, rows, n, true, tensor);
        if (status != cudaSuccess) return status;
        p[0].kernelParams = ga;
        p[1].func = (void*)quantize_expert_q8<true>;
        p[1].gridDim = dim3((blocks - 1) / Q8Waves + 1, n);
        p[1].kernelParams = pack;
        p[2].kernelParams = dn;
        for (unsigned i = 0; i < 3; ++i) {
            p[i].blockDim = dim3(Threads);
            status = executable
                ? cudaGraphExecKernelNodeSetParams(executable, nodes[i], p + i)
                : cudaGraphAddKernelNode(nodes + i, graph, i ? nodes + i - 1 : nullptr, i ? 1 : 0, p + i);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    }
};

extern "C" int ds_gpu_expert_graph_create(ExpertGraph** out) {
    auto* g = new (std::nothrow) ExpertGraph;
    if (!g) return cudaErrorMemoryAllocation;
    // Seed valid launch dimensions without running any kernel. The first
    // replay replaces all three nodes, including the placeholder pointers.
    auto status = cudaGraphCreate(&g->graph, 0);
    if (status == cudaSuccess)
        status = g->prepare(22, 22, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, 256, 256, 8, false);
    if (status == cudaSuccess) status = cudaGraphInstantiate(&g->executable, g->graph, 0);
    if (status != cudaSuccess) delete g;
    else *out = g;
    return status;
}

extern "C" void ds_gpu_expert_graph_destroy(ExpertGraph* g) { delete g; }

extern "C" int ds_gpu_expert_graph_run(ExpertGraph* g, unsigned kind, unsigned dk,
    const uint8_t* gate, const uint8_t* up, const uint8_t* down, const void* x,
    float* hidden, void* z, float* out, const void* uses,
    unsigned rows, unsigned columns, unsigned n, bool tensor) {
    if (!rows || !columns || !n || rows % Q8Width || columns % Q8Width) return cudaErrorInvalidValue;
    auto status = g->prepare(kind, dk, gate, up, down, static_cast<const ExpertQ8Block*>(x),
        hidden, static_cast<ExpertQ8Block*>(z), out, static_cast<const PrefillExpertUse*>(uses),
        rows, columns, n, tensor);
    if (status != cudaSuccess) return status;
    return cudaGraphLaunch(g->executable, nullptr);
}
