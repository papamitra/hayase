// Synthetic chain of four MoE sublayers, no attention or SSD. Build with:
// nvcc -O3 -std=c++17 -arch=sm_121 tools/gb10_graph.cu -lcuda -o /tmp/graph
// Reuse the actual router, IQ1_S gate/up and IQ2_XXS down. Synthetic logits
// and the shared contributions are inputs. Never apply speculative cache
// touches from the first failed layer or from the discarded suffix.
#include "../gpu/backend.cu"
#include "gb10_route_plan.cuh"

namespace {
constexpr unsigned Depth = 4, D = 5120, H = 2304;
struct Journal {
    unsigned committed;
    unsigned ids[Depth][Top * Window];
};

__global__ void down_rows(const Plan *plan, const ExpertQ8Block *packed, float *parts) {
    if (plan->fallback)
        return;
    const auto &p = plan->pairs[blockIdx.y];
    if (!p.count)
        return;
    auto use = p.uses[0];
    use.token = p.hidden_slot;
    unsigned row = blockIdx.x * Q8Waves + threadIdx.x / 32;
    apply_expert_q8_pair<16, 256, 66, false>(p.down, nullptr, packed, parts, D, H, row,
                                             threadIdx.x % 32, false, use, use);
}

__global__ void commit_layer(const Plan *p, const Choice *choices, const float *parts,
                             const float *shared, float *state, Journal *log, unsigned layer) {
    if (p->fallback)
        return;
    unsigned row = blockIdx.y, j = row * D + blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (row + 1) * D)
        return;
    unsigned offset = row * Top;
    float sum = shared[j];
    for (unsigned r = 0; r < Top; ++r) {
        const auto &pair = p->pairs[offset + r];
        sum += pair.count ? parts[(row * (Top + 1) + r + 1) * D + j % D] : 0.f;
        if (blockIdx.x == 0 && threadIdx.x == 0)
            log->ids[layer][offset + r] = pair.count ? choices[offset + r].id : ~0u;
    }
    state[j] += sum;
    if (!j)
        log->committed = layer + 1;
}

struct Chain {
    unsigned n;
    const float *logits, *bias, *lut, *shared;
    Resident *table;
    Choice *choices;
    Plan *plan;
    Journal *log;
    float *state, *hidden, *parts;
    ExpertQ8Block *x, *q;

    void layer(cudaStream_t s, unsigned i, bool device) {
        if (device) {
            router_topk<false><<<n, RouterThreads, 0, s>>>(logits + i * n * Experts, bias,
                                                           reinterpret_cast<RouterChoice *>(choices),
                                                           Experts, Top);
            plan_routes<true><<<1, 32 * n, 0, s>>>(choices, table + i * Experts, lut, 5, plan);
        }
        quantize_expert_q8<true><<<dim3(D / 32 / Q8Waves, n), Threads, 0, s>>>(state, x, D / 32);
        consume<2><<<dim3(H / 2 / Q8Waves, n * Top), Threads, 0, s>>>(plan, x, hidden);
        quantize_expert_q8<true><<<dim3(H / 32 / Q8Waves, n * Top), Threads, 0, s>>>(hidden, q, H / 32);
        down_rows<<<dim3(D / Q8Waves, n * Top), Threads, 0, s>>>(plan, q, parts);
        commit_layer<<<dim3((D + 255) / 256, n), 256, 0, s>>>(plan, choices, parts, shared, state, log,
                                                              i);
        CHECK(cudaGetLastError());
    }
};
} // namespace

int main() {
    static_assert(D % (32 * Q8Waves) == 0 && H % (32 * Q8Waves) == 0);
    puts("Four MoE sublayers: sync_each_us sync_end_us graph_us");
    std::mt19937 gen(1214);
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::vector<float> lookup(End - First);
    for (unsigned j = First; j < End; j++) {
        float x;
        memcpy(&x, &j, 4);
        lookup[j - First] = correction(x);
    }
    Chain c{};
    c.lut = upload(lookup);
    c.bias = upload(std::vector<float>(Experts));
    std::vector<uint8_t> weights(2 * Matrix * 36), downs(D * H / 256 * 66 * 36);
    for (auto &v : weights)
        v = gen();
    for (auto &v : downs)
        v = gen();
    for (size_t i = 1; i < weights.size(); i += 50)
        weights[i] = 0x08;
    for (size_t i = 1; i < downs.size(); i += 66)
        downs[i] = 0x08;
    auto w = upload(weights), d = upload(downs);
    std::vector<Resident> table(Depth * Experts);
    for (unsigned i = 0; i < table.size(); i++) {
        auto slot = i % 36;
        table[i] = {w + 2 * slot * Matrix, w + (2 * slot + 1) * Matrix, d + slot * (D * H / 256 * 66)};
    }
    c.table = upload(table);
    c.choices = upload(std::vector<Choice>(Window * Top));
    c.plan = upload(std::vector<Plan>(1));
    c.log = upload(std::vector<Journal>(1));
    c.x = upload(std::vector<ExpertQ8Block>(D / 32 * Window));
    c.q = upload(std::vector<ExpertQ8Block>(H / 32 * Window * Top));
    c.hidden = upload(std::vector<float>(H * Window * Top));
    c.parts = upload(std::vector<float>(D * Window * (Top + 1)));
    std::vector<float> init(D * Window), scores(Depth * Experts * Window);
    for (auto &v : init)
        v = std::uniform_real_distribution<float>(-.1f, .1f)(gen);
    c.state = upload(init);
    c.shared = upload(init);
    for (unsigned i = 0; i < Depth * Window; i++) {
        for (unsigned j = 0; j < Experts; j++)
            scores[i * Experts + j] = .5f;
        for (unsigned j = 0; j < Top; j++)
            scores[i * Experts + (i * Top + j) % Experts] = 4.f - j * .25f;
    }
    auto z = upload(scores);
    c.logits = z;
    for (unsigned n : {2, 3, 6}) {
        c.n = n;
        auto reset = [&]() {
            CHECK(cudaMemcpyAsync(c.state, init.data(), n * D * 4, cudaMemcpyHostToDevice, stream));
            CHECK(cudaMemsetAsync(c.log, 0, sizeof(Journal), stream));
            CHECK(cudaMemsetAsync(c.plan, 0, sizeof(Plan), stream));
        };
        auto read = [&]() {
            Journal journal{};
            CHECK(cudaMemcpyAsync(&journal, c.log, sizeof(journal), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            return journal;
        };
        auto replay = [&](unsigned start) {
            std::vector<Choice> host(n * Top);
            for (unsigned i = start; i < Depth; i++) {
                for (unsigned t = 0; t < n; t++) {
                    auto f = scores.data() + (i * n + t) * Experts;
                    std::vector<Choice> a;
                    for (unsigned k = 0; k < Experts; k++)
                        a.push_back({k, f[k]});
                    std::partial_sort(a.begin(), a.begin() + Top, a.end(), [](auto x, auto y) {
                        return x.logit > y.logit || (x.logit == y.logit && x.id < y.id);
                    });
                    std::copy_n(a.begin(), Top, host.data() + t * Top);
                }
                auto plan = reference(host.data(), table.data() + i * Experts, n, 5);
                CHECK(cudaMemcpyAsync(c.choices, host.data(), host.size() * sizeof(Choice),
                                      cudaMemcpyHostToDevice, stream));
                CHECK(cudaMemcpyAsync(c.plan, &plan, sizeof(plan), cudaMemcpyHostToDevice, stream));
                c.layer(stream, i, false);
                CHECK(cudaStreamSynchronize(stream));
            }
        };
        auto result = [&]() {
            auto log = read();
            std::vector<float> out(n * D);
            CHECK(cudaMemcpy(out.data(), c.state, out.size() * 4, cudaMemcpyDeviceToHost));
            for (float v : out)
                if (!std::isfinite(v))
                    exit(2);
            return std::make_pair(log, out);
        };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        auto begin = Clock::now();
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (unsigned i = 0; i < Depth; i++)
            c.layer(stream, i, true);
        CHECK(cudaStreamEndCapture(stream, &graph));
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        double build = elapsed(begin);
        for (unsigned mode : {0, 1, 2}) {
            for (unsigned fail = 0; fail < (mode ? Depth : 1); fail++) {
                auto test = table;
                unsigned key = fail * n * Top;
                if (mode == 1)
                    test[fail * Experts + key] = {};
                if (mode == 2)
                    scores[fail * n * Experts + key + 1] = 4.f;
                CHECK(cudaMemcpy(c.table, test.data(), test.size() * sizeof(Resident),
                                 cudaMemcpyHostToDevice));
                CHECK(cudaMemcpy(z, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice));
                reset();
                replay(0);
                auto ref = result();
                reset();
                CHECK(cudaGraphLaunch(exec, stream));
                auto log = read();
                if (log.committed != (mode ? fail : Depth))
                    return 3;
                if (mode)
                    replay(log.committed);
                auto got = result();
                if (memcmp(&got.first, &ref.first, sizeof(log)) ||
                    memcmp(got.second.data(), ref.second.data(), n * D * 4))
                    return 4;
                if (mode == 2)
                    scores[fail * n * Experts + key + 1] = 3.75f;
            }
        }
        CHECK(cudaMemcpy(z, scores.data(), scores.size() * 4, cudaMemcpyHostToDevice));
        std::vector<double> samples[3];
        for (int j = 0; j < 54; j++)
            for (int k = 0; k < 3; k++) {
                int mode = (k + j) % 3;
                reset();
                CHECK(cudaStreamSynchronize(stream));
                auto start = Clock::now();
                if (mode == 2)
                    CHECK(cudaGraphLaunch(exec, stream));
                else
                    for (unsigned i = 0; i < Depth; i++) {
                        c.layer(stream, i, true);
                        if (mode == 0)
                            read();
                    }
                if (mode != 0)
                    read();
                if (j >= 3)
                    samples[mode].push_back(elapsed(start));
            }
        printf("n=%u replay_checks=9 build_us=%.1f", n, build);
        for (auto &v : samples) {
            std::sort(v.begin(), v.end());
            printf(" %.2f", v[v.size() / 2]);
        }
        puts("");
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
}
