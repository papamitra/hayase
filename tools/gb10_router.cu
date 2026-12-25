// Synthetic DS41 decode experiment. Build the CUDA backend first, then:
// nvcc -O3 -std=c++17 -arch=sm_121 tools/gb10_router.cu -L"$libdir" \
//   -linference_packed_gpu -o /tmp/router && LD_LIBRARY_PATH="$libdir" /tmp/router
// libdir contains the matching libinference_packed_gpu.so.
#include "gb10_route_plan.cuh"

extern "C" int ds_gpu_router_topk_batch(const float*, const float*, void*, unsigned, unsigned, unsigned);
extern "C" int ds_gpu_batched_expert_q8(unsigned, const void*, unsigned, const void*,
                                        float*, unsigned, unsigned, bool, bool);
int main() {
    std::mt19937 rng(42);
    auto begin = Clock::now();
    std::vector<float> table(End - First);
    for (unsigned bits = First; bits < End; ++bits) {
        float x;
        memcpy(&x, &bits, sizeof(x));
        table[bits - First] = correction(x);
    }
    auto lut = upload(table);
    printf("lut_mib=%zu setup_ms=%.2f\n", table.size() * 4 >> 20, elapsed(begin) / 1000);
    std::vector<uint8_t> weights(Matrix * 3 * 36);
    for (auto& b : weights) b = rng();
    for (unsigned i = 1; i < weights.size(); i += 50) weights[i] = 0x1c;
    auto w = upload(weights);
    std::vector<Resident> resident(Experts);
    for (unsigned i = 0; i < Experts; ++i) {
        auto base = w + i % 36 * 3 * Matrix;
        resident[i] = {base, base + Matrix, base + 2 * Matrix};
    }
    auto cache = upload(resident);
    std::vector<ExpertQ8Block> x(5120 / 32 * Window);
    for (auto& q : x) {
        q.scale = 0.0007f;
        for (auto& v : q.values) v = rng();
    }
    auto input = upload(x);
    std::vector<Choice> c(Window * Top);
    auto choices = upload(c);
    auto plan = upload(std::vector<Plan>(1));
    Plan got;
    unsigned native_diff = 0, tested = 0;
    for (unsigned j = 0; j < 1024; ++j) {
        for (unsigned i = 0; i < c.size(); ++i) {
            unsigned bits = First + rng() % (End - First);
            float x;
            memcpy(&x, &bits, sizeof(x));
            c[i] = {i, j == 0 ? 1.f : (rng() % 2 ? x : -x)};
        }
        unsigned limit = j % 2 ? 6 : 4;
        auto ref = reference(c.data(), resident.data(), Window, limit);
        CHECK(cudaMemcpy(choices, c.data(), c.size() * sizeof(Choice), cudaMemcpyHostToDevice));
        for (bool exact : {false, true}) {
            if (exact) plan_routes<true><<<1,32 * Window>>>(choices, cache, lut, limit, plan);
            else plan_routes<false><<<1,32 * Window>>>(choices, cache, lut, limit, plan);
            CHECK(cudaMemcpy(&got, plan, sizeof(got), cudaMemcpyDeviceToHost));
            if (got.fallback) return 3;
            for (unsigned i = 0; i < c.size(); ++i) {
                auto& a = got.pairs[i];
                auto& b = ref.pairs[i];
                if (exact && (a.gate != b.gate || a.up != b.up || a.down != b.down ||
                    a.count != b.count || a.hidden_slot != b.hidden_slot ||
                    memcmp(a.uses, b.uses, sizeof(PrefillExpertUse)))) return 4;
                if (!exact) native_diff += a.uses[0].scale != b.uses[0].scale;
            }
        }
        tested += c.size();
    }
    printf("routes=%u native_scale_diff=%u lut_diff=0\n", tested, native_diff);
    constexpr unsigned bytes = 2304 * Window * Top * sizeof(float);
    auto out = upload(std::vector<float>(bytes / sizeof(float)));
    std::vector<uint8_t> a(bytes), b(bytes);
    for (unsigned reason : {1, 2, 4}) {
        auto bad = c;
        if (reason == 1) bad[Top].id = ~0u;
        if (reason == 2) {
            Resident empty{};
            CHECK(cudaMemcpy(cache + 1, &empty, sizeof(empty), cudaMemcpyHostToDevice));
        }
        if (reason == 4) bad.back().logit = 0;
        CHECK(cudaMemcpy(choices, bad.data(), bad.size() * sizeof(Choice), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(plan, 0, sizeof(Plan)));
        plan_routes<true><<<1,32 * Window>>>(choices, cache, lut, 4, plan);
        consume<1><<<dim3(2304 / Q8Waves, Window * Top), Threads>>>(plan, input, out);
        CHECK(cudaMemcpy(&got, plan, sizeof(got), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(a.data(), out, bytes, cudaMemcpyDeviceToHost));
        if (got.fallback != reason || a != b) return 5;
        CHECK(cudaMemcpy(cache, resident.data(), Experts * sizeof(Resident), cudaMemcpyHostToDevice));
    }
    std::vector<float> logits(Window * Experts);
    for (auto& v : logits) v = std::uniform_real_distribution<float>(-4, 4)(rng);
    auto z = upload(logits), bias = upload(std::vector<float>(Experts));
    puts("tokens limit host_us device1_us device2_us device4_us host2_us (top-k through gate/up, all hits)");
    for (unsigned n : {1, 2, 6}) for (unsigned limit : {4, 6}) {
        auto run = [&](unsigned device) {
            if (ds_gpu_router_topk_batch(z, bias, choices, Experts, Top, n)) exit(6);
            if (device > 0 && device < 4) {
                CHECK(cudaMemsetAsync(plan, 0, sizeof(unsigned)));
                plan_routes<true><<<1,32 * n>>>(choices, cache, lut, limit, plan);
                dim3 grid(2304 / Q8Waves, n * Top);
                if (device == 1) consume<1><<<grid, Threads>>>(plan, input, out);
                grid.x /= 2;
                if (device == 2) consume<2><<<grid, Threads>>>(plan, input, out);
                grid.x /= 2;
                if (device == 3) consume<4><<<grid, Threads>>>(plan, input, out);
            } else {
                CHECK(cudaMemcpy(c.data(), choices, n * Top * sizeof(Choice), cudaMemcpyDeviceToHost));
                auto ref = reference(c.data(), resident.data(), n, limit);
                unsigned count = 0;
                for (unsigned i = 0; i < n * Top; ++i)
                    if (ref.pairs[i].count) ref.pairs[count++] = ref.pairs[i];
                if (device == 4) {
                    Q8ExpertBatch batch{};
                    std::copy_n(ref.pairs, count, batch.pairs);
                    consume<2><<<dim3(2304 / (2 * Q8Waves), count), Threads>>>(batch, input, out);
                } else if (ds_gpu_batched_expert_q8(19, ref.pairs, count, input, out, 2304, 5120, false, false)) exit(7);
            }
            CHECK(cudaDeviceSynchronize());
        };
        CHECK(cudaMemset(out, 0, bytes));
        run(false);
        CHECK(cudaMemcpy(a.data(), out, bytes, cudaMemcpyDeviceToHost));
        for (unsigned i : {1, 2, 3, 4}) {
            CHECK(cudaMemset(out, 0, bytes));
            run(i);
            CHECK(cudaMemcpy(b.data(), out, bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(&got, plan, sizeof(got), cudaMemcpyDeviceToHost));
            if (got.fallback || a != b) return 8;
        }
        double times[5][51];
        for (unsigned j = 0; j < 51; ++j) for (unsigned k : {0, 1, 2, 3, 4}) {
            unsigned which = (j + k) % 5;
            begin = Clock::now();
            run(which);
            times[which][j] = elapsed(begin);
        }
        printf("%u %u", n, limit);
        for (auto& t : times) {
            std::sort(t, t + 51);
            printf(" %.2f", t[25]);
        }
        puts("");
    }
}
