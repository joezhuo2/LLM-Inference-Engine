#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "engine/kernels/gemm.h"
#include "engine/kernels/gemm_fp8.h"
#include "engine/runtime/device_buffer.h"

using namespace engine;

namespace {

struct Shape {
    const char* name;
    int64_t out, in;
    int per_step;
};

template <class F>
float timeit(F f) {
    constexpr int kWarmup = 5, kRuns = 40;
    std::vector<float> ms;
    for (int i = 0; i < kWarmup + kRuns; ++i) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        f();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float took = 0.0f;
        cudaEventElapsedTime(&took, start, stop);
        if (i >= kWarmup) ms.push_back(took);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1000.0f;
}

}  // namespace

int main(int argc, char** argv) {
    const Shape shapes[] = {{"qkv", 2560, 2048, 22},
                            {"o", 2048, 2048, 22},
                            {"gate_up", 11264, 2048, 22},
                            {"down", 2048, 5632, 22},
                            {"lm_head", 32000, 2048, 1}};
    std::vector<int64_t> rows;
    for (int i = 1; i < argc; ++i) rows.push_back(atoi(argv[i]));
    if (rows.empty()) rows = {1, 2, 4, 8, 16, 32, 64, 256, 512};

    DeviceBuffer workspace(size_t(32) << 20);
    const Blas blas(nullptr, workspace.data(), workspace.size());
    for (const int64_t b : rows) {
        double bf16_step = 0.0, fp8_step = 0.0;
        for (const Shape& s : shapes) {
            DeviceBuffer x(size_t(b * s.in * 2)), y(size_t(b * s.out * 2));
            DeviceBuffer w16(size_t(s.out * s.in * 2)), w8(size_t(s.out * s.in));
            DeviceBuffer scale(size_t(s.out * 4));
            for (DeviceBuffer* d : {&x, &y, &w16, &w8, &scale}) cudaMemset(d->data(), 0, d->size());
            const Tensor Tx(x.data(), DType::BF16, {b, s.in}),
                Ty(y.data(), DType::BF16, {b, s.out});
            const Tensor T16(w16.data(), DType::BF16, {s.out, s.in});
            const Tensor T8(w8.data(), DType::F8E4M3, {s.out, s.in});
            const Tensor Ts(scale.data(), DType::F32, {s.out});
            const float bf16 = timeit([&] { gemm(blas, Ty, Tx, T16); });
            const float fp8 = timeit([&] { gemm_fp8(Ty, Tx, T8, Ts, nullptr); });
            bf16_step += double(bf16) * s.per_step;
            fp8_step += double(fp8) * s.per_step;
            printf("rows %3ld %-8s bf16 %9.1f us  fp8 %9.1f us  %.2fx  fp8 reads %5.0f GB/s\n",
                   long(b), s.name, bf16, fp8, bf16 / fp8,
                   double(s.out * s.in) / double(fp8) / 1e3);
        }
        printf("rows %3ld step     bf16 %9.2f ms  fp8 %9.2f ms  %.2fx\n", long(b), bf16_step / 1e3,
               fp8_step / 1e3, bf16_step / fp8_step);
    }
}
