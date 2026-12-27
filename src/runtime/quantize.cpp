#include "engine/runtime/quantize.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

#include "engine/core/clock.h"
#include "engine/runtime/weights.h"
#include "kernels/cuda_check.h"

namespace engine {

namespace {

constexpr float kFp8Max = 448.0f;

float from_bf16(uint16_t bits) {
    return std::bit_cast<float>(uint32_t(bits) << 16);
}

uint8_t to_e4m3(float v) {
    constexpr float kSubnormalUlp = 24576.0f;
    const auto bits = std::bit_cast<uint32_t>(v);
    const uint32_t mag = bits & 0x7FFFFFFF;
    const uint32_t normal = ((mag + 0x7FFFF + ((mag >> 20) & 1)) >> 20) - (120u << 3);
    const uint32_t subnormal = std::bit_cast<uint32_t>(std::bit_cast<float>(mag) + kSubnormalUlp) -
                               std::bit_cast<uint32_t>(kSubnormalUlp);
    const uint32_t code = mag < std::bit_cast<uint32_t>(0x1p-6f) ? subnormal : normal;
    return uint8_t(std::min(code, 0x7Eu) | (bits >> 24 & 0x80));
}

struct Move {
    Tensor* tensor;
    Tensor* scale;
    uint64_t dst, scale_dst;
};

}  // namespace

void quantize_rows_fp8(const uint16_t* bf16, int64_t rows, int64_t cols, uint8_t* fp8,
                       float* row_scale) {
    const auto work = [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            const uint16_t* in = bf16 + r * cols;
            float largest = 0.0f;
            for (int64_t c = 0; c < cols; ++c)
                largest = std::max(largest, std::fabs(from_bf16(in[c])));
            const float scale = largest > 0.0f ? largest / kFp8Max : 1.0f;
            row_scale[r] = scale;
            for (int64_t c = 0; c < cols; ++c)
                fp8[r * cols + c] = to_e4m3(from_bf16(in[c]) / scale);
        }
    };
    const int64_t threads = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, rows);
    std::vector<std::jthread> pool;
    for (int64_t t = 0; t < threads; ++t)
        pool.emplace_back(work, rows * t / threads, rows * (t + 1) / threads);
}

void quantize_matrices(DeviceWeights& w, Stream stream) {
    if (w.config.experts > 0)
        throw std::invalid_argument("FP8 weights: a mixture of experts is not supported");
    const auto start = Clock::now();
    std::vector<std::byte> host(w.buffer.size());
    CUDA_CHECK(
        cudaMemcpyAsync(host.data(), w.buffer.data(), host.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto* base = static_cast<const std::byte*>(w.buffer.data());

    uint64_t end = 0;
    const auto place = [&](uint64_t bytes) {
        const uint64_t at = (end + kWeightAlignment - 1) / kWeightAlignment * kWeightAlignment;
        end = at + bytes;
        return at;
    };
    std::vector<Move> moves;
    const auto keep = [&](Tensor& t) {
        if (t.data) moves.push_back({&t, nullptr, place(t.bytes()), 0});
    };
    const auto shrink = [&](Tensor& t, Tensor& scale) {
        scale.dtype = DType::F32;
        scale.ndim = 1;
        scale.shape[0] = t.shape[0];
        const uint64_t at = place(uint64_t(t.numel()));
        moves.push_back({&t, &scale, at, place(scale.bytes())});
    };
    ModelWeights& m = w.weights;
    keep(m.embed);
    for (LayerWeights& l : m.layers) {
        for (Tensor* t : {&l.ln1, &l.ln2, &l.bqkv, &l.q_norm, &l.k_norm}) keep(*t);
        shrink(l.wqkv, l.wqkv_scale);
        shrink(l.wo, l.wo_scale);
        shrink(l.wgu, l.wgu_scale);
        shrink(l.wdown, l.wdown_scale);
    }
    keep(m.final_norm);
    shrink(m.lm_head, m.lm_head_scale);

    std::vector<std::byte> image(end);
    for (const Move& v : moves) {
        const std::byte* src = host.data() + (static_cast<const std::byte*>(v.tensor->data) - base);
        if (v.scale)
            quantize_rows_fp8(reinterpret_cast<const uint16_t*>(src), v.tensor->shape[0],
                              v.tensor->shape[1], reinterpret_cast<uint8_t*>(&image[v.dst]),
                              reinterpret_cast<float*>(&image[v.scale_dst]));
        else
            std::copy_n(src, v.tensor->bytes(), &image[v.dst]);
    }
    std::vector<std::byte>().swap(host);

    w.buffer = DeviceBuffer();
    w.buffer = DeviceBuffer(end);
    w.layout = {};
    w.layout.total_bytes = end;
    w.layout.copies.push_back({"fp8 image", 0, 0, end, {int64_t(end)}});
    upload_weights(image, w.layout, w.buffer.data(), stream);
    auto* device = static_cast<std::byte*>(w.buffer.data());
    for (const Move& v : moves) {
        v.tensor->data = device + v.dst;
        if (!v.scale) continue;
        v.tensor->dtype = DType::F8E4M3;
        v.scale->data = device + v.scale_dst;
    }
    w.stats.bytes = end;
    w.stats.seconds += std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace engine
