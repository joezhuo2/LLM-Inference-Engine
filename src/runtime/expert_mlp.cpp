#include "engine/runtime/expert_mlp.h"

#include <algorithm>

#include "engine/kernels/experts.h"
#include "engine/kernels/gemm.h"
#include "engine/kernels/swiglu.h"
#include "engine/model/expert_plan.h"
#include "kernels/cuda_check.h"

namespace engine {

namespace {

Tensor slice(DeviceBuffer& b, int64_t begin, int64_t rows, int64_t cols) {
    return Tensor(
        static_cast<std::byte*>(b.data()) + size_t(begin * cols) * dtype_size(DType::BF16),
        DType::BF16, {rows, cols});
}

DeviceBuffer bf16(int64_t rows, int64_t cols) {
    return DeviceBuffer(size_t(rows * cols) * dtype_size(DType::BF16));
}

}  // namespace

ExpertMlp::ExpertMlp(const ModelConfig& config, int64_t max_tokens)
    : hidden_(config.hidden),
      intermediate_(config.intermediate),
      experts_(config.experts),
      per_token_(config.experts_per_token) {
    const int64_t n = max_tokens * per_token_;
    host_ids_ = PinnedBuffer(size_t(n) * sizeof(int32_t));
    host_plan_ = PinnedBuffer(size_t(2 * n) * sizeof(int32_t));
    ids_ = DeviceBuffer(host_ids_.size());
    plan_ = DeviceBuffer(host_plan_.size());
    logits_ = bf16(max_tokens, experts_);
    weights_ = bf16(max_tokens, per_token_);
    in_ = bf16(n, hidden_);
    gate_up_ = bf16(n, 2 * intermediate_);
    act_ = bf16(n, intermediate_);
    out_ = bf16(n, hidden_);
}

void ExpertMlp::forward(const Tensor& out, const Tensor& x, const LayerWeights& w, Blas& blas,
                        Stream stream) {
    const int64_t t = x.shape[0], n = t * per_token_;
    const Tensor logits = slice(logits_, 0, t, experts_);
    const Tensor weights = slice(weights_, 0, t, per_token_);
    const Tensor ids(ids_.data(), DType::I32, {t, per_token_});
    gemm(blas, logits, x, w.router);
    route_topk(ids, weights, logits, stream);

    CUDA_CHECK(
        cudaMemcpyAsync(host_ids_.data(), ids.data, ids.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const ExpertPlan plan = plan_experts({static_cast<const int32_t*>(host_ids_.data()), size_t(n)},
                                         per_token_, experts_);
    auto* host = static_cast<int32_t*>(host_plan_.data());
    std::copy(plan.slots.begin(), plan.slots.end(),
              std::copy(plan.rows.begin(), plan.rows.end(), host));
    CUDA_CHECK(cudaMemcpyAsync(plan_.data(), host, size_t(2 * n) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    auto* device = static_cast<int32_t*>(plan_.data());

    gather_rows(slice(in_, 0, n, hidden_), x, Tensor(device, DType::I32, {n}), stream);
    const auto each_expert = [&](auto&& run) {
        for (int64_t e = 0; e < experts_; ++e) {
            const int64_t begin = plan.begin[size_t(e)], rows = plan.begin[size_t(e) + 1] - begin;
            if (rows > 0) run(w.experts[size_t(e)], begin, rows);
        }
    };
    each_expert([&](const ExpertWeights& e, int64_t begin, int64_t rows) {
        gemm(blas, slice(gate_up_, begin, rows, 2 * intermediate_),
             slice(in_, begin, rows, hidden_), e.wgu);
    });
    fast::swiglu(slice(act_, 0, n, intermediate_), slice(gate_up_, 0, n, 2 * intermediate_),
                 stream);
    each_expert([&](const ExpertWeights& e, int64_t begin, int64_t rows) {
        gemm(blas, slice(out_, begin, rows, hidden_), slice(act_, begin, rows, intermediate_),
             e.wdown);
    });
    combine_experts(out, slice(out_, 0, n, hidden_),
                    Tensor(device + n, DType::I32, {t, per_token_}), weights, stream);
}

}  // namespace engine
