#include "engine/runtime/qk_norm.h"

#include "engine/kernels/rmsnorm.h"
#include "kernels/cuda_check.h"

namespace engine {

void normalize_qk(const Tensor& qkv, const LayerWeights& w, const ModelConfig& c, const Tensor& in,
                  const Tensor& out, Stream stream) {
    const size_t size = dtype_size(DType::BF16);
    const size_t pitch = size_t(qkv.shape[1]) * size;
    const auto rows = size_t(qkv.shape[0]);
    const auto normalize = [&](int64_t begin, int64_t width, const Tensor& weight) {
        auto* part = static_cast<std::byte*>(qkv.data) + size_t(begin) * size;
        const size_t bytes = size_t(width) * size;
        const Tensor from(in.data, DType::BF16, {qkv.shape[0], width});
        const Tensor to(out.data, DType::BF16, {qkv.shape[0], width});
        CUDA_CHECK(cudaMemcpy2DAsync(from.data, bytes, part, pitch, bytes, rows,
                                     cudaMemcpyDeviceToDevice, stream));
        naive::rmsnorm(to, from, weight, float(c.rms_eps), stream);
        CUDA_CHECK(cudaMemcpy2DAsync(part, pitch, to.data, bytes, bytes, rows,
                                     cudaMemcpyDeviceToDevice, stream));
    };
    normalize(0, c.q_dim(), w.q_norm);
    normalize(c.q_dim(), c.kv_dim(), w.k_norm);
}

}  // namespace engine
