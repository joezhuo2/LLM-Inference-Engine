#include "engine/runtime/weights.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "engine/core/clock.h"
#include "engine/loader/gguf_weights.h"
#include "engine/loader/mapped_file.h"
#include "engine/loader/safetensors.h"
#include "engine/loader/tensor_parallel.h"
#include "engine/runtime/pinned_buffer.h"
#include "engine/runtime/quantize.h"
#include "kernels/cuda_check.h"

namespace engine {

namespace {

struct Event {
    cudaEvent_t event;

    Event() { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    ~Event() { CUDA_CHECK(cudaEventDestroy(event)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

}  // namespace

UploadStats upload_weights(std::span<const std::byte> file, const WeightLayout& layout,
                           void* device, Stream stream, size_t chunk_bytes) {
    if (chunk_bytes == 0)
        throw std::invalid_argument("upload_weights: chunk_bytes must be positive");
    std::array<PinnedBuffer, 2> staging{PinnedBuffer(chunk_bytes), PinnedBuffer(chunk_bytes)};
    std::array<Event, 2> drained;
    auto* dst = static_cast<std::byte*>(device);

    UploadStats stats;
    const auto start = Clock::now();
    size_t chunk = 0;
    size_t staged = 0;
    uint64_t staged_dst = 0;
    const auto flush = [&] {
        if (staged == 0) return;
        CUDA_CHECK(cudaMemcpyAsync(dst + staged_dst, staging[chunk % 2].data(), staged,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(drained[chunk % 2].event, stream));
        ++chunk;
        staged = 0;
    };
    const CopyOp* previous = nullptr;
    for (const CopyOp& c : layout.copies) {
        if (previous && previous->name != c.name) flush();
        previous = &c;
        for (uint64_t off = 0; off < c.bytes;) {
            if (staged == chunk_bytes || staged_dst + staged != c.dst + off) flush();
            if (staged == 0) {
                CUDA_CHECK(cudaEventSynchronize(drained[chunk % 2].event));
                staged_dst = c.dst + off;
            }
            const size_t n = size_t(std::min<uint64_t>(chunk_bytes - staged, c.bytes - off));
            std::memcpy(static_cast<std::byte*>(staging[chunk % 2].data()) + staged,
                        file.data() + c.src + off, n);
            staged += n;
            off += n;
        }
        stats.bytes += c.bytes;
    }
    flush();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return stats;
}

namespace {

DeviceWeights load_gguf_weights(const std::filesystem::path& path, Stream stream) {
    const GgufModel model(path);
    DeviceWeights w;
    w.config = parse_gguf_config(model);
    const GgufWeights source = map_gguf_weights(model, w.config);
    w.layout = plan_weight_layout(w.config, source.header);
    w.buffer = DeviceBuffer(w.layout.total_bytes);

    WeightLayout direct, converted;
    for (CopyOp c : w.layout.copies) {
        if (c.src < source.converted_offset) {
            direct.copies.push_back(std::move(c));
        } else {
            c.src -= source.converted_offset;
            converted.copies.push_back(std::move(c));
        }
    }
    w.stats = upload_weights(model.file(0), direct, w.buffer.data(), stream);
    const UploadStats rest = upload_weights(source.converted, converted, w.buffer.data(), stream);
    w.stats.bytes += rest.bytes;
    w.stats.seconds += rest.seconds;
    w.weights = bind_weights(w.layout, w.buffer.data());
    return w;
}

DeviceWeights load_safetensors_weights(const std::filesystem::path& model_dir, Stream stream) {
    DeviceWeights w;
    w.config = load_config(model_dir / "config.json");
    const MappedFile file(model_dir / "model.safetensors");
    w.layout = plan_weight_layout(w.config, parse_safetensors_header(file.bytes()));
    w.buffer = DeviceBuffer(w.layout.total_bytes);
    w.stats = upload_weights(file.bytes(), w.layout, w.buffer.data(), stream);
    w.weights = bind_weights(w.layout, w.buffer.data());
    return w;
}

}  // namespace

DeviceWeights load_weights(const std::filesystem::path& model_dir, Stream stream,
                           DType matrix_dtype) {
    if (matrix_dtype != DType::BF16 && matrix_dtype != DType::F8E4M3)
        throw std::invalid_argument("load_weights: matrices can be BF16 or F8_E4M3");
    DeviceWeights w = is_gguf(model_dir) ? load_gguf_weights(model_dir, stream)
                                         : load_safetensors_weights(model_dir, stream);
    if (matrix_dtype == DType::F8E4M3) quantize_matrices(w, stream);
    return w;
}

DeviceWeights load_shard_weights(const std::filesystem::path& model_dir, int rank, int num_ranks,
                                 Stream stream) {
    DeviceWeights w;
    const ModelConfig config = load_config(model_dir / "config.json");
    w.config = shard_config(config, num_ranks);
    const MappedFile file(model_dir / "model.safetensors");
    w.layout = plan_shard_layout(config, parse_safetensors_header(file.bytes()), rank, num_ranks);
    w.buffer = DeviceBuffer(w.layout.total_bytes);
    w.stats = upload_weights(file.bytes(), w.layout, w.buffer.data(), stream);
    w.weights = bind_weights(w.layout, w.buffer.data());
    return w;
}

}  // namespace engine
