#include "engine/runtime/paged_runner.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/kernels/add.h"
#include "engine/kernels/add_rmsnorm.h"
#include "engine/kernels/broadcast.h"
#include "engine/kernels/embedding.h"
#include "engine/kernels/flash_prefill.h"
#include "engine/kernels/fp8_kv.h"
#include "engine/kernels/gemm_fp8.h"
#include "engine/kernels/paged_attention_grouped.h"
#include "engine/kernels/paged_attention_split.h"
#include "engine/kernels/paged_attention_v2.h"
#include "engine/kernels/rmsnorm.h"
#include "engine/kernels/rope.h"
#include "engine/kernels/swiglu.h"
#include "engine/kernels/write_kv.h"
#include "engine/runtime/nvtx.h"
#include "engine/runtime/op_timer.h"
#include "engine/runtime/qk_norm.h"
#include "kernels/cuda_check.h"

namespace engine {

namespace {

constexpr size_t kWorkspaceBytes = size_t(32) << 20;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("PagedRunner: ") + what);
}

DeviceBuffer buffer(int64_t rows, int64_t cols, DType dtype) {
    return DeviceBuffer(size_t(rows * cols) * dtype_size(dtype));
}

Tensor view(DeviceBuffer& b, int64_t rows, int64_t cols) {
    return Tensor(b.data(), DType::BF16, {rows, cols});
}

}  // namespace

PagedRunner::PagedRunner(const ModelConfig& config, const ModelWeights& weights, KvCache& cache,
                         int64_t max_tokens, int64_t max_seqs, int64_t max_context, Stream stream)
    : config_(config),
      weights_(weights),
      cache_(&cache),
      max_tokens_(max_tokens),
      max_seqs_(max_seqs),
      max_context_(max_context),
      grouped_kernel_(config.head_dim % 16 == 0 && config.head_dim <= 128 &&
                      config.heads <= 32 * config.kv_heads),
      flash_prefill_(cache.dtype() == DType::BF16),
      stream_(stream),
      workspace_(kWorkspaceBytes),
      blas_(stream, workspace_.data(), workspace_.size()) {
    CUDA_CHECK(cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming));
    require(cache.layers() == config.layers, "the cache must have one K and V plane per layer");
    require(max_seqs > 0 && max_seqs <= max_tokens,
            "max_seqs must be positive and at most max_tokens");
    require(max_context > 0 && max_context <= config.max_positions,
            "max_context must be positive and at most max_positions");
    require(!config.qkv_bias || weights.lm_head.dtype == DType::BF16 ||
                2 * config.intermediate >= config.qkv_dim(),
            "FP8 weights with a QKV bias need 2 * intermediate of at least qkv_dim");
    max_blocks_ = (max_context + cache.block_size() - 1) / cache.block_size();
    const int64_t h = config.hidden;
    ints_ =
        buffer(1, (4 + max_blocks_) * max_tokens + (2 + max_blocks_) * max_seqs + 1, DType::I32);
    staging_ = PinnedBuffer(ints_.size());
    x_ = buffer(max_tokens, h, DType::BF16);
    norm_ = buffer(max_tokens, h, DType::BF16);
    qkv_ = buffer(max_tokens, config.qkv_dim(), DType::BF16);
    attn_ = buffer(max_tokens, h, DType::BF16);
    proj_ = buffer(max_tokens, h, DType::BF16);
    gate_up_ = buffer(max_tokens, 2 * int64_t(config.intermediate), DType::BF16);
    act_ = buffer(max_tokens, config.intermediate, DType::BF16);
    logits_ = buffer(max_seqs, config.vocab, DType::BF16);
    if (config.experts > 0) expert_mlp_ = ExpertMlp(config, max_tokens);
    scratch_ = buffer(kSplitAttentionBlocks, config.head_dim + 2, DType::F32);
}

void PagedRunner::set_flash_prefill(bool on) {
    require(!on || cache_->dtype() == DType::BF16, "flash prefill reads a BF16 cache only");
    flash_prefill_ = on;
}

Tensor PagedRunner::logits(int64_t rows) {
    require(rows > 0 && rows <= max_seqs_, "rows must be between 1 and max_seqs");
    return view(logits_, rows, config_.vocab);
}

PagedRunner::~PagedRunner() {
    if (staged_ != nullptr) cudaEventDestroy(staged_);
}

Tensor PagedRunner::forward(const PagedBatch& batch) {
    stage(batch);
    return run_staged(batch.num_tokens(), batch.num_seqs, batch.logit_rows);
}

void PagedRunner::stage(const PagedBatch& batch) {
    const NvtxRange range("stage");
    const int64_t t = batch.num_tokens();
    const int64_t s = batch.num_seqs;
    require(t > 0 && t <= max_tokens_, "the number of tokens must be between 1 and max_tokens");
    require(s >= 0 && s <= max_seqs_, "the number of sequences must be between 0 and max_seqs");
    require(batch.max_blocks == max_blocks_, "the block table width must equal max_blocks");
    require(int64_t(batch.positions.size()) == t && int64_t(batch.slot_mapping.size()) == t &&
                int64_t(batch.context_lens.size()) == t,
            "positions, slot_mapping and context_lens must have one entry per token");
    require(int64_t(batch.logit_rows.size()) == s, "logit_rows must have one entry per sequence");
    require(int64_t(batch.block_tables.size()) == t * max_blocks_,
            "block_tables must have max_blocks entries per token");
    for (const int32_t row : batch.logit_rows)
        require(row >= 0 && row < t, "a logit row is outside the batch");
    const int64_t chunks = flash_prefill_ ? batch.num_chunks() : 0;
    if (chunks > 0) {
        require(chunks <= max_seqs_, "the number of prefill chunks must be at most max_seqs");
        require(int64_t(batch.chunk_starts.size()) == chunks + 1,
                "chunk_starts must have one more entry than cached_lens");
        require(batch.chunk_starts.front() >= 0 && batch.chunk_starts.back() == t,
                "the prefill chunks must end at the last row");
        for (int64_t i = 0; i < chunks; ++i) {
            require(batch.chunk_starts[size_t(i)] < batch.chunk_starts[size_t(i) + 1],
                    "every prefill chunk must have at least one row");
            const int64_t cached = batch.cached_lens[size_t(i)];
            require(cached >= 0 && cached == batch.positions[size_t(batch.chunk_starts[size_t(i)])],
                    "cached_lens must equal the position of the chunk's first row");
        }
    }

    CUDA_CHECK(cudaEventSynchronize(staged_));
    chunks_ = chunks;
    decode_rows_ = chunks > 0 ? batch.decode_rows() : t;
    plan_ = attention_plan(std::span(batch.context_lens).first(size_t(decode_rows_)));
    auto* host = static_cast<int32_t*>(staging_.data());
    size_t at = 0;
    for (const std::vector<int32_t>* part :
         {&batch.token_ids, &batch.positions, &batch.slot_mapping, &batch.context_lens,
          &batch.block_tables}) {
        std::copy(part->begin(), part->end(), host + at);
        at += part->size();
    }
    if (chunks > 0) {
        at = std::copy(batch.chunk_starts.begin(), batch.chunk_starts.end(), host + at) - host;
        at = std::copy(batch.cached_lens.begin(), batch.cached_lens.end(), host + at) - host;
        for (int64_t i = 0; i < chunks; ++i) {
            const auto row =
                batch.block_tables.begin() + batch.chunk_starts[size_t(i)] * max_blocks_;
            at = std::copy(row, row + max_blocks_, host + at) - host;
        }
    }
    CUDA_CHECK(
        cudaMemcpyAsync(ints_.data(), host, at * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaEventRecord(staged_, stream_));
}

AttentionPlan PagedRunner::attention_plan(std::span<const int32_t> decode_context_lens) const {
    if (decode_context_lens.empty() || cache_->dtype() == DType::F8E4M3) return {};
    if (grouped_kernel_ && use_grouped_attention(decode_context_lens)) return {1, true};
    const int64_t longest =
        *std::max_element(decode_context_lens.begin(), decode_context_lens.end());
    return {attention_splits(int64_t(decode_context_lens.size()), config_.heads, longest), false};
}

Tensor PagedRunner::run_staged(int64_t t, int64_t s, std::span<const int32_t> logit_rows) {
    require(t > 0 && t <= max_tokens_, "the number of tokens must be between 1 and max_tokens");
    require(s >= 0 && s <= max_seqs_, "the number of sequences must be between 0 and max_seqs");
    const bool identity = logit_rows.empty() && s > 0;
    require(!identity || t == s, "without logit_rows every token must be its own sequence");
    require(identity || int64_t(logit_rows.size()) == s,
            "logit_rows must have one entry per sequence");
    for (const int32_t row : logit_rows)
        require(row >= 0 && row < t, "a logit row is outside the batch");

    auto* ints = static_cast<int32_t*>(ints_.data());
    const Tensor input_ids(ints, DType::I32, {t});
    const Tensor positions(ints + t, DType::I32, {t});
    const Tensor slots(ints + 2 * t, DType::I32, {t});

    const ModelConfig& c = config_;
    const auto eps = float(c.rms_eps);
    const Tensor x = view(x_, t, c.hidden);
    const Tensor norm = view(norm_, t, c.hidden);
    const Tensor qkv = view(qkv_, t, c.qkv_dim());
    const Tensor attn = view(attn_, t, c.hidden);
    const Tensor proj = view(proj_, t, c.hidden);
    const Tensor gate_up = view(gate_up_, t, 2 * int64_t(c.intermediate));
    const Tensor act = view(act_, t, c.intermediate);
    const int64_t chunks = chunks_;
    const int64_t d = chunks > 0 ? decode_rows_ : t;
    require(d <= t, "the staged batch has more decode rows than tokens");
    int32_t* extra = ints + (4 + max_blocks_) * t;
    const Tensor chunk_starts(extra, DType::I32, {chunks + 1});
    const Tensor cached_lens(extra + chunks + 1, DType::I32, {chunks});
    const Tensor chunk_tables(extra + 2 * chunks + 1, DType::I32, {chunks, max_blocks_});
    const Tensor decode_attn = view(attn_, d, c.hidden);
    const Tensor decode_qkv = view(qkv_, d, c.qkv_dim());
    const Tensor decode_lens(ints + 3 * t, DType::I32, {d});
    const Tensor decode_tables(ints + 4 * t, DType::I32, {d, max_blocks_});
    const int64_t splits = plan_.splits;
    const bool fp8 = cache_->dtype() == DType::F8E4M3;
    const KvScales scales = cache_->scales();
    const auto matmul = [&](const Tensor& y, const Tensor& in, const Tensor& w, const Tensor& scale,
                            const Tensor& bias = {}) {
        if (w.dtype == DType::BF16) return gemm(blas_, y, in, w, bias);
        gemm_fp8(y, in, w, scale, stream_);
        if (!bias.data) return;
        const Tensor rows = view(gate_up_, y.shape[0], y.shape[1]);
        naive::broadcast_row(rows, bias, stream_);
        naive::add(y, y, rows, stream_);
    };
    const Tensor scratch(scratch_.data(), DType::F32, {d, c.heads, splits, c.head_dim + 2});

    const auto timed = [this](const char* name, auto&& body) {
        ranged(name, body);
        if (timer_) timer_->mark(name);
    };
    if (timer_) timer_->start();

    timed("embedding", [&] { fast::embedding(x, input_ids, weights_.embed, stream_); });
    for (int i = 0; i < c.layers; ++i) {
        char name[24];
        std::snprintf(name, sizeof name, "layer %d", i);
        const NvtxRange layer_range(name);
        const LayerWeights& w = weights_.layers[size_t(i)];
        if (i == 0) timed("norm1", [&] { naive::rmsnorm(norm, x, w.ln1, eps, stream_); });
        timed("qkv", [&] { matmul(qkv, norm, w.wqkv, w.wqkv_scale, w.bqkv); });
        if (c.qk_norm) timed("qk_norm", [&] { normalize_qk(qkv, w, c, attn, proj, stream_); });
        timed("rope", [&] {
            fast::rope(qkv, positions, c.heads, c.kv_heads, float(c.rope_theta), stream_);
        });
        timed("write_kv", [&] {
            if (fp8)
                write_kv_fp8(cache_->k(i), cache_->v(i), qkv, slots, scales.k, scales.v, stream_);
            else
                write_kv(cache_->k(i), cache_->v(i), qkv, slots, stream_);
        });
        timed("attention", [&] {
            if (fp8)
                paged_attention_decode_fp8(decode_attn, decode_qkv, cache_->k(i), cache_->v(i),
                                           decode_tables, decode_lens, scales.k, scales.v, stream_);
            else if (d > 0 && plan_.grouped)
                paged_attention_decode_grouped(decode_attn, decode_qkv, cache_->k(i), cache_->v(i),
                                               decode_tables, decode_lens, stream_);
            else if (d > 0 && splits == 1)
                paged_attention_decode_v2(decode_attn, decode_qkv, cache_->k(i), cache_->v(i),
                                          decode_tables, decode_lens, stream_);
            else if (d > 0)
                paged_attention_decode_split(decode_attn, decode_qkv, cache_->k(i), cache_->v(i),
                                             decode_tables, decode_lens, scratch, stream_);
            if (chunks > 0)
                flash_attention_prefill(attn, qkv, cache_->k(i), cache_->v(i), chunk_tables,
                                        chunk_starts, cached_lens, stream_);
        });
        timed("o_proj", [&] { matmul(proj, attn, w.wo, w.wo_scale); });
        timed("add1_norm2", [&] { fast::add_rmsnorm(x, norm, x, proj, w.ln2, eps, stream_); });
        if (c.experts > 0) {
            timed("experts", [&] { expert_mlp_.forward(proj, norm, w, blas_, stream_); });
        } else {
            timed("gate_up", [&] { matmul(gate_up, norm, w.wgu, w.wgu_scale); });
            timed("swiglu", [&] { fast::swiglu(act, gate_up, stream_); });
            timed("down", [&] { matmul(proj, act, w.wdown, w.wdown_scale); });
        }
        if (i + 1 < c.layers) {
            const Tensor& next_ln1 = weights_.layers[size_t(i) + 1].ln1;
            timed("add2_norm1",
                  [&] { fast::add_rmsnorm(x, norm, x, proj, next_ln1, eps, stream_); });
        } else {
            timed("add2", [&] { naive::add(x, x, proj, stream_); });
        }
    }

    if (s == 0) return Tensor(logits_.data(), DType::BF16, {0, c.vocab});

    Tensor last(x_.data(), DType::BF16, {s, c.hidden});
    if (!identity) {
        const size_t row_bytes = size_t(c.hidden) * dtype_size(DType::BF16);
        for (int64_t i = 0; i < s; ++i) {
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(attn_.data()) + size_t(i) * row_bytes,
                static_cast<std::byte*>(x_.data()) + size_t(logit_rows[size_t(i)]) * row_bytes,
                row_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
        last = Tensor(attn_.data(), DType::BF16, {s, c.hidden});
    }
    const Tensor last_norm(norm_.data(), DType::BF16, {s, c.hidden});
    timed("final_norm",
          [&] { naive::rmsnorm(last_norm, last, weights_.final_norm, eps, stream_); });
    const Tensor out = logits(s);
    timed("lm_head", [&] { matmul(out, last_norm, weights_.lm_head, weights_.lm_head_scale); });
    return out;
}

}  // namespace engine
