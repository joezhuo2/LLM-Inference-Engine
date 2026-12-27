#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "engine/runtime/kv_cache.h"
#include "engine/runtime/paged_runner.h"
#include "engine/runtime/weights.h"
#include "engine/tokenizer/tokenizer.h"

using namespace engine;

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: perplexity <model dir> <bf16|fp8> <text file> [windows]\n");
        return 2;
    }
    constexpr int kWindow = 512;
    const DType dtype = std::string(argv[2]) == "fp8" ? DType::F8E4M3 : DType::BF16;
    std::ifstream file(argv[3], std::ios::binary);
    if (!file) throw std::runtime_error(std::string("cannot open ") + argv[3]);
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    const Tokenizer tokenizer(tokenizer_file(argv[1]));
    const auto ids = tokenizer.encode(text, false);
    int windows = int(ids.size() / (kWindow - 1));
    if (argc > 4) windows = std::min(windows, atoi(argv[4]));

    const DeviceWeights w = load_weights(argv[1], nullptr, dtype);
    KvCache cache(w.config, kWindow / 16 + 1, 16);
    PagedRunner runner(w.config, w.weights, cache, kWindow, kWindow, kWindow, nullptr);
    PagedBatch batch;
    batch.prefill = true;
    batch.num_seqs = kWindow;
    batch.max_blocks = runner.max_blocks();
    batch.chunk_starts = {0, kWindow};
    batch.cached_lens = {0};
    for (int i = 0; i < kWindow; ++i) {
        batch.positions.push_back(i);
        batch.slot_mapping.push_back(16 + i);
        batch.context_lens.push_back(i + 1);
        batch.logit_rows.push_back(i);
        for (int b = 0; b < int(batch.max_blocks); ++b) batch.block_tables.push_back(1 + b);
    }
    const int64_t vocab = w.config.vocab;
    std::vector<uint16_t> logits(size_t(kWindow * vocab));
    std::vector<double> loss(size_t(windows) * kWindow, 0.0);
    for (int n = 0; n < windows; ++n) {
        const auto first = ids.begin() + int64_t(n) * (kWindow - 1);
        batch.token_ids.assign(1, w.config.bos_id);
        batch.token_ids.insert(batch.token_ids.end(), first, first + kWindow - 1);
        const Tensor out = runner.forward(batch);
        if (cudaMemcpy(logits.data(), out.data, out.bytes(), cudaMemcpyDeviceToHost) != cudaSuccess)
            throw std::runtime_error("cannot read the logits");
        const int threads = std::max(1, int(std::thread::hardware_concurrency()));
        std::vector<std::jthread> pool;
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (int i = t; i + 1 < kWindow; i += threads) {
                    const uint16_t* row = &logits[size_t(i * vocab)];
                    const auto at = [&](int64_t v) {
                        return std::bit_cast<float>(uint32_t(row[v]) << 16);
                    };
                    float top = at(0);
                    for (int64_t v = 1; v < vocab; ++v) top = std::max(top, at(v));
                    double sum = 0.0;
                    for (int64_t v = 0; v < vocab; ++v) sum += std::exp(at(v) - top);
                    loss[size_t(n) * kWindow + size_t(i)] =
                        std::log(sum) + top - at(batch.token_ids[size_t(i) + 1]);
                }
            });
    }
    double total = 0.0;
    for (const double l : loss) total += l;
    const double tokens = double(windows) * (kWindow - 1);
    printf("%s %s: %d windows of %d, %.0f tokens scored, mean loss %.5f, perplexity %.4f\n",
           argv[1], argv[2], windows, kWindow, tokens, total / tokens, std::exp(total / tokens));
}
