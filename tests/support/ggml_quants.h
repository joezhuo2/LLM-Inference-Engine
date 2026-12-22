#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "engine/loader/gguf.h"

namespace engine::test {

inline float from_f16(uint16_t bits) {
    const int exponent = (bits >> 10) & 31, mantissa = bits & 1023;
    const float size = exponent == 0 ? std::ldexp(float(mantissa), -24)
                                     : std::ldexp(float(1024 + mantissa), exponent - 25);
    return bits >> 15 ? -size : size;
}

inline float f16_at(const uint8_t* p) {
    uint16_t bits;
    std::memcpy(&bits, p, sizeof bits);
    return from_f16(bits);
}

inline std::vector<size_t> f16_offsets(GgmlType type) {
    switch (type) {
        case GgmlType::Q8_0:
            return {0};
        case GgmlType::Q2_K:
            return {80, 82};
        case GgmlType::Q3_K:
            return {108};
        case GgmlType::Q5_K:
            return {0, 2};
        default:
            throw std::invalid_argument("f16_offsets: unsupported type");
    }
}

struct QuantWeight {
    float scaled = 0.0f;
    float min = 0.0f;

    float value() const { return scaled - min; }
};

inline QuantWeight quant_weight(GgmlType type, const uint8_t* block, int i) {
    switch (type) {
        case GgmlType::Q8_0:
            return {f16_at(block) * float(int8_t(block[2 + i])), 0.0f};
        case GgmlType::Q2_K: {
            const uint8_t scale = block[i / 16];
            const uint8_t packed = block[16 + i / 128 * 32 + i % 32];
            const int q = packed >> (2 * (i % 128 / 32)) & 3;
            return {f16_at(block + 80) * float(scale & 15) * float(q),
                    f16_at(block + 82) * float(scale >> 4)};
        }
        case GgmlType::Q3_K: {
            const int low = block[32 + i / 128 * 32 + i % 32] >> (2 * (i % 128 / 32)) & 3;
            const int high = block[i % 32] >> (i / 32) & 1;
            const int group = i / 16;
            const uint8_t* scales = block + 96;
            const int scale_low = scales[group % 8] >> (4 * (group / 8)) & 15;
            const int scale_high = scales[8 + group % 4] >> (2 * (group / 4)) & 3;
            const int scale = (scale_low | scale_high << 4) - 32;
            return {f16_at(block + 108) * float(scale) * float(low + 4 * high - 4), 0.0f};
        }
        case GgmlType::Q5_K: {
            const uint8_t low = block[48 + i / 64 * 32 + i % 32];
            const int half = i % 64 / 32;
            const int high = block[16 + i % 32] >> (2 * (i / 64) + half) & 1;
            const int q = (low >> (4 * half) & 15) | high << 4;
            const uint8_t* s = block + 4;
            const int g = i / 32;
            const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | (s[g - 4] >> 6) << 4;
            const int min = g < 4 ? s[g + 4] & 63 : s[g + 4] >> 4 | (s[g] >> 6) << 4;
            return {f16_at(block) * float(scale) * float(q), f16_at(block + 2) * float(min)};
        }
        default:
            throw std::invalid_argument("quant_weight: unsupported type");
    }
}

inline std::vector<uint8_t> random_blocks(GgmlType type, int64_t blocks, uint32_t seed,
                                          int smallest_exponent = 5, int largest_exponent = 9) {
    std::mt19937 rng(seed);
    const auto size = size_t(ggml_block(type).bytes);
    std::vector<uint8_t> out(size_t(blocks) * size);
    for (uint8_t& b : out) b = uint8_t(rng());
    for (size_t at = 0; at < out.size(); at += size) {
        for (const size_t offset : f16_offsets(type)) {
            const uint32_t span = uint32_t(largest_exponent - smallest_exponent + 1);
            const uint32_t exponent = uint32_t(smallest_exponent) + rng() % span;
            const auto bits = uint16_t((rng() & 0x83FF) | exponent << 10);
            std::memcpy(&out[at + offset], &bits, sizeof bits);
        }
    }
    return out;
}

}  // namespace engine::test
