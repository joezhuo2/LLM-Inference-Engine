#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/loader/gguf.h"
#include "engine/loader/mapped_file.h"
#include "engine/model/deepseek_config.h"
#include "engine/model/engram.h"
#include "support/temp_file.h"

using engine::decode_iq4_nl;
using engine::DeepseekConfig;
using engine::engram_rows;
using engine::read_engram_rows;

namespace {

using Rows = std::vector<int64_t>;
using Tokens = std::vector<int32_t>;
using Bytes = std::vector<std::byte>;

constexpr int64_t kRowBytes = 144;
constexpr int64_t kRowElements = 256;

DeepseekConfig small_config() {
    DeepseekConfig c;
    c.engram_layers = {1, 3};
    c.engram_max_ngram = 3;
    c.engram_heads = 2;
    c.engram_pad_id = 2;
    c.engram_multipliers = {1000003, 777777777777777777,  9000000000000000001,
                            31,      8888888888888888881, 5555555555555555557};
    c.engram_head_sizes = {11, 13, 17, 19, 23, 29, 31, 37};
    c.engram_head_offsets = {0, 11, 24, 41, 60, 83, 112, 143};
    c.engram_token_map = {0, 1, 2, 3, 4, 1, 5, 6};
    return c;
}

Bytes random_table(int64_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    Bytes out(size_t(rows * kRowBytes));
    for (std::byte& b : out) b = std::byte(rng());
    for (size_t at = 0; at < out.size(); at += 18) {
        const auto scale = uint16_t((rng() & 0x83FF) | (5 + rng() % 5) << 10);
        std::memcpy(&out[at], &scale, sizeof scale);
    }
    return out;
}

std::vector<float> decoded_rows(std::span<const std::byte> table, const Rows& rows) {
    std::vector<float> out;
    for (const int64_t r : rows) {
        std::vector<float> row(static_cast<size_t>(kRowElements));
        decode_iq4_nl(table.subspan(size_t(r * kRowBytes), size_t(kRowBytes)), row);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

std::vector<float> read_rows(std::span<const std::byte> table, const Rows& rows) {
    std::vector<float> out(rows.size() * size_t(kRowElements), -1.0f);
    read_engram_rows(table, kRowElements, rows, out);
    return out;
}

}  // namespace

TEST(EngramRows, MatchesLlamaCppOnASmallConfig) {
    const DeepseekConfig c = small_config();
    const Tokens tokens{3, 7, 4, 1, 6, 3, 7, 4};
    EXPECT_EQ(engram_rows(c, 0, tokens, 0),
              (Rows{7, 18, 28, 53, 8, 17, 31, 59, 2, 13, 27, 58, 2, 15, 34, 42,
                    7, 17, 27, 53, 2, 17, 37, 55, 8, 17, 36, 56, 2, 13, 27, 58}));
    EXPECT_EQ(engram_rows(c, 1, tokens, 0),
              (Rows{67, 105, 116, 163, 80, 111, 115, 145, 65, 84,  118, 162, 69, 109, 131, 172,
                    64, 102, 122, 169, 76, 86,  120, 144, 80, 111, 118, 156, 65, 84,  118, 162}));
}

TEST(EngramRows, ABlockedTokenHidesEverythingBeforeIt) {
    const DeepseekConfig c = small_config();
    const Tokens tokens{3, -1, 4, 1, 8, 6, 0};
    EXPECT_EQ(engram_rows(c, 0, tokens, 0),
              (Rows{7,  18, 28, 53, 3,  22, 38, 52, 6,  15, 34, 41, 2,  15,
                    37, 45, 3,  22, 38, 52, 2,  23, 28, 47, 0,  11, 29, 41}));
    EXPECT_EQ(engram_rows(c, 1, tokens, 0),
              (Rows{67,  105, 116, 163, 73,  105, 114, 179, 80,  101, 114, 167, 69,  109,
                    122, 168, 73,  105, 114, 179, 69,  88,  139, 154, 61,  105, 115, 147}));
}

TEST(EngramRows, APositionDependsOnlyOnItsHistory) {
    const DeepseekConfig c = small_config();
    const Tokens tokens{3, 7, 4, 1, 6, 3, 7, 4};
    const Rows all = engram_rows(c, 1, tokens, 0);
    for (int64_t first = 0; first <= 8; ++first)
        EXPECT_EQ(engram_rows(c, 1, tokens, first), Rows(all.begin() + first * 4, all.end()));
    EXPECT_EQ(engram_rows(c, 1, std::span(tokens).first(5), 4),
              Rows(all.begin() + 16, all.begin() + 20));
}

TEST(EngramRows, RejectsBadArguments) {
    const DeepseekConfig c = small_config();
    const Tokens tokens{3, 7};
    EXPECT_TRUE(engram_rows(c, 0, {}, 0).empty());
    EXPECT_THROW(engram_rows(c, -1, tokens, 0), std::invalid_argument);
    EXPECT_THROW(engram_rows(c, 2, tokens, 0), std::invalid_argument);
    EXPECT_THROW(engram_rows(c, 0, tokens, -1), std::invalid_argument);
    EXPECT_THROW(engram_rows(c, 0, tokens, 3), std::invalid_argument);
}

TEST(DecodeIq4Nl, MatchesGgufPy) {
    Bytes block(36);
    const uint16_t half = 0x3800, smallest = 0x8001;
    std::memcpy(&block[0], &half, 2);
    std::memcpy(&block[18], &smallest, 2);
    for (int j = 0; j < 16; ++j) {
        block[size_t(2 + j)] = std::byte(j | (15 - j) << 4);
        block[size_t(20 + j)] = std::byte(3 | 12 << 4);
    }
    std::vector<float> out(64);
    decode_iq4_nl(block, out);
    const std::vector<float> levels{-63.5f, -52.0f, -41.5f, -32.5f, -24.5f, -17.5f, -11.0f, -5.0f,
                                    0.5f,   6.5f,   12.5f,  19.0f,  26.5f,  34.5f,  44.5f,  56.5f};
    for (size_t j = 0; j < 16; ++j) {
        EXPECT_EQ(out[j], levels[j]) << j;
        EXPECT_EQ(out[16 + j], levels[15 - j]) << j;
        EXPECT_EQ(out[32 + j], 65.0f * 0x1p-24f) << j;
        EXPECT_EQ(out[48 + j], -53.0f * 0x1p-24f) << j;
    }
}

TEST(DecodeIq4Nl, ReadsBlocksAtOddAddresses) {
    const Bytes table = random_table(1, 3);
    Bytes shifted(table.size() + 1);
    std::copy(table.begin(), table.end(), shifted.begin() + 1);
    std::vector<float> want(256), got(256);
    decode_iq4_nl(table, want);
    decode_iq4_nl(std::span(shifted).subspan(1), got);
    EXPECT_EQ(got, want);
}

TEST(DecodeIq4Nl, RejectsWrongSizes) {
    Bytes blocks(36);
    std::vector<float> out(64);
    EXPECT_NO_THROW(decode_iq4_nl({}, {}));
    EXPECT_THROW(decode_iq4_nl(std::span(blocks).first(35), std::span(out).first(32)),
                 std::invalid_argument);
    EXPECT_THROW(decode_iq4_nl(blocks, std::span(out).first(63)), std::invalid_argument);
    EXPECT_THROW(decode_iq4_nl(std::span(blocks).first(18), out), std::invalid_argument);
}

TEST(ReadEngramRows, ReadsTheRowsInTheOrderAsked) {
    const Bytes table = random_table(200, 5);
    const Rows rows{199, 0, 28, 29, 28, 7, 7, 0};
    EXPECT_EQ(read_rows(table, rows), decoded_rows(table, rows));
    EXPECT_TRUE(read_rows(table, {}).empty());
}

TEST(ReadEngramRows, ReadsAMappedTableThatStartsInsideAPage) {
    const Bytes table = random_table(3000, 6);
    for (const size_t before : {size_t(0), size_t(32), size_t(4096 + 96)}) {
        std::string contents(before, 'x');
        contents.append(reinterpret_cast<const char*>(table.data()), table.size());
        const engine::test::TempFile file(contents);
        const engine::MappedFile mapped(file.path());
        std::mt19937 rng(7);
        Rows rows{0, 2999};
        for (int i = 0; i < 300; ++i) rows.push_back(int64_t(rng() % 3000));
        EXPECT_EQ(read_rows(mapped.bytes().subspan(before), rows), decoded_rows(table, rows));
    }
}

TEST(ReadEngramRows, RejectsBadArguments) {
    const Bytes table = random_table(4, 8);
    std::vector<float> out(512);
    const auto rejects = [&](std::span<const std::byte> t, int64_t elements, const Rows& rows,
                             size_t floats) {
        try {
            read_engram_rows(t, elements, rows, std::span(out).first(floats));
            ADD_FAILURE() << "accepted " << rows.size() << " rows of " << elements;
        } catch (const std::invalid_argument& e) {
            EXPECT_TRUE(std::string(e.what()).starts_with("read_engram_rows")) << e.what();
        }
    };
    rejects(table, kRowElements, {4}, 256);
    rejects(table, kRowElements, {0, -1}, 512);
    rejects(table, kRowElements, {0}, 255);
    rejects(table, kRowElements, {0}, 512);
    rejects(table, 0, {0}, 0);
    rejects(table, 40, {0}, 40);
    rejects(std::span(table).first(200), kRowElements, {0}, 256);
}

TEST(EngramRealFile, RowsMatchLlamaCppAndDecode) {
    if (!std::filesystem::exists(ENGINE_V41_GGUF)) GTEST_SKIP() << "no V4.1 file";
    const engine::GgufModel model{ENGINE_V41_GGUF};
    const DeepseekConfig c = engine::parse_deepseek_config(model.metadata());
    const Tokens tokens{0, 100, 5000, 128000, 42};
    const Rows layer1 = engram_rows(c, 0, tokens, 4), layer14 = engram_rows(c, 1, tokens, 4);
    EXPECT_EQ(layer1, (Rows{10208027,  28593185,  46353874,  60974130,  68689009,  93070026,
                            97349702,  123864536, 130203279, 158316446, 168232226, 178823180,
                            193762853, 209786592, 226514264, 248988015, 256200663, 283753116,
                            303896717, 306108757, 334302798, 336670876, 359176305, 378197051}));
    EXPECT_EQ(layer14, (Rows{399606715, 404625072, 428640130, 442463725, 458319892, 472565816,
                             491388662, 503917546, 514611140, 535669751, 544336219, 574597604,
                             581343507, 598783715, 618147434, 632277477, 654789774, 666688671,
                             679211425, 689168162, 710835410, 734014154, 736761060, 752799580}));

    const std::span<const std::byte> table =
        model.data(model.tensor("per_layer_token_embd.weight"));
    Rows rows = layer1;
    rows.insert(rows.end(), layer14.begin(), layer14.end());
    const std::vector<float> got = read_rows(table, rows);
    EXPECT_EQ(got, decoded_rows(table, rows));
    EXPECT_TRUE(std::ranges::all_of(got, [](float v) { return std::isfinite(v); }));
    EXPECT_TRUE(std::ranges::any_of(got, [](float v) { return v != 0.0f; }));
}
