#include <gtest/gtest.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "engine/loader/gguf.h"
#include "support/gguf_bytes.h"

using engine::GgmlType;
using engine::GgufHeader;
using engine::GgufModel;
using engine::test::GgufBytes;
using engine::test::raw;

namespace {

GgufHeader parse(const std::string& bytes) {
    return engine::parse_gguf_header(std::as_bytes(std::span(bytes)));
}

std::string text_of(std::span<const std::byte> bytes) {
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

class SplitTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = std::filesystem::temp_directory_path() /
               ("engine_gguf_" + std::to_string(::getpid()) + "_" +
                ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }

    std::filesystem::path write(const std::string& name, const std::string& bytes) const {
        std::ofstream(dir_ / name, std::ios::binary) << bytes;
        return dir_ / name;
    }

    static GgufBytes part(uint16_t no, uint16_t count, uint32_t tensors) {
        GgufBytes g;
        g.u16("split.no", no).u16("split.count", count).u32("split.tensors.count", tensors);
        return g;
    }

    std::filesystem::path dir_;
};

}  // namespace

TEST(GgufHeader, ReadsEveryKindOfValue) {
    const std::string bytes = GgufBytes()
                                  .u32("a", 7)
                                  .string("name", "x y")
                                  .add("flag", 7, std::string(1, '\1'))
                                  .add("small", 1, raw(int8_t{-3}))
                                  .add("real", 6, raw(0.5f))
                                  .add("wide", 12, raw(1e-20))
                                  .strings("words", {"p", "", "q"})
                                  .i32s("ids", {1, -2})
                                  .add("reals", 9, raw(uint32_t{6}) + raw(uint64_t{1}) + raw(2.0f))
                                  .bytes();
    const auto m = parse(bytes).metadata;
    EXPECT_EQ(m.get<int64_t>("a"), 7);
    EXPECT_EQ(m.get<std::string_view>("name"), "x y");
    EXPECT_TRUE(m.get<bool>("flag"));
    EXPECT_EQ(m.get<int64_t>("small"), -3);
    EXPECT_EQ(m.get<double>("real"), 0.5);
    EXPECT_EQ(m.get<double>("wide"), 1e-20);
    EXPECT_EQ(m.get<std::vector<std::string_view>>("words"),
              (std::vector<std::string_view>{"p", "", "q"}));
    EXPECT_EQ(m.get<std::vector<int64_t>>("ids"), (std::vector<int64_t>{1, -2}));
    EXPECT_EQ(m.get<std::vector<double>>("reals"), std::vector<double>{2.0});
    EXPECT_THROW(m.get<int64_t>("missing"), std::runtime_error);
    EXPECT_THROW(m.get<int64_t>("name"), std::runtime_error);
}

TEST(GgufHeader, ShapesAreRowMajorAndOffsetsAreInTheFile) {
    const std::string bytes = GgufBytes()
                                  .tensor("norm", {3}, GgmlType::F32, 0)
                                  .tensor("quant", {512, 3}, GgmlType::Q2_K, 32)
                                  .bytes(std::string(32 + 6 * 84, 'd'));
    const auto h = parse(bytes);
    const auto& q = h.tensors.at("quant");
    EXPECT_EQ(q.shape, (std::vector<int64_t>{3, 512}));
    EXPECT_EQ(q.bytes, 6u * 84);
    EXPECT_EQ(q.offset + q.bytes, bytes.size());
    EXPECT_EQ(h.tensors.at("norm").offset + 32, q.offset);
}

TEST(GgufHeader, UsesTheAlignmentOfTheFile) {
    const auto file = GgufBytes()
                          .u32("general.alignment", 64)
                          .tensor("a", {1}, GgmlType::F32, 0)
                          .tensor("b", {1}, GgmlType::F32, 64);
    const auto h = parse(file.bytes(std::string(68, 'd'), 64));
    EXPECT_EQ(h.tensors.at("a").offset % 64, 0u);
    EXPECT_EQ(h.tensors.at("b").offset, h.tensors.at("a").offset + 64);
    EXPECT_THROW(parse(GgufBytes().u32("general.alignment", 24).bytes()), std::runtime_error);
    EXPECT_THROW(parse(GgufBytes().u32("general.alignment", 0).bytes()), std::runtime_error);
}

TEST(GgufHeader, RejectsAFileCutAnywhere) {
    const std::string bytes = GgufBytes()
                                  .u32("a", 7)
                                  .strings("words", {"p", "q"})
                                  .tensor("t", {8}, GgmlType::F32, 0)
                                  .bytes(std::string(32, 'd'));
    ASSERT_NO_THROW(parse(bytes));
    for (size_t n = 0; n < bytes.size(); ++n)
        EXPECT_THROW(parse(bytes.substr(0, n)), std::runtime_error) << n;
}

TEST(GgufHeader, RejectsBrokenHeaders) {
    const std::string good = GgufBytes().u32("a", 7).bytes();
    std::string magic = good, version = good;
    magic[0] = 'X';
    version[4] = 2;
    const uint64_t huge = std::numeric_limits<uint64_t>::max();
    const std::string data(64, 'd');
    const auto one = [&](const std::vector<uint64_t>& dims, GgmlType type, uint64_t offset) {
        return GgufBytes().tensor("t", dims, type, offset).bytes(data);
    };
    const std::pair<const char*, std::string> cases[] = {
        {"magic", magic},
        {"version", version},
        {"duplicate key", GgufBytes().u32("a", 1).u32("a", 2).bytes()},
        {"value type", GgufBytes().add("a", 13, "").bytes()},
        {"nested array", GgufBytes().add("a", 9, raw(uint32_t{9}) + raw(uint64_t{0})).bytes()},
        {"array length", GgufBytes().add("a", 9, raw(uint32_t{4}) + raw(huge)).bytes()},
        {"string length", GgufBytes().add("a", 8, raw(huge)).bytes()},
        {"bool", GgufBytes().add("a", 7, "\2").bytes()},
        {"integer range", GgufBytes().add("a", 10, raw(huge)).bytes()},
        {"rank 0", one({}, GgmlType::F32, 0)},
        {"rank 5", one({1, 1, 1, 1, 1}, GgmlType::F32, 0)},
        {"empty dimension", one({0}, GgmlType::F32, 0)},
        {"shape overflow", one({1ull << 40, 1ull << 40}, GgmlType::F32, 0)},
        {"byte overflow", one({1ull << 62}, GgmlType::F32, 0)},
        {"block size", one({100}, GgmlType::Q2_K, 0)},
        {"tensor type", one({1}, GgmlType(4), 0)},
        {"past the end", one({17}, GgmlType::F32, 0)},
        {"first offset", one({1}, GgmlType::F32, 32)},
        {"duplicate tensor", GgufBytes()
                                 .tensor("t", {1}, GgmlType::F32, 0)
                                 .tensor("t", {1}, GgmlType::F32, 32)
                                 .bytes(data)},
        {"overlap", GgufBytes()
                        .tensor("t", {8}, GgmlType::F32, 0)
                        .tensor("u", {1}, GgmlType::F32, 0)
                        .bytes(data)},
    };
    for (const auto& [name, bytes] : cases) EXPECT_THROW(parse(bytes), std::runtime_error) << name;
}

TEST_F(SplitTest, MergesTheTensorsOfEveryFile) {
    const auto first = write("m-00001-of-00003.gguf", part(0, 3, 2).string("k", "v").bytes());
    write("m-00002-of-00003.gguf", part(1, 3, 2).tensor("a", {2}, GgmlType::F16, 0).bytes("aaaa"));
    write("m-00003-of-00003.gguf", part(2, 3, 2).tensor("b", {1}, GgmlType::F32, 0).bytes("bbbb"));
    const GgufModel model(first);
    EXPECT_EQ(model.files().size(), 3u);
    EXPECT_EQ(model.metadata().get<std::string_view>("k"), "v");
    EXPECT_EQ(model.tensor("b").file, 2u);
    EXPECT_EQ(text_of(model.data(model.tensor("a"))), "aaaa");
    EXPECT_EQ(text_of(model.data(model.tensor("b"))), "bbbb");
    EXPECT_THROW(model.tensor("c"), std::runtime_error);
}

TEST_F(SplitTest, ReadsAFileThatIsNotSplit) {
    const auto path = write("m.gguf", GgufBytes().tensor("a", {1}, GgmlType::F32, 0).bytes("aaaa"));
    EXPECT_EQ(text_of(GgufModel(path).data(GgufModel(path).tensor("a"))), "aaaa");
}

TEST_F(SplitTest, RejectsABrokenSplit) {
    const auto tensor = [](GgufBytes g, const char* name) {
        return g.tensor(name, {1}, GgmlType::F32, 0).bytes("dddd");
    };
    const auto first = write("m-00001-of-00002.gguf", tensor(part(0, 2, 2), "a"));
    const std::string second = "m-00002-of-00002.gguf";
    EXPECT_THROW(GgufModel{first}, std::runtime_error) << "missing file";
    EXPECT_THROW(GgufModel(write(second, tensor(part(1, 2, 2), "b"))), std::runtime_error)
        << "opened from the second file";
    EXPECT_NO_THROW(GgufModel{first});
    write(second, tensor(part(0, 2, 2), "b"));
    EXPECT_THROW(GgufModel{first}, std::runtime_error) << "wrong number";
    write(second, tensor(part(1, 3, 2), "b"));
    EXPECT_THROW(GgufModel{first}, std::runtime_error) << "wrong count";
    write(second, tensor(part(1, 2, 2), "a"));
    EXPECT_THROW(GgufModel{first}, std::runtime_error) << "duplicate tensor";
    write(second, part(1, 2, 2).bytes());
    EXPECT_THROW(GgufModel{first}, std::runtime_error) << "missing tensor";
    const auto renamed = write("model.gguf", tensor(part(0, 2, 2), "a"));
    EXPECT_THROW(GgufModel{renamed}, std::runtime_error) << "file name";
}
