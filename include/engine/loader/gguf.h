#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "engine/loader/mapped_file.h"

namespace engine {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    IQ4_NL = 20,
    BF16 = 30,
};

struct GgmlBlock {
    int64_t elements;
    int64_t bytes;
};

GgmlBlock ggml_block(GgmlType type);

struct GgufTensor {
    GgmlType type = GgmlType::F32;
    std::vector<int64_t> shape;
    size_t file = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

using GgufValue =
    std::variant<bool, int64_t, double, std::string_view, std::vector<bool>, std::vector<int64_t>,
                 std::vector<double>, std::vector<std::string_view>>;

class GgufMetadata {
public:
    void add(std::string key, GgufValue value);
    bool contains(std::string_view key) const { return values_.find(key) != values_.end(); }

    template <typename T>
    const T& get(std::string_view key) const {
        const auto it = values_.find(key);
        if (it == values_.end())
            throw std::runtime_error("gguf: missing key '" + std::string(key) + "'");
        const T* value = std::get_if<T>(&it->second);
        if (!value)
            throw std::runtime_error("gguf: key '" + std::string(key) + "' has the wrong type");
        return *value;
    }

private:
    std::map<std::string, GgufValue, std::less<>> values_;
};

struct GgufHeader {
    GgufMetadata metadata;
    std::map<std::string, GgufTensor, std::less<>> tensors;
};

GgufHeader parse_gguf_header(std::span<const std::byte> file);

class GgufModel {
public:
    explicit GgufModel(const std::filesystem::path& first_file);

    const GgufMetadata& metadata() const { return header_.metadata; }
    const std::map<std::string, GgufTensor, std::less<>>& tensors() const {
        return header_.tensors;
    }
    const GgufTensor& tensor(std::string_view name) const;
    std::span<const std::byte> data(const GgufTensor& tensor) const;
    const std::vector<std::filesystem::path>& files() const { return paths_; }
    std::span<const std::byte> file(size_t index) const { return files_.at(index).bytes(); }

private:
    std::vector<std::filesystem::path> paths_;
    std::vector<MappedFile> files_;
    GgufHeader header_;
};

}  // namespace engine
