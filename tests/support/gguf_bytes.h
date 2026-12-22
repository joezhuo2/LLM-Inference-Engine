#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "engine/loader/gguf.h"

namespace engine::test {

template <typename T>
std::string raw(T value) {
    return {reinterpret_cast<const char*>(&value), sizeof(T)};
}

inline std::string gguf_string(std::string_view text) {
    return raw(uint64_t(text.size())) + std::string(text);
}

class GgufBytes {
public:
    GgufBytes& u32(std::string_view key, uint32_t value) { return add(key, 4, raw(value)); }
    GgufBytes& u16(std::string_view key, uint16_t value) { return add(key, 2, raw(value)); }
    GgufBytes& string(std::string_view key, std::string_view value) {
        return add(key, 8, gguf_string(value));
    }
    GgufBytes& strings(std::string_view key, const std::vector<std::string>& values) {
        std::string body = raw(uint32_t{8}) + raw(uint64_t(values.size()));
        for (const auto& v : values) body += gguf_string(v);
        return add(key, 9, body);
    }
    GgufBytes& i32s(std::string_view key, const std::vector<int32_t>& values) {
        std::string body = raw(uint32_t{5}) + raw(uint64_t(values.size()));
        for (const int32_t v : values) body += raw(v);
        return add(key, 9, body);
    }
    GgufBytes& add(std::string_view key, uint32_t type, std::string_view body) {
        keys_ += gguf_string(key) + raw(type) + std::string(body);
        ++key_count_;
        return *this;
    }
    GgufBytes& tensor(std::string_view name, const std::vector<uint64_t>& ggml_dims, GgmlType type,
                      uint64_t offset) {
        tensors_ += gguf_string(name) + raw(uint32_t(ggml_dims.size()));
        for (const uint64_t d : ggml_dims) tensors_ += raw(d);
        tensors_ += raw(uint32_t(type)) + raw(offset);
        ++tensor_count_;
        return *this;
    }
    std::string bytes(std::string_view data = {}, size_t alignment = 32) const {
        std::string out =
            "GGUF" + raw(uint32_t{3}) + raw(tensor_count_) + raw(key_count_) + keys_ + tensors_;
        out.resize((out.size() + alignment - 1) / alignment * alignment);
        return out + std::string(data);
    }

private:
    std::string keys_;
    std::string tensors_;
    uint64_t key_count_ = 0;
    uint64_t tensor_count_ = 0;
};

}  // namespace engine::test
