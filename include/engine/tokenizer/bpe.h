#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine {

std::vector<std::string_view> split_for_bpe(std::string_view text);
std::string replace_invalid_utf8(std::string_view bytes);

class BpeTokenizer {
public:
    explicit BpeTokenizer(const std::filesystem::path& file);

    std::vector<int32_t> encode(std::string_view text) const;
    std::string decode(std::span<const int32_t> ids) const;

    int32_t vocab_size() const { return int32_t(pieces_.size()); }
    int32_t eos_id() const { return eos_id_; }

private:
    struct Merge {
        int32_t rank;
        int32_t id;
    };

    void append_text(std::vector<int32_t>& out, std::string_view text) const;
    void append_word(std::vector<int32_t>& out, std::string_view word) const;

    std::vector<std::string> pieces_;
    std::vector<bool> special_;
    std::vector<std::pair<std::string, int32_t>> added_;
    std::array<int32_t, 256> byte_ids_{};
    std::unordered_map<uint64_t, Merge> merges_;
    int32_t eos_id_ = 0;
};

}  // namespace engine
