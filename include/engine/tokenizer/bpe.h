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

class GgufModel;

enum class BpeSplit { qwen, deepseek, gpt2 };

std::vector<std::string_view> split_for_bpe(std::string_view text, BpeSplit split = BpeSplit::qwen);
std::string replace_invalid_utf8(std::string_view bytes);

class BpeTokenizer {
public:
    explicit BpeTokenizer(const std::filesystem::path& file);
    explicit BpeTokenizer(const GgufModel& model);

    std::vector<int32_t> encode(std::string_view text) const;
    std::string decode(std::span<const int32_t> ids) const;

    int32_t vocab_size() const { return int32_t(pieces_.size()); }
    int32_t eos_id() const { return eos_id_; }
    BpeSplit split() const { return split_; }

private:
    struct Merge {
        int32_t rank;
        int32_t id;
    };

    using Vocab = std::vector<std::pair<std::string, int32_t>>;

    void place(int32_t id, std::string piece);
    std::unordered_map<std::string, int32_t> add_vocab(const Vocab& vocab);
    void add_merges(const std::vector<std::pair<std::string, std::string>>& merges,
                    const std::unordered_map<std::string, int32_t>& ids);
    void add_token(std::string text, int32_t id, bool special);

    void append_text(std::vector<int32_t>& out, std::string_view text) const;
    void append_word(std::vector<int32_t>& out, std::string_view word) const;

    std::vector<std::string> pieces_;
    std::vector<bool> special_;
    std::vector<std::pair<std::string, int32_t>> added_;
    std::array<int32_t, 256> byte_ids_{};
    std::unordered_map<uint64_t, Merge> merges_;
    BpeSplit split_ = BpeSplit::qwen;
    int32_t eos_id_ = 0;
};

}  // namespace engine
