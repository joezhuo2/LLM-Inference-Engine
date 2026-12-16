#include "engine/tokenizer/bpe.h"

#include <utf8proc.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace engine {

namespace {

using nlohmann::json;

constexpr std::string_view kSplitPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kEndOfTurn = "<|im_end|>";
constexpr int32_t kMaxId = 1 << 24;

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("tokenizer: " + what);
}

enum class Kind { letter, number, space, other };

struct Char {
    int32_t code;
    Kind kind;
    size_t begin;

    bool newline() const { return code == '\r' || code == '\n'; }
};

Kind kind_of(int32_t code) {
    if ((code >= 0x09 && code <= 0x0D) || code == 0x85) return Kind::space;
    switch (utf8proc_category(code)) {
        case UTF8PROC_CATEGORY_LU:
        case UTF8PROC_CATEGORY_LL:
        case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_LO:
            return Kind::letter;
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO:
            return Kind::number;
        case UTF8PROC_CATEGORY_ZS:
        case UTF8PROC_CATEGORY_ZL:
        case UTF8PROC_CATEGORY_ZP:
            return Kind::space;
        default:
            return Kind::other;
    }
}

std::vector<Char> read_chars(std::string_view text) {
    std::vector<Char> chars;
    const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
    for (size_t at = 0; at < text.size();) {
        utf8proc_int32_t code = 0;
        const auto n = utf8proc_iterate(bytes + at, utf8proc_ssize_t(text.size() - at), &code);
        if (n < 1) throw std::invalid_argument("tokenizer: the text is not valid UTF-8");
        chars.push_back({code, kind_of(code), at});
        at += size_t(n);
    }
    return chars;
}

size_t contraction_end(const std::vector<Char>& c, size_t i) {
    if (c[i].code != '\'') return i;
    const auto lower = [&](size_t k) {
        if (k >= c.size()) return 0;
        if (c[k].code == 0x17F) return int('s');
        return c[k].code >= 'A' && c[k].code <= 'Z' ? c[k].code + 32 : c[k].code;
    };
    const int a = lower(i + 1), b = lower(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    return i;
}

size_t word_end(const std::vector<Char>& c, size_t i) {
    if (const size_t end = contraction_end(c, i); end > i) return end;
    const auto run = [&](size_t from, auto&& keep) {
        while (from < c.size() && keep(c[from])) ++from;
        return from;
    };
    const auto is = [](Kind kind) { return [kind](const Char& x) { return x.kind == kind; }; };
    const auto newline = [](const Char& x) { return x.newline(); };

    const bool may_lead = c[i].kind != Kind::letter && c[i].kind != Kind::number && !c[i].newline();
    const size_t letters = i + (may_lead ? 1 : 0);
    if (const size_t end = run(letters, is(Kind::letter)); end > letters) return end;
    if (c[i].kind == Kind::number) return i + 1;
    const size_t others = i + (c[i].code == ' ' ? 1 : 0);
    if (const size_t end = run(others, is(Kind::other)); end > others) return run(end, newline);

    const size_t spaces = run(i, is(Kind::space));
    for (size_t k = spaces; k > i; --k)
        if (c[k - 1].newline()) return k;
    return spaces == c.size() || spaces - i == 1 ? spaces : spaces - 1;
}

std::string nfc(std::string_view text) {
    utf8proc_uint8_t* raw = nullptr;
    const auto n = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                utf8proc_ssize_t(text.size()), &raw,
                                utf8proc_option_t(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owned(raw, &std::free);
    if (n < 0)
        throw std::invalid_argument(std::string("tokenizer: cannot normalize the text: ") +
                                    utf8proc_errmsg(n));
    return std::string(reinterpret_cast<const char*>(raw), size_t(n));
}

std::unordered_map<int32_t, char> bytes_of_symbols() {
    std::unordered_map<int32_t, char> out;
    int32_t next = 256;
    for (int32_t b = 0; b < 256; ++b) {
        const bool printable =
            (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        out[printable ? b : next++] = char(b);
    }
    return out;
}

uint64_t pair_key(int32_t left, int32_t right) {
    return uint64_t(uint32_t(left)) << 32 | uint32_t(right);
}

const json& at(const json& j, const char* key) {
    if (!j.is_object() || !j.contains(key)) fail(std::string("missing '") + key + "'");
    return j.at(key);
}

void require_supported(const json& j) {
    if (at(at(j, "model"), "type") != "BPE") fail("only BPE models are supported");
    if (!at(j, "normalizer").is_object() || at(at(j, "normalizer"), "type") != "NFC")
        fail("only the NFC normalizer is supported");
    const json& pre = at(j, "pre_tokenizer");
    if (at(pre, "type") != "Sequence" || at(pre, "pretokenizers").size() != 2)
        fail("the pre-tokenizer must be a Split followed by ByteLevel");
    const json& split = at(pre, "pretokenizers")[0];
    const json& bytes = at(pre, "pretokenizers")[1];
    if (at(split, "type") != "Split" || at(at(split, "pattern"), "Regex") != kSplitPattern)
        fail("unsupported split pattern");
    if (at(bytes, "type") != "ByteLevel" || at(bytes, "add_prefix_space") != false ||
        at(bytes, "use_regex") != false)
        fail("unsupported ByteLevel options");
}

}  // namespace

std::vector<std::string_view> split_for_bpe(std::string_view text) {
    const std::vector<Char> chars = read_chars(text);
    std::vector<std::string_view> words;
    for (size_t i = 0; i < chars.size();) {
        const size_t end = word_end(chars, i);
        const size_t stop = end < chars.size() ? chars[end].begin : text.size();
        words.push_back(text.substr(chars[i].begin, stop - chars[i].begin));
        i = end;
    }
    return words;
}

std::string replace_invalid_utf8(std::string_view bytes) {
    std::string out;
    for (size_t i = 0; i < bytes.size();) {
        const auto lead = uint8_t(bytes[i]);
        int rest = -1;
        uint8_t low = 0x80, high = 0xBF;
        if (lead < 0x80) {
            rest = 0;
        } else if (lead >= 0xC2 && lead <= 0xDF) {
            rest = 1;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            rest = 2;
            if (lead == 0xE0) low = 0xA0;
            if (lead == 0xED) high = 0x9F;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            rest = 3;
            if (lead == 0xF0) low = 0x90;
            if (lead == 0xF4) high = 0x8F;
        }
        size_t n = 1;
        while (rest > 0 && i + n < bytes.size() && uint8_t(bytes[i + n]) >= low &&
               uint8_t(bytes[i + n]) <= high) {
            low = 0x80;
            high = 0xBF;
            ++n;
            --rest;
        }
        if (rest == 0)
            out += bytes.substr(i, n);
        else
            out += "\xEF\xBF\xBD";
        i += n;
    }
    return out;
}

BpeTokenizer::BpeTokenizer(const std::filesystem::path& file) {
    std::ifstream in(file);
    if (!in) fail("cannot open " + file.string());
    const json j = json::parse(in, nullptr, false);
    if (j.is_discarded()) fail(file.string() + " is not valid JSON");
    try {
        require_supported(j);
        const json& vocab = at(at(j, "model"), "vocab");
        const json& added = at(j, "added_tokens");

        const auto place = [&](int32_t id, std::string piece) {
            if (id < 0 || id >= kMaxId) fail("token id " + std::to_string(id) + " is out of range");
            if (size_t(id) >= pieces_.size()) pieces_.resize(size_t(id) + 1);
            pieces_[size_t(id)] = std::move(piece);
        };
        const auto symbols = bytes_of_symbols();
        std::unordered_map<std::string, int32_t> ids;
        for (const auto& [text, value] : vocab.items()) {
            std::string piece;
            for (const Char& c : read_chars(text)) {
                const auto symbol = symbols.find(c.code);
                if (symbol == symbols.end()) fail("the piece '" + text + "' is not byte-level");
                piece += symbol->second;
            }
            ids.emplace(text, value.get<int32_t>());
            if (piece.size() == 1) byte_ids_[uint8_t(piece[0])] = value.get<int32_t>() + 1;
            place(value.get<int32_t>(), std::move(piece));
        }
        for (int32_t& id : byte_ids_)
            if (--id < 0) fail("the vocabulary lacks a piece for some byte");

        const auto id_of = [&](const std::string& piece) {
            const auto it = ids.find(piece);
            if (it == ids.end()) fail("the merges use the unknown piece '" + piece + "'");
            return it->second;
        };
        int32_t rank = 0;
        for (const json& merge : at(at(j, "model"), "merges")) {
            std::string left, right;
            if (merge.is_array()) {
                left = merge.at(0).get<std::string>();
                right = merge.at(1).get<std::string>();
            } else {
                const auto text = merge.get<std::string>();
                const size_t space = text.find(' ');
                if (space == std::string::npos) fail("the merge '" + text + "' has no space");
                left = text.substr(0, space);
                right = text.substr(space + 1);
            }
            merges_.emplace(pair_key(id_of(left), id_of(right)),
                            Merge{rank++, id_of(left + right)});
        }

        special_.resize(pieces_.size());
        for (const json& token : added) {
            const auto id = at(token, "id").get<int32_t>();
            const auto text = at(token, "content").get<std::string>();
            for (const char* flag : {"lstrip", "rstrip", "single_word", "normalized"})
                if (at(token, flag) != false) fail("unsupported flags on the token " + text);
            if (text.empty()) fail("an added token is empty");
            place(id, text);
            special_.resize(pieces_.size());
            special_[size_t(id)] = at(token, "special").get<bool>();
            added_.emplace_back(text, id);
        }
    } catch (const json::exception& e) {
        fail(file.string() + ": " + e.what());
    }
    const auto eos = std::find_if(added_.begin(), added_.end(),
                                  [](const auto& token) { return token.first == kEndOfTurn; });
    if (eos == added_.end()) fail(file.string() + " has no " + std::string(kEndOfTurn) + " token");
    eos_id_ = eos->second;
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    std::vector<size_t> next(added_.size(), 0);
    for (size_t pos = 0; pos < text.size();) {
        size_t hit = std::string_view::npos;
        const std::pair<std::string, int32_t>* token = nullptr;
        for (size_t i = 0; i < added_.size(); ++i) {
            if (next[i] != std::string_view::npos && (next[i] < pos || pos == 0))
                next[i] = text.find(added_[i].first, pos);
            if (next[i] == std::string_view::npos) continue;
            if (!token || next[i] < hit ||
                (next[i] == hit && added_[i].first.size() > token->first.size())) {
                hit = next[i];
                token = &added_[i];
            }
        }
        append_text(out, text.substr(pos, token ? hit - pos : hit));
        if (!token) break;
        out.push_back(token->second);
        pos = hit + token->first.size();
    }
    return out;
}

void BpeTokenizer::append_text(std::vector<int32_t>& out, std::string_view text) const {
    if (text.empty()) return;
    const std::string normalized = nfc(text);
    for (const std::string_view word : split_for_bpe(normalized)) append_word(out, word);
}

void BpeTokenizer::append_word(std::vector<int32_t>& out, std::string_view word) const {
    struct Symbol {
        int32_t id;
        int prev;
        int next;
    };
    using Candidate = std::tuple<int32_t, int, int32_t, int32_t, int32_t>;
    std::vector<Symbol> symbols;
    const int n = int(word.size());
    for (int i = 0; i < n; ++i)
        symbols.push_back({byte_ids_[uint8_t(word[size_t(i)])], i - 1, i + 1 < n ? i + 1 : -1});

    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    const auto push = [&](int left) {
        if (left < 0 || symbols[size_t(left)].next < 0) return;
        const int32_t a = symbols[size_t(left)].id;
        const int32_t b = symbols[size_t(symbols[size_t(left)].next)].id;
        if (const auto it = merges_.find(pair_key(a, b)); it != merges_.end())
            queue.emplace(it->second.rank, left, a, b, it->second.id);
    };
    for (int i = 0; i + 1 < n; ++i) push(i);
    while (!queue.empty()) {
        const auto [rank, left, a, b, merged] = queue.top();
        queue.pop();
        Symbol& l = symbols[size_t(left)];
        if (l.id != a || l.next < 0 || symbols[size_t(l.next)].id != b) continue;
        Symbol& r = symbols[size_t(l.next)];
        l.id = merged;
        l.next = r.next;
        r.id = -1;
        if (l.next >= 0) symbols[size_t(l.next)].prev = left;
        push(l.prev);
        push(left);
    }
    for (int i = n > 0 ? 0 : -1; i >= 0; i = symbols[size_t(i)].next)
        out.push_back(symbols[size_t(i)].id);
}

std::string BpeTokenizer::decode(std::span<const int32_t> ids) const {
    std::string bytes;
    for (const int32_t id : ids)
        if (id >= 0 && id < vocab_size() && !special_[size_t(id)]) bytes += pieces_[size_t(id)];
    return replace_invalid_utf8(bytes);
}

}  // namespace engine
