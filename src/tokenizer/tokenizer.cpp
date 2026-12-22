#include "engine/tokenizer/tokenizer.h"

#include <sentencepiece_processor.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

#include "engine/loader/gguf.h"
#include "engine/tokenizer/bpe.h"

namespace engine {

namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("tokenizer: " + what);
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& file) {
    if (file.extension() == ".gguf") {
        *this = Tokenizer(GgufModel(file));
        return;
    }
    if (file.extension() == ".json") {
        bpe_ = std::make_unique<BpeTokenizer>(file);
        vocab_size_ = bpe_->vocab_size();
        unk_id_ = bos_id_ = -1;
        eos_id_ = bpe_->eos_id();
        chat_template_ = ChatTemplate::chatml;
        if (bpe_->split() == BpeSplit::gpt2) {
            bos_id_ = eos_id_;
            chat_template_ = ChatTemplate::olmoe;
        }
        return;
    }
    sp_ = std::make_unique<sentencepiece::SentencePieceProcessor>();
    if (const auto status = sp_->Load(file.string()); !status.ok())
        fail("cannot load " + file.string() + ": " + status.ToString());
    vocab_size_ = sp_->GetPieceSize();
    unk_id_ = sp_->unk_id();
    bos_id_ = sp_->bos_id();
    eos_id_ = sp_->eos_id();
    if (bos_id_ < 0 || eos_id_ < 0) fail(file.string() + " has no BOS or EOS piece");
    const auto ids = sp_->EncodeAsIds("\n");
    sentinel_.assign(ids.begin(), ids.end());
    if (sentinel_.size() != 2 || sp_->IdToPiece(sentinel_[0]) != "▁" ||
        sp_->IdToPiece(sentinel_[1]) != "<0x0A>")
        fail(file.string() + " must encode '\\n' as the dummy prefix and the <0x0A> byte piece");
}

Tokenizer::Tokenizer(const GgufModel& model)
    : bpe_(std::make_unique<BpeTokenizer>(model)),
      vocab_size_(bpe_->vocab_size()),
      unk_id_(-1),
      eos_id_(bpe_->eos_id()),
      chat_template_(bpe_->split() == BpeSplit::gpt2 ? ChatTemplate::olmoe
                                                     : ChatTemplate::deepseek41) {
    const GgufMetadata& m = model.metadata();
    const auto architecture = m.get<std::string_view>("general.architecture");
    if (architecture != (bpe_->split() == BpeSplit::gpt2 ? "olmoe" : "deepseek41"))
        fail("the GGUF tokenizer does not belong to the architecture '" +
             std::string(architecture) + "'");
    const auto bos = m.get<int64_t>("tokenizer.ggml.bos_token_id");
    if (bos < 0 || bos >= vocab_size_) fail("the GGUF start token is outside the vocabulary");
    bos_id_ = int32_t(bos);
}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

void Tokenizer::append_text(std::vector<int32_t>& out, std::string_view text, bool first) const {
    std::string input = "\n";
    if (first && text.front() != ' ') input += ' ';
    input += text;
    const auto ids = sp_->EncodeAsIds(input);
    if (ids.size() < 2 || !std::equal(sentinel_.begin(), sentinel_.end(), ids.begin()))
        fail("the newline sentinel merged with the text");
    out.insert(out.end(), ids.begin() + 2, ids.end());
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    if (bpe_) return bpe_->encode(text);
    const std::array<std::pair<std::string, int32_t>, 3> specials{{
        {sp_->IdToPiece(unk_id_), unk_id_},
        {sp_->IdToPiece(bos_id_), bos_id_},
        {sp_->IdToPiece(eos_id_), eos_id_},
    }};
    std::vector<int32_t> out;
    if (add_bos) out.push_back(bos_id_);
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t next = std::string_view::npos;
        const std::pair<std::string, int32_t>* hit = nullptr;
        for (const auto& s : specials) {
            const size_t at = text.find(s.first, pos);
            if (at < next) {
                next = at;
                hit = &s;
            }
        }
        const std::string_view segment = text.substr(pos, next - pos);
        if (!segment.empty()) append_text(out, segment, pos == 0);
        if (!hit) break;
        out.push_back(hit->second);
        pos = next + hit->first.size();
    }
    return out;
}

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
    if (bpe_) return bpe_->decode(ids);
    std::vector<int> kept;
    kept.reserve(ids.size());
    for (const int32_t id : ids) {
        if (id < 0 || id >= vocab_size_)
            throw std::out_of_range("tokenizer: token id " + std::to_string(id) +
                                    " is out of range");
        if (id != unk_id_ && id != bos_id_ && id != eos_id_) kept.push_back(id);
    }
    return sp_->DecodeIds(kept);
}

std::filesystem::path tokenizer_file(const std::filesystem::path& model_dir) {
    if (model_dir.extension() == ".gguf") return model_dir;
    const auto sentencepiece = model_dir / "tokenizer.model";
    return std::filesystem::exists(sentencepiece) ? sentencepiece : model_dir / "tokenizer.json";
}

}  // namespace engine
