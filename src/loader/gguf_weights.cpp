#include "engine/loader/gguf_weights.h"

#include <bit>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace engine {

namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("gguf weights: " + what);
}

const std::map<std::string_view, std::string_view> kModelNames{
    {"token_embd.weight", "model.embed_tokens.weight"},
    {"output_norm.weight", "model.norm.weight"},
    {"output.weight", "lm_head.weight"},
};

const std::map<std::string_view, std::string_view> kLayerNames{
    {"attn_norm.weight", "input_layernorm.weight"},
    {"attn_q.weight", "self_attn.q_proj.weight"},
    {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"},
    {"attn_q_norm.weight", "self_attn.q_norm.weight"},
    {"attn_k_norm.weight", "self_attn.k_norm.weight"},
    {"attn_output.weight", "self_attn.o_proj.weight"},
    {"ffn_norm.weight", "post_attention_layernorm.weight"},
    {"ffn_gate.weight", "mlp.gate_proj.weight"},
    {"ffn_up.weight", "mlp.up_proj.weight"},
    {"ffn_down.weight", "mlp.down_proj.weight"},
    {"ffn_gate_inp.weight", "mlp.gate.weight"},
};

const std::map<std::string_view, std::string_view> kExpertNames{
    {"ffn_gate_exps.weight", "gate_proj.weight"},
    {"ffn_up_exps.weight", "up_proj.weight"},
    {"ffn_down_exps.weight", "down_proj.weight"},
};

uint16_t round_to_bf16(float value) {
    const auto bits = std::bit_cast<uint32_t>(value);
    if (value != value) return uint16_t(bits >> 16 | 0x40);
    return uint16_t((bits + 0x7FFF + (bits >> 16 & 1)) >> 16);
}

std::vector<std::byte> f32_to_bf16(std::span<const std::byte> in) {
    std::vector<std::byte> out(in.size() / 2);
    for (size_t i = 0; i < in.size() / 4; ++i) {
        float value;
        std::memcpy(&value, in.data() + 4 * i, 4);
        const uint16_t rounded = round_to_bf16(value);
        std::memcpy(out.data() + 2 * i, &rounded, 2);
    }
    return out;
}

std::vector<std::byte> undo_rotary_pairs(std::span<const std::byte> in, int64_t rows, int heads) {
    std::vector<std::byte> out(in.size());
    const size_t row_bytes = in.size() / size_t(rows);
    const size_t half = size_t(rows) / size_t(heads) / 2;
    for (size_t h = 0; h < size_t(heads); ++h)
        for (size_t part = 0; part < 2; ++part)
            for (size_t j = 0; j < half; ++j)
                std::memcpy(out.data() + (h * 2 * half + part * half + j) * row_bytes,
                            in.data() + (h * 2 * half + 2 * j + part) * row_bytes, row_bytes);
    return out;
}

std::string layer_prefix(std::string_view& name) {
    if (!name.starts_with("blk.")) return {};
    const size_t dot = name.find('.', 4);
    if (dot == std::string_view::npos) return {};
    const std::string prefix = "model.layers." + std::string(name.substr(4, dot - 4)) + ".";
    name.remove_prefix(dot + 1);
    return prefix;
}

}  // namespace

GgufWeights map_gguf_weights(const GgufModel& model, const ModelConfig& config) {
    if (model.files().size() != 1) fail("a split file is not supported");
    const bool rotary_pairs =
        model.metadata().get<std::string_view>("general.architecture") == "llama";
    GgufWeights w;
    w.converted_offset = model.file(0).size();
    const auto convert = [&](const std::vector<std::byte>& bytes) {
        const uint64_t offset = w.converted_offset + w.converted.size();
        w.converted.insert(w.converted.end(), bytes.begin(), bytes.end());
        return offset;
    };

    for (const auto& [full_name, t] : model.tensors()) {
        std::string_view name = full_name;
        if (name == "rope_freqs.weight") fail("scaled rotary frequencies are not supported");
        const std::string prefix = layer_prefix(name);
        const auto& names = prefix.empty() ? kModelNames : kLayerNames;
        const auto expert = prefix.empty() ? kExpertNames.end() : kExpertNames.find(name);
        const auto plain = names.find(name);
        if (plain == names.end() && expert == kExpertNames.end())
            fail("unexpected tensor " + full_name);

        uint64_t offset = t.offset, bytes = t.bytes;
        if (t.type == GgmlType::F32) {
            offset = convert(f32_to_bf16(model.data(t)));
            bytes /= 2;
        } else if (t.type != GgmlType::BF16) {
            fail(full_name + " is quantized or F16, and the engine only runs BF16 weights");
        }

        if (expert != kExpertNames.end()) {
            if (t.shape.size() != 3) fail(full_name + " must have 3 dimensions");
            const auto count = uint64_t(t.shape[0]);
            for (uint64_t e = 0; e < count; ++e)
                w.header.tensors[prefix + "mlp.experts." + std::to_string(e) + "." +
                                 std::string(expert->second)] = {DType::BF16,
                                                                 {t.shape[1], t.shape[2]},
                                                                 offset + e * (bytes / count),
                                                                 bytes / count};
            continue;
        }
        const bool q = name == "attn_q.weight", k = name == "attn_k.weight";
        if (rotary_pairs && (q || k)) {
            if (t.type != GgmlType::BF16) fail(full_name + " must be BF16");
            const int heads = q ? config.heads : config.kv_heads;
            if (t.shape[0] != int64_t(heads) * config.head_dim)
                fail(full_name + " does not have one row per head dimension");
            offset = convert(undo_rotary_pairs(model.data(t), t.shape[0], heads));
        }
        w.header.tensors[prefix + std::string(plain->second)] = {DType::BF16, t.shape, offset,
                                                                 bytes};
    }
    return w;
}

}  // namespace engine
