#include "engine/loader/gguf.h"

#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

namespace engine {

namespace {

static_assert(std::endian::native == std::endian::little);

constexpr uint32_t kVersion = 3;
constexpr int64_t kDefaultAlignment = 32;
constexpr uint32_t kMaxDims = 4;
constexpr int64_t kMaxSplits = 99999;

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("gguf: " + what);
}

enum class ValueType : uint32_t {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
};

class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    size_t position() const { return at_; }
    size_t remaining() const { return bytes_.size() - at_; }

    template <typename T>
    T read() {
        T value;
        std::memcpy(&value, take(sizeof(T)), sizeof(T));
        return value;
    }

    std::string_view string() {
        const auto size = read<uint64_t>();
        return {reinterpret_cast<const char*>(take(size)), size_t(size)};
    }

private:
    const std::byte* take(uint64_t size) {
        if (size > remaining()) fail("the file ends inside the header");
        const std::byte* p = bytes_.data() + at_;
        at_ += size_t(size);
        return p;
    }

    std::span<const std::byte> bytes_;
    size_t at_ = 0;
};

template <typename T>
int64_t read_integer(Reader& in) {
    const T value = in.read<T>();
    if constexpr (std::is_same_v<T, uint64_t>)
        if (value > uint64_t(std::numeric_limits<int64_t>::max()))
            fail("an integer does not fit in 64 signed bits");
    return int64_t(value);
}

bool read_bool(Reader& in) {
    const auto value = in.read<uint8_t>();
    if (value > 1) fail("a bool is neither 0 nor 1");
    return value == 1;
}

template <typename Read>
GgufValue read_one_or_many(Reader& in, bool array, size_t min_bytes, Read read) {
    if (!array) return read(in);
    const auto count = in.read<uint64_t>();
    if (count > in.remaining() / min_bytes) fail("an array is longer than the file");
    std::vector<decltype(read(in))> values;
    values.reserve(size_t(count));
    for (uint64_t i = 0; i < count; ++i) values.push_back(read(in));
    return values;
}

GgufValue read_value(Reader& in) {
    auto type = in.read<ValueType>();
    const bool array = type == ValueType::Array;
    if (array) type = in.read<ValueType>();
    switch (type) {
        case ValueType::U8:
            return read_one_or_many(in, array, 1, read_integer<uint8_t>);
        case ValueType::I8:
            return read_one_or_many(in, array, 1, read_integer<int8_t>);
        case ValueType::U16:
            return read_one_or_many(in, array, 2, read_integer<uint16_t>);
        case ValueType::I16:
            return read_one_or_many(in, array, 2, read_integer<int16_t>);
        case ValueType::U32:
            return read_one_or_many(in, array, 4, read_integer<uint32_t>);
        case ValueType::I32:
            return read_one_or_many(in, array, 4, read_integer<int32_t>);
        case ValueType::U64:
            return read_one_or_many(in, array, 8, read_integer<uint64_t>);
        case ValueType::I64:
            return read_one_or_many(in, array, 8, read_integer<int64_t>);
        case ValueType::F32:
            return read_one_or_many(in, array, 4,
                                    [](Reader& r) { return double(r.read<float>()); });
        case ValueType::F64:
            return read_one_or_many(in, array, 8, [](Reader& r) { return r.read<double>(); });
        case ValueType::Bool:
            return read_one_or_many(in, array, 1, read_bool);
        case ValueType::String:
            return read_one_or_many(in, array, 8, [](Reader& r) { return r.string(); });
        case ValueType::Array:
            break;
    }
    fail("unsupported value type " + std::to_string(uint32_t(type)));
}

GgufTensor read_tensor(Reader& in, const std::string& name) {
    const auto rank = in.read<uint32_t>();
    if (rank < 1 || rank > kMaxDims) fail("tensor '" + name + "' has an unsupported rank");
    GgufTensor t;
    t.shape.resize(rank);
    int64_t elements = 1;
    for (auto dim = t.shape.rbegin(); dim != t.shape.rend(); ++dim) {
        *dim = read_integer<uint64_t>(in);
        if (*dim < 1 || __builtin_mul_overflow(elements, *dim, &elements))
            fail("tensor '" + name + "' has an invalid shape");
    }
    t.type = in.read<GgmlType>();
    t.offset = in.read<uint64_t>();
    const GgmlBlock block = ggml_block(t.type);
    int64_t bytes = 0;
    if (t.shape.back() % block.elements != 0 ||
        __builtin_mul_overflow(elements / block.elements, block.bytes, &bytes))
        fail("tensor '" + name + "' has a shape its type cannot store");
    t.bytes = uint64_t(bytes);
    return t;
}

uint64_t round_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::string split_suffix(int64_t index, int64_t count) {
    char text[32];
    std::snprintf(text, sizeof(text), "-%05d-of-%05d.gguf", int(index + 1), int(count));
    return text;
}

}  // namespace

GgmlBlock ggml_block(GgmlType type) {
    switch (type) {
        case GgmlType::F32:
            return {1, 4};
        case GgmlType::F16:
        case GgmlType::BF16:
            return {1, 2};
        case GgmlType::Q8_0:
            return {32, 34};
        case GgmlType::IQ4_NL:
            return {32, 18};
        case GgmlType::Q2_K:
            return {256, 84};
        case GgmlType::Q3_K:
            return {256, 110};
        case GgmlType::Q4_K:
            return {256, 144};
        case GgmlType::Q5_K:
            return {256, 176};
    }
    fail("unsupported tensor type " + std::to_string(uint32_t(type)));
}

void GgufMetadata::add(std::string key, GgufValue value) {
    const auto [it, added] = values_.try_emplace(std::move(key), std::move(value));
    if (!added) fail("duplicate key '" + it->first + "'");
}

GgufHeader parse_gguf_header(std::span<const std::byte> file) {
    Reader in(file);
    if (file.size() < 4 || std::memcmp(file.data(), "GGUF", 4) != 0) fail("not a GGUF file");
    in.read<uint32_t>();
    if (const auto version = in.read<uint32_t>(); version != kVersion)
        fail("unsupported version " + std::to_string(version));
    const auto tensor_count = in.read<uint64_t>();
    const auto key_count = in.read<uint64_t>();

    GgufHeader header;
    for (uint64_t i = 0; i < key_count; ++i) {
        std::string key(in.string());
        header.metadata.add(std::move(key), read_value(in));
    }
    int64_t alignment = kDefaultAlignment;
    if (header.metadata.contains("general.alignment"))
        alignment = header.metadata.get<int64_t>("general.alignment");
    if (alignment < 1 || alignment > (1 << 30) || !std::has_single_bit(uint64_t(alignment)))
        fail("'general.alignment' must be a power of two");

    uint64_t next = 0;
    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name(in.string());
        GgufTensor tensor = read_tensor(in, name);
        if (tensor.offset != next) fail("tensor '" + name + "' does not follow the one before it");
        if (next > file.size() || tensor.bytes > file.size() - next)
            fail("tensor '" + name + "' extends past the end of the file");
        next = round_up(next + tensor.bytes, uint64_t(alignment));
        const auto [it, added] = header.tensors.try_emplace(std::move(name), std::move(tensor));
        if (!added) fail("duplicate tensor '" + it->first + "'");
    }
    const uint64_t data = round_up(in.position(), uint64_t(alignment));
    for (auto& [name, tensor] : header.tensors) {
        tensor.offset += data;
        if (tensor.offset > file.size() || tensor.bytes > file.size() - tensor.offset)
            fail("tensor '" + name + "' extends past the end of the file");
    }
    return header;
}

GgufModel::GgufModel(const std::filesystem::path& first_file) {
    const auto open = [&](const std::filesystem::path& path) {
        files_.emplace_back(path);
        paths_.push_back(path);
        try {
            return parse_gguf_header(files_.back().bytes());
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(path.string() + ": " + e.what());
        }
    };
    header_ = open(first_file);
    if (!metadata().contains("split.count")) return;

    const auto count = metadata().get<int64_t>("split.count");
    if (count < 1 || count > kMaxSplits) fail("'split.count' is out of range");
    if (metadata().get<int64_t>("split.no") != 0)
        fail(first_file.string() + " is not the first file of the split");
    const std::string name = first_file.filename().string();
    const std::string suffix = split_suffix(0, count);
    if (!name.ends_with(suffix)) fail(first_file.string() + " must end with " + suffix);
    const std::string stem = name.substr(0, name.size() - suffix.size());

    for (int64_t i = 1; i < count; ++i) {
        const auto path = first_file.parent_path() / (stem + split_suffix(i, count));
        GgufHeader part = open(path);
        if (part.metadata.get<int64_t>("split.no") != i ||
            part.metadata.get<int64_t>("split.count") != count)
            fail(path.string() + " belongs to another split");
        for (auto& [tensor_name, tensor] : part.tensors) {
            tensor.file = size_t(i);
            if (!header_.tensors.try_emplace(tensor_name, std::move(tensor)).second)
                fail("duplicate tensor '" + tensor_name + "'");
        }
    }
    if (int64_t(tensors().size()) != metadata().get<int64_t>("split.tensors.count"))
        fail("the split has " + std::to_string(tensors().size()) +
             " tensors, not the number in 'split.tensors.count'");
}

const GgufTensor& GgufModel::tensor(std::string_view name) const {
    const auto it = tensors().find(name);
    if (it == tensors().end()) fail("missing tensor '" + std::string(name) + "'");
    return it->second;
}

std::span<const std::byte> GgufModel::data(const GgufTensor& tensor) const {
    return files_.at(tensor.file).bytes().subspan(tensor.offset, tensor.bytes);
}

}  // namespace engine
