#include <ggml-backend.h>
#include <ggml.h>
#include <llama.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Dump {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<char> data;
};

struct Capture {
    std::set<std::string> wanted;
    std::map<std::string, Dump> tensors;
    std::string error;
};

std::string dtype_name(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return "F32";
        case GGML_TYPE_F16:
            return "F16";
        case GGML_TYPE_BF16:
            return "BF16";
        case GGML_TYPE_I32:
            return "I32";
        default:
            throw std::runtime_error(std::string("cannot save type ") + ggml_type_name(type));
    }
}

bool on_node(ggml_tensor* t, bool ask, void* user) {
    auto& capture = *static_cast<Capture*>(user);
    const std::string name = t->name;
    if (name.ends_with(')') || !capture.wanted.contains(name.substr(0, name.rfind('-'))))
        return !ask;
    if (ask) return true;
    try {
        if (!ggml_is_contiguous(t)) throw std::runtime_error("is not contiguous");
        Dump d{dtype_name(t->type), {}, std::vector<char>(ggml_nbytes(t))};
        for (int i = ggml_n_dims(t); i-- > 0;) d.shape.push_back(t->ne[i]);
        ggml_backend_tensor_get(t, d.data.data(), 0, d.data.size());
        if (!capture.tensors.emplace(name, std::move(d)).second)
            throw std::runtime_error("is computed twice");
    } catch (const std::exception& e) {
        capture.error = name + " " + e.what();
        return false;
    }
    return true;
}

void save(const std::string& path, const std::map<std::string, Dump>& tensors) {
    std::string header = "{";
    size_t offset = 0;
    for (const auto& [name, d] : tensors) {
        if (offset > 0) header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" + d.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < d.shape.size(); ++i)
            header += (i > 0 ? "," : "") + std::to_string(d.shape[i]);
        header += "],\"data_offsets\":[" + std::to_string(offset) + ",";
        offset += d.data.size();
        header += std::to_string(offset) + "]}";
    }
    header += "}";
    header.resize((header.size() + 7) / 8 * 8, ' ');
    std::ofstream out(path, std::ios::binary);
    const uint64_t size = header.size();
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    out.write(header.data(), std::streamsize(header.size()));
    for (const auto& [name, d] : tensors) out.write(d.data.data(), std::streamsize(d.data.size()));
    if (!out.flush()) throw std::runtime_error("cannot write " + path);
}

void run(int argc, char** argv) {
    const bool gpu = argc > 1 && std::strcmp(argv[1], "--gpu") == 0;
    if (gpu) {
        --argc;
        ++argv;
    }
    if (argc < 4)
        throw std::runtime_error(
            "usage: llamacpp_layers [--gpu] <model.gguf> <out.safetensors> <name>... < token ids");
    Capture capture;
    capture.wanted.insert(argv + 3, argv + argc);
    std::vector<int32_t> ids;
    for (int32_t id; std::cin >> id;) ids.push_back(id);
    if (ids.empty()) throw std::runtime_error("no token ids on standard input");
    const auto count = uint32_t(ids.size());

    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = {nullptr};
    const llama_model_tensor_buft_override experts_on_cpu[] = {
        {"ffn_(up|down|gate)_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    if (gpu) {
        mp.n_gpu_layers = -1;
        mp.tensor_buft_overrides = experts_on_cpu;
    } else {
        mp.devices = no_devices;
    }
    mp.use_extra_bufts = false;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error(std::string("cannot load ") + argv[1]);
    auto cp = llama_context_default_params();
    cp.n_ctx = count + 1;
    cp.n_batch = cp.n_ubatch = count;
    cp.op_offload = false;
    cp.n_threads = cp.n_threads_batch = int32_t(std::thread::hardware_concurrency());
    cp.cb_eval = on_node;
    cp.cb_eval_user_data = &capture;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("cannot create a context");

    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    for (llama_pos pos = 0; pos < llama_pos(count); ++pos) {
        const int32_t row = llama_batch_ext_add_token(batch, 0, ids[size_t(pos)]);
        if (row < 0 || !llama_batch_ext_set_pos(batch, row, &pos) ||
            !llama_batch_ext_set_output_logits(batch, row, true))
            throw std::runtime_error("cannot add token " + std::to_string(ids[size_t(pos)]));
    }
    const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (!capture.error.empty()) throw std::runtime_error(capture.error);
    if (status != 0) throw std::runtime_error("llama_process returned " + std::to_string(status));

    std::set<std::string> found;
    for (const auto& [name, d] : capture.tensors) found.insert(name.substr(0, name.rfind('-')));
    for (const auto& name : capture.wanted)
        if (!found.contains(name)) throw std::runtime_error("the graph has no '" + name + "'");
    Dump input{"I32", {int64_t(count)}, std::vector<char>(ids.size() * sizeof(int32_t))};
    std::memcpy(input.data.data(), ids.data(), input.data.size());
    capture.tensors.emplace("input_ids", std::move(input));
    save(argv[2], capture.tensors);
    std::cout << argv[2] << ": " << count << " tokens, " << capture.tensors.size() << " tensors\n";
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "llamacpp_layers: " << e.what() << "\n";
        return 1;
    }
}
