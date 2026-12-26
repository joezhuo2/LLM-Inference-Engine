#include "engine/runtime/op_timer.h"

#include <cuda_runtime.h>

#include <algorithm>

#include "kernels/cuda_check.h"

namespace engine {

OpTimer::~OpTimer() {
    for (CUevent_st* event : events_) cudaEventDestroy(event);
}

void OpTimer::record(size_t index) {
    if (index == events_.size()) {
        CUevent_st* event = nullptr;
        CUDA_CHECK(cudaEventCreate(&event));
        events_.push_back(event);
    }
    CUDA_CHECK(cudaEventRecord(events_[index], stream_));
}

void OpTimer::start() {
    ops_.clear();
    record(0);
}

void OpTimer::mark(const char* op) {
    ops_.push_back(op);
    record(ops_.size());
}

std::vector<OpTimes> OpTimer::read() const {
    std::vector<OpTimes> out;
    for (size_t i = 0; i < ops_.size(); ++i) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, events_[i], events_[i + 1]));
        auto at =
            std::find_if(out.begin(), out.end(), [&](const OpTimes& o) { return o.op == ops_[i]; });
        if (at == out.end()) at = out.insert(out.end(), OpTimes{ops_[i], {}});
        at->us.push_back(double(ms) * 1e3);
    }
    return out;
}

}  // namespace engine
