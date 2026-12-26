#pragma once

#include <cstddef>
#include <vector>

#include "engine/bench/trace.h"
#include "engine/core/stream.h"

struct CUevent_st;

namespace engine {

class OpTimer {
public:
    explicit OpTimer(Stream stream) : stream_(stream) {}
    ~OpTimer();
    OpTimer(const OpTimer&) = delete;
    OpTimer& operator=(const OpTimer&) = delete;

    void start();
    void mark(const char* op);
    std::vector<OpTimes> read() const;

private:
    void record(size_t index);

    Stream stream_;
    std::vector<CUevent_st*> events_;
    std::vector<const char*> ops_;
};

}  // namespace engine
