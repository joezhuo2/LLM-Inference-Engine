#include "engine/server/prometheus.h"

#include <cstdint>
#include <cstdio>

namespace engine::server {

namespace {

std::string number(double v) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.15g", v);
    return text;
}

void header(std::string& out, const std::string& name, const char* type, const char* help) {
    out += "# HELP " + name + " " + help + "\n# TYPE " + name + " " + type + "\n";
}

void value(std::string& out, const std::string& name, const char* type, const char* help,
           double v) {
    header(out, name, type, help);
    out += name + " " + number(v) + "\n";
}

void histogram(std::string& out, const std::string& name, const char* help, const Histogram& h) {
    header(out, name, "histogram", help);
    int64_t total = 0;
    for (size_t i = 0; i < h.counts.size(); ++i) {
        total += h.counts[i];
        const std::string le = i < h.bounds.size() ? number(h.bounds[i]) : "+Inf";
        out += name + "_bucket{le=\"" + le + "\"} " + std::to_string(total) + "\n";
    }
    out += name + "_sum " + number(h.sum) + "\n" + name + "_count " + std::to_string(total) + "\n";
}

}  // namespace

bool wants_prometheus(std::string_view accept) {
    return accept.find("text/plain") != std::string_view::npos ||
           accept.find("application/openmetrics-text") != std::string_view::npos;
}

std::string prometheus_text(const MetricsSnapshot& m) {
    const Counters& c = m.counters;
    std::string out;
    value(out, "llmie_requests_waiting", "gauge", "Requests waiting to run.", c.waiting);
    value(out, "llmie_requests_running", "gauge", "Requests in the running batch.", c.running);
    value(out, "llmie_requests_finished_total", "counter", "Requests that reached their end.",
          double(c.finished_total));
    value(out, "llmie_requests_cancelled_total", "counter", "Requests whose client went away.",
          double(c.cancelled_total));
    value(out, "llmie_requests_rejected_total", "counter",
          "Requests refused with 429 because the queue was full.", double(c.rejected_total));
    value(out, "llmie_preemptions_total", "counter", "Times a running request lost its KV blocks.",
          double(c.preemptions_total));
    value(out, "llmie_kv_blocks", "gauge", "KV cache blocks, with the null block.", m.blocks_total);
    value(out, "llmie_kv_blocks_free", "gauge", "KV cache blocks free or reusable.", c.blocks_free);
    value(out, "llmie_output_tokens_total", "counter", "Tokens written to answers.",
          double(c.output_total));
    value(out, "llmie_prefill_tokens_total", "counter", "Tokens of admitted requests.",
          double(c.prefill_total));
    value(out, "llmie_cached_tokens_total", "counter", "Admitted tokens found in the prefix cache.",
          double(c.cached_total));
    value(out, "llmie_drafted_tokens_total", "counter", "Tokens guessed by speculative decoding.",
          double(c.drafted_total));
    value(out, "llmie_draft_accepted_tokens_total", "counter", "Guessed tokens that became output.",
          double(c.draft_accepted_total));
    value(out, "llmie_steps_total", "counter", "Scheduler steps.", double(c.steps_total));
    histogram(out, "llmie_time_to_first_token_seconds",
              "Time from receiving a request to its first token.", m.ttft);
    histogram(out, "llmie_time_per_output_token_seconds",
              "Mean time per token after the first, per request.", m.tpot);
    return out;
}

}  // namespace engine::server
