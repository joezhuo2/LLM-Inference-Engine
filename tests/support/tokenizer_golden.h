#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "engine/tokenizer/tokenizer.h"

namespace engine::test {

inline void expect_tokenizer_golden(const Tokenizer& tok, const std::filesystem::path& golden,
                                    const std::vector<std::string>& hidden = {}) {
    const auto cases = nlohmann::json::parse(std::ifstream(golden)).at("cases");
    ASSERT_FALSE(cases.empty());
    int failures = 0;
    for (const auto& c : cases) {
        const auto text = c.at("text").get<std::string>();
        const auto ids = c.at("ids").get<std::vector<int32_t>>();
        auto wanted = c.at("decoded").get<std::string>();
        for (const std::string& token : hidden)
            for (size_t at; (at = wanted.find(token)) != std::string::npos;)
                wanted.erase(at, token.size());
        const auto encoded = tok.encode(text, true);
        const auto decoded = tok.decode(ids);
        if (encoded == ids && decoded == wanted) continue;
        if (++failures <= 10) {
            ADD_FAILURE() << "text " << nlohmann::json(text).dump() << ": encoded "
                          << nlohmann::json(encoded).dump() << ", expected " << c.at("ids").dump()
                          << "; decoded " << nlohmann::json(decoded).dump() << ", expected "
                          << nlohmann::json(wanted).dump();
        }
    }
    EXPECT_EQ(failures, 0) << "of " << cases.size() << " cases";
}

}  // namespace engine::test
