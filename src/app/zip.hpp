// =============================================================================
// zip.hpp — Puts several files into one .zip archive, without compression.
// =============================================================================
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gensim::app {

struct File { std::string name, bytes; };

inline std::uint32_t crc32(const std::string& bytes) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t n = 0; n < 256; ++n) {
            std::uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320U ^ (c >> 1) : c >> 1;
            t[n] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xFFFFFFFFU;
    for (const char ch : bytes) c = table[(c ^ static_cast<unsigned char>(ch)) & 0xFF] ^ (c >> 8);
    return ~c;
}

/// Names must be plain ASCII.
inline std::string zip(const std::vector<File>& files) {
    std::string out, directory;
    auto put = [](std::string& to, std::uint64_t x, int bytes) {
        for (int k = 0; k < bytes; ++k) to += static_cast<char>(x >> 8 * k & 0xFF);
    };
    for (const File& f : files) {
        const std::uint64_t at = out.size();
        if (at + f.bytes.size() > 0xF0000000U) throw std::length_error("Too much data for one zip file");
        std::string common;                        // shared by both kinds of header
        put(common, 20, 2);                        // needs version 2.0
        put(common, 0, 4);                         // no flags, not compressed
        put(common, 0x00210000, 4);                // 1980-01-01: equal content gives equal files
        put(common, crc32(f.bytes), 4);
        put(common, f.bytes.size(), 4);
        put(common, f.bytes.size(), 4);
        put(common, f.name.size(), 2);
        put(common, 0, 2);
        out += "PK\3\4" + common + f.name + f.bytes;
        directory += "PK\1\2";
        put(directory, 20, 2);
        directory += common;
        put(directory, 0, 10);                     // no comment, first disk, no attributes
        put(directory, at, 4);
        directory += f.name;
    }
    const std::uint64_t begin = out.size();
    out += directory + "PK\5\6";
    put(out, 0, 4);
    put(out, files.size(), 2);
    put(out, files.size(), 2);
    put(out, directory.size(), 4);
    put(out, begin, 4);
    put(out, 0, 2);
    return out;
}

}  // namespace gensim::app
