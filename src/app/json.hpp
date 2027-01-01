// =============================================================================
// json.hpp — Minimal JSON value, parser and writer for the gensim app.
// =============================================================================
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace gensim::app {

class Json {
public:
    using Array  = std::vector<Json>;
    using Object = std::map<std::string, Json>;

    Json() = default;                                 // null
    Json(std::nullptr_t) {}
    Json(bool b) : v_{b} {}
    Json(double x) : v_{x} {}
    Json(int x) : v_{double(x)} {}
    Json(std::size_t x) : v_{double(x)} {}
    Json(const char* s) : v_{std::string(s)} {}
    Json(std::string s) : v_{std::move(s)} {}
    Json(Array a) : v_{std::move(a)} {}
    Json(Object o) : v_{std::move(o)} {}

    [[nodiscard]] bool is_null()   const { return std::holds_alternative<std::monostate>(v_); }
    [[nodiscard]] bool is_number() const { return std::holds_alternative<double>(v_); }
    [[nodiscard]] bool is_string() const { return std::holds_alternative<std::string>(v_); }

    // Typed access; throws std::invalid_argument with `what` in the message.
    [[nodiscard]] double number(const std::string& what) const { return get<double>(what, "a number"); }
    [[nodiscard]] bool   boolean(const std::string& what) const { return get<bool>(what, "true or false"); }
    [[nodiscard]] const std::string& string(const std::string& what) const { return get<std::string>(what, "text"); }
    [[nodiscard]] const Array&  array(const std::string& what) const { return get<Array>(what, "a list"); }
    [[nodiscard]] const Object& object(const std::string& what) const { return get<Object>(what, "an object"); }

    /// Member of an object, or null if absent.
    [[nodiscard]] const Json& operator[](const std::string& key) const {
        static const Json null;
        const auto* o = std::get_if<Object>(&v_);
        if (!o) return null;
        auto it = o->find(key);
        return it == o->end() ? null : it->second;
    }

    [[nodiscard]] std::string dump() const {
        std::string out;
        write(out);
        return out;
    }

    /// Throws std::invalid_argument on malformed input.
    [[nodiscard]] static Json parse(std::string_view text) {
        Parser p{text};
        Json j = p.value(0);
        p.space();
        if (p.i != text.size()) p.fail();
        return j;
    }

private:
    template <typename T>
    const T& get(const std::string& what, const char* type) const {
        if (const T* p = std::get_if<T>(&v_)) return *p;
        throw std::invalid_argument(what + " must be " + type);
    }

    static void write_string(std::string& out, const std::string& s) {
        out += '"';
        for (char c : s) {
            if (c == '"' || c == '\\') { out += '\\'; out += c; }
            else if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else out += c;
        }
        out += '"';
    }

    void write(std::string& out) const {
        if (is_null()) out += "null";
        else if (auto* b = std::get_if<bool>(&v_)) out += *b ? "true" : "false";
        else if (auto* x = std::get_if<double>(&v_)) {
            if (!std::isfinite(*x)) { out += "null"; return; }
            char buf[32];
            const bool whole = *x == std::floor(*x) && std::abs(*x) < 1e15;
            const auto end = whole ? std::to_chars(buf, buf + sizeof buf, static_cast<long long>(*x))
                                   : std::to_chars(buf, buf + sizeof buf, *x);   // exact round trip
            out.append(buf, end.ptr);
        }
        else if (auto* s = std::get_if<std::string>(&v_)) write_string(out, *s);
        else if (auto* a = std::get_if<Array>(&v_)) {
            out += '[';
            for (std::size_t k = 0; k < a->size(); ++k) {
                if (k) out += ',';
                (*a)[k].write(out);
            }
            out += ']';
        } else {
            out += '{';
            bool first = true;
            for (const auto& [key, value] : std::get<Object>(v_)) {
                if (!first) out += ',';
                first = false;
                write_string(out, key);
                out += ':';
                value.write(out);
            }
            out += '}';
        }
    }

    struct Parser {
        std::string_view s;
        std::size_t i = 0;

        [[noreturn]] void fail() const {
            throw std::invalid_argument("Invalid JSON at character " + std::to_string(i + 1));
        }
        void space() {
            while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
        }
        bool accept(char c) {
            space();
            if (i < s.size() && s[i] == c) { ++i; return true; }
            return false;
        }
        void expect(char c) { if (!accept(c)) fail(); }
        bool word(std::string_view w) {
            if (s.substr(i, w.size()) != w) return false;
            i += w.size();
            return true;
        }

        Json value(int depth) {
            if (depth > 32) fail();
            space();
            if (i >= s.size()) fail();
            switch (s[i]) {
            case '{': {
                ++i;
                Object o;
                if (accept('}')) return o;
                do {
                    space();
                    std::string key = text();
                    expect(':');
                    o.insert_or_assign(std::move(key), value(depth + 1));
                } while (accept(','));
                expect('}');
                return o;
            }
            case '[': {
                ++i;
                Array a;
                if (accept(']')) return a;
                do a.push_back(value(depth + 1)); while (accept(','));
                expect(']');
                return a;
            }
            case '"': return text();
            case 't': if (word("true"))  return true;  fail();
            case 'f': if (word("false")) return false; fail();
            case 'n': if (word("null"))  return {};    fail();
            default:  return number();
            }
        }

        Json number() {
            const std::size_t start = i;
            while (i < s.size() && std::string_view("+-.0123456789eE").find(s[i]) != s.npos) ++i;
            const std::string t(s.substr(start, i - start));
            std::size_t used = 0;
            double x = 0;
            try { x = std::stod(t, &used); } catch (const std::exception&) { fail(); }
            if (used != t.size() || !std::isfinite(x)) fail();
            return x;
        }

        std::string text() {
            if (i >= s.size() || s[i] != '"') fail();
            ++i;
            std::string out;
            while (true) {
                if (i >= s.size()) fail();
                char c = s[i++];
                if (c == '"') return out;
                if (c != '\\') { out += c; continue; }
                if (i >= s.size()) fail();
                switch (c = s[i++]) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case '"': case '\\': case '/': out += c; break;
                case 'u': {
                    if (i + 4 > s.size()) fail();
                    unsigned code = 0;
                    for (int k = 0; k < 4; ++k) {
                        const auto d = std::string_view("0123456789abcdef").find(
                            static_cast<char>(s[i] | (s[i] >= 'A' ? 0x20 : 0)));
                        if (d == std::string_view::npos) fail();
                        code = code * 16 + static_cast<unsigned>(d);
                        ++i;
                    }
                    if (code < 0x80) out += static_cast<char>(code);
                    else if (code < 0x800) {
                        out += static_cast<char>(0xC0 | (code >> 6));
                        out += static_cast<char>(0x80 | (code & 0x3F));
                    } else {            // surrogate pairs are not needed here
                        out += static_cast<char>(0xE0 | (code >> 12));
                        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                        out += static_cast<char>(0x80 | (code & 0x3F));
                    }
                    break;
                }
                default: fail();
                }
            }
        }
    };

    std::variant<std::monostate, bool, double, std::string, Array, Object> v_;
};

}  // namespace gensim::app
