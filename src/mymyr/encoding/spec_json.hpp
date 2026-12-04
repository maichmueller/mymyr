#pragma once

// The JSON subset of the serialized relation definitions: objects, arrays, strings, integers, booleans and null. The
// writer emits compact text with keys in the order they are written (the callers write them sorted); the reader
// accepts any whitespace and key order. Not part of the interface.

#include "mymyr/core/types.hpp"

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mymyr::encoding::json
{
enum class Type : u8
{
    Null,
    Bool,
    Int,
    String,
    Array,
    Object,
};

struct Value
{
    Type type = Type::Null;
    bool flag = false;
    i64 number = 0;
    std::string text;
    std::vector<Value> items;       // an array's elements, an object's values
    std::vector<std::string> keys;  // an object's keys: keys[i] names items[i]

    [[nodiscard]] const Value* get(std::string_view key) const
    {
        for (usize i = 0; i < keys.size(); ++i)
            if (keys[i] == key)
                return &items[i];
        return nullptr;
    }
};

class Writer
{
public:
    Writer& begin_object() { return open('{'); }
    Writer& end_object() { return close('}'); }
    Writer& begin_array() { return open('['); }
    Writer& end_array() { return close(']'); }
    Writer& key(std::string_view name)
    {
        separate();
        quote(name);
        m_out += ':';
        m_after_key = true;
        return *this;
    }
    Writer& string(std::string_view value)
    {
        separate();
        quote(value);
        return *this;
    }
    Writer& integer(i64 value)
    {
        separate();
        m_out += std::to_string(value);
        return *this;
    }
    Writer& boolean(bool value)
    {
        separate();
        m_out += value ? "true" : "false";
        return *this;
    }
    Writer& null()
    {
        separate();
        m_out += "null";
        return *this;
    }
    [[nodiscard]] std::string take() { return std::move(m_out); }

private:
    Writer& open(char c)
    {
        separate();
        m_out += c;
        m_first = true;
        return *this;
    }
    Writer& close(char c)
    {
        m_out += c;
        m_first = false;
        return *this;
    }
    void separate()
    {
        if (m_after_key)
            m_after_key = false;
        else if (!m_first)
            m_out += ',';
        m_first = false;
    }
    void quote(std::string_view s)
    {
        m_out += '"';
        for (const char c : s)
        {
            const auto u = static_cast<unsigned char>(c);
            if (c == '"' || c == '\\')
            {
                m_out += '\\';
                m_out += c;
            }
            else if (u < 0x20)
            {
                constexpr char hex[] = "0123456789abcdef";
                m_out += "\\u00";
                m_out += hex[u >> 4];
                m_out += hex[u & 15];
            }
            else
                m_out += c;
        }
        m_out += '"';
    }

    std::string m_out;
    bool m_first = true;
    bool m_after_key = false;
};

class Reader
{
public:
    explicit Reader(std::string_view text) : m_text(text) {}

    Value document()
    {
        Value v = value(0);
        space();
        if (m_at != m_text.size())
            fail("text after the value");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& why) const
    {
        throw std::invalid_argument("mymyr: encoding: the serialized definition is not valid JSON: " + why +
                                    " at offset " + std::to_string(m_at));
    }
    void space()
    {
        while (m_at < m_text.size() &&
               (m_text[m_at] == ' ' || m_text[m_at] == '\n' || m_text[m_at] == '\r' || m_text[m_at] == '\t'))
            ++m_at;
    }
    bool literal(std::string_view word)
    {
        if (m_text.substr(m_at, word.size()) != word)
            return false;
        m_at += word.size();
        return true;
    }
    Value value(u32 depth)
    {
        if (depth > 64)
            fail("nesting deeper than 64");
        space();
        if (m_at >= m_text.size())
            fail("a missing value");
        Value v;
        const char c = m_text[m_at];
        if (c == '{')
        {
            ++m_at;
            v.type = Type::Object;
            space();
            if (m_at < m_text.size() && m_text[m_at] == '}')
            {
                ++m_at;
                return v;
            }
            while (true)
            {
                space();
                if (m_at >= m_text.size() || m_text[m_at] != '"')
                    fail("a missing key");
                std::string name = string();
                for (const std::string& key : v.keys)
                    if (key == name)
                        fail("a repeated key '" + name + "'");
                space();
                if (m_at >= m_text.size() || m_text[m_at] != ':')
                    fail("a missing ':'");
                ++m_at;
                v.items.push_back(value(depth + 1));
                v.keys.push_back(std::move(name));
                space();
                if (m_at < m_text.size() && m_text[m_at] == ',')
                    ++m_at;
                else if (m_at < m_text.size() && m_text[m_at] == '}')
                {
                    ++m_at;
                    return v;
                }
                else
                    fail("a missing ',' or '}'");
            }
        }
        if (c == '[')
        {
            ++m_at;
            v.type = Type::Array;
            space();
            if (m_at < m_text.size() && m_text[m_at] == ']')
            {
                ++m_at;
                return v;
            }
            while (true)
            {
                v.items.push_back(value(depth + 1));
                space();
                if (m_at < m_text.size() && m_text[m_at] == ',')
                    ++m_at;
                else if (m_at < m_text.size() && m_text[m_at] == ']')
                {
                    ++m_at;
                    return v;
                }
                else
                    fail("a missing ',' or ']'");
            }
        }
        if (c == '"')
        {
            v.type = Type::String;
            v.text = string();
            return v;
        }
        if (literal("null"))
            return v;
        if (literal("true") || literal("false"))
        {
            v.type = Type::Bool;
            v.flag = m_text[m_at - 4] == 't';  // "true" starts four back; "false" has 'a' there
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9'))
        {
            const char* first = m_text.data() + m_at;
            const char* last = m_text.data() + m_text.size();
            const auto [end, error] = std::from_chars(first, last, v.number);
            if (error != std::errc{} || (end < last && (*end == '.' || *end == 'e' || *end == 'E')))
                fail("a number that is not a 64-bit integer");
            m_at += static_cast<usize>(end - first);
            v.type = Type::Int;
            return v;
        }
        fail(std::string("an unexpected character '") + c + "'");
    }
    std::string string()
    {
        ++m_at;  // the opening quote
        std::string out;
        while (true)
        {
            if (m_at >= m_text.size())
                fail("an unterminated string");
            const char c = m_text[m_at++];
            if (c == '"')
                return out;
            if (static_cast<unsigned char>(c) < 0x20)
                fail("a control character in a string");
            if (c != '\\')
            {
                out += c;
                continue;
            }
            if (m_at >= m_text.size())
                fail("an unterminated escape");
            const char e = m_text[m_at++];
            switch (e)
            {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u':
            {
                u32 code = hex4();
                if (code >= 0xD800 && code < 0xDC00)
                {
                    if (!literal("\\u"))
                        fail("an unpaired surrogate");
                    const u32 low = hex4();
                    if (low < 0xDC00 || low >= 0xE000)
                        fail("an unpaired surrogate");
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                }
                else if (code >= 0xDC00 && code < 0xE000)
                    fail("an unpaired surrogate");
                utf8(out, code);
                break;
            }
            default: fail("an unknown escape");
            }
        }
    }
    u32 hex4()
    {
        if (m_at + 4 > m_text.size())
            fail("a short \\u escape");
        u32 code = 0;
        for (u32 k = 0; k < 4; ++k)
        {
            const char h = m_text[m_at++];
            code <<= 4;
            if (h >= '0' && h <= '9')
                code |= static_cast<u32>(h - '0');
            else if (h >= 'a' && h <= 'f')
                code |= static_cast<u32>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F')
                code |= static_cast<u32>(h - 'A' + 10);
            else
                fail("a bad \\u escape");
        }
        return code;
    }
    static void utf8(std::string& out, u32 code)
    {
        if (code < 0x80)
            out += static_cast<char>(code);
        else if (code < 0x800)
        {
            out += static_cast<char>(0xC0 | (code >> 6));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
        else if (code < 0x10000)
        {
            out += static_cast<char>(0xE0 | (code >> 12));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
        else
        {
            out += static_cast<char>(0xF0 | (code >> 18));
            out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
    }

    std::string_view m_text;
    usize m_at = 0;
};

[[nodiscard]] inline Value parse(std::string_view text) { return Reader(text).document(); }
}
