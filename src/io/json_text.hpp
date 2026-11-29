#pragma once

// What the JSON formats share (tasks 6.4 and 8.2): model files
// (model_file.cpp) and vehicle files (vehicle_file.cpp). Internal to src/io.
//
// Writing goes through nlohmann::ordered_json, so that keys keep the order
// they are written in, and a printer of its own that keeps short objects
// and arrays on one line. Numbers are printed by nlohmann's shortest
// round-trip form, so each reads back as the same double; infinite values,
// which JSON cannot hold, are the strings "inf" and "-inf".
//
// Reading checks every object's keys against those it may have and names the
// place of every error in the file.

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

// No implicit conversions from a JSON value: each is read through get<>(),
// and the helpers below that share a name for writing and reading cannot be
// confused.
#define JSON_USE_IMPLICIT_CONVERSIONS 0
#include <nlohmann/json.hpp>

#include "mbd/core/core.hpp"
#include "mbd/forces/curve.hpp"

namespace mbd::io::json {

using Json = nlohmann::ordered_json;

constexpr std::size_t kWidth = 100;   // the printer's line length

// --- Writing ----------------------------------------------------------------

[[noreturn]] inline void cannot_write(const std::string& where, const std::string& what)
{
    throw MbdError("MBD-I008: " + where + ": " + what + " cannot be written to a file");
}

inline Json real(Real x, const std::string& where)
{
    if (std::isnan(x)) cannot_write(where, "a value that is not a number");
    if (std::isinf(x)) return Json(x > 0.0 ? "inf" : "-inf");
    return Json(x);
}

inline Json reals(const std::vector<Real>& x, const std::string& where)
{
    Json a = Json::array();
    for (const Real v : x) a.push_back(real(v, where));
    return a;
}

inline Json vec(const Vec3& v, const std::string& where)
{
    return Json::array({real(v.x(), where), real(v.y(), where), real(v.z(), where)});
}

inline Json mat(const Mat3& M, const std::string& where)
{
    Json rows = Json::array();
    for (Index r = 0; r < 3; ++r) rows.push_back(vec(Vec3(M.row(r).transpose()), where));
    return rows;
}

inline Json curve(const Curve& c, const std::string& where)
{
    Json j;
    if (c.is_table()) {
        j["x"] = reals(c.table_x(), where);
        j["y"] = reals(c.table_y(), where);
    } else if (c.is_bushing()) {
        const BushingShape& p = c.bushing_shape();
        Json s;
        s["stiffness"] = real(p.stiffness, where);
        s["linear_range"] = real(p.linear_range, where);
        s["stop"] = real(p.stop, where);
        s["stop_stiffness"] = real(p.stop_stiffness, where);
        j["shape"] = s;
    } else {
        j["slope"] = real(c.line_slope(), where);
        j["offset"] = real(c.line_offset(), where);
    }
    return j;
}

/// j on one line, with a space after each comma and colon.
inline std::string one_line(const Json& j)
{
    if (!j.is_structured()) return j.dump();
    std::string s = j.is_object() ? "{" : "[";
    bool first = true;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (!first) s += ", ";
        first = false;
        if (j.is_object()) s += Json(it.key()).dump() + ": ";
        s += one_line(it.value());
    }
    return s + (j.is_object() ? "}" : "]");
}

/// j as text: on one line where it fits within kWidth columns (starting at
/// `column`), otherwise one entry per line, indented.
inline void print(const Json& j, std::size_t indent, std::size_t column, std::string& out)
{
    const std::string line = one_line(j);
    if (!j.is_structured() || j.empty() || column + line.size() <= kWidth) {
        out += line;
        return;
    }
    const std::string pad(indent + 2, ' ');
    out += j.is_object() ? "{\n" : "[\n";
    std::size_t k = 0;
    for (auto it = j.begin(); it != j.end(); ++it, ++k) {
        out += pad;
        std::size_t at = pad.size();
        if (j.is_object()) {
            const std::string key = Json(it.key()).dump() + ": ";
            out += key;
            at += key.size();
        }
        print(it.value(), indent + 2, at, out);
        out += k + 1 < j.size() ? ",\n" : "\n";
    }
    out += std::string(indent, ' ') + (j.is_object() ? "}" : "]");
}

/// j as a file's text.
inline std::string printed(const Json& j)
{
    std::string out;
    print(j, 0, 0, out);
    return out + "\n";
}

// --- Reading ----------------------------------------------------------------

[[noreturn]] inline void fail(const char* code, const std::string& where, const std::string& what)
{
    throw MbdError(std::string(code) + ": " + (where.empty() ? "the file" : where) + ": " + what);
}

inline std::string kind_of(const Json& j)
{
    if (j.is_object()) return "an object";
    if (j.is_array()) return "a list";
    if (j.is_string()) return "the text " + j.dump();
    if (j.is_boolean()) return j.get<bool>() ? "true" : "false";
    if (j.is_null()) return "null";
    return "the number " + j.dump();
}

inline std::string place(const std::string& where, const std::string& key)
{
    return where.empty() ? key : where + "." + key;
}

inline std::string item(const std::string& where, std::size_t k)
{
    return where + "[" + std::to_string(k) + "]";
}

/// An object of the file and the keys it may have: any other key is an
/// error (MBD-I004), and a key it must have and has not is one too (I005).
class Fields {
public:
    Fields(const Json& j, std::string where, std::initializer_list<const char*> keys) : j_(j), where_(std::move(where))
    {
        if (!j.is_object()) fail("MBD-I006", where_, "expected an object, found " + kind_of(j));
        for (auto it = j.begin(); it != j.end(); ++it) {
            bool known = false;
            for (const char* key : keys) known = known || it.key() == key;
            if (!known) {
                std::string list;
                for (const char* key : keys) list += (list.empty() ? "" : ", ") + std::string(key);
                fail("MBD-I004", where_, "unknown key '" + it.key() + "'; the keys here are " + list);
            }
        }
    }

    bool has(const char* key) const { return j_.contains(key); }

    const Json& operator[](const char* key) const
    {
        if (!has(key)) fail("MBD-I005", where_, "the key '" + std::string(key) + "' is missing");
        return j_.at(key);
    }

    std::string at(const char* key) const { return place(where_, key); }
    const std::string& where() const { return where_; }

private:
    const Json& j_;
    std::string where_;
};

inline Real real(const Json& j, const std::string& where, bool infinite_allowed = false)
{
    if (j.is_number()) {
        const Real x = j.get<Real>();
        if (!std::isfinite(x)) fail("MBD-I006", where, "the number " + j.dump() + " is out of range");
        return x;
    }
    if (infinite_allowed && j.is_string()) {
        if (j.get<std::string>() == "inf") return std::numeric_limits<Real>::infinity();
        if (j.get<std::string>() == "-inf") return -std::numeric_limits<Real>::infinity();
    }
    fail("MBD-I006", where,
         std::string("expected a number") + (infinite_allowed ? " (or \"inf\" or \"-inf\")" : "") + ", found "
             + kind_of(j));
}

inline int integer(const Json& j, const std::string& where)
{
    if (j.is_number_integer()) {
        const long long n = j.get<long long>();
        if (n >= std::numeric_limits<int>::min() && n <= std::numeric_limits<int>::max()) return static_cast<int>(n);
    }
    fail("MBD-I006", where, "expected a whole number, found " + kind_of(j));
}

inline std::string text(const Json& j, const std::string& where)
{
    if (!j.is_string()) fail("MBD-I006", where, "expected a text in quotes, found " + kind_of(j));
    return j.get<std::string>();
}

inline const Json& list(const Json& j, const std::string& where)
{
    if (!j.is_array()) fail("MBD-I006", where, "expected a list, found " + kind_of(j));
    return j;
}

inline std::vector<Real> reals(const Json& j, const std::string& where)
{
    std::vector<Real> x;
    for (std::size_t k = 0; k < list(j, where).size(); ++k) x.push_back(real(j[k], item(where, k)));
    return x;
}

inline Vec3 vec(const Json& j, const std::string& where)
{
    if (!j.is_array() || j.size() != 3) fail("MBD-I006", where, "expected 3 numbers, found " + kind_of(j));
    return Vec3(real(j[0], item(where, 0)), real(j[1], item(where, 1)), real(j[2], item(where, 2)));
}

inline Mat3 mat(const Json& j, const std::string& where)
{
    if (!j.is_array() || j.size() != 3) fail("MBD-I006", where, "expected 3 rows of 3 numbers, found " + kind_of(j));
    Mat3 M;
    for (std::size_t r = 0; r < 3; ++r) M.row(static_cast<Index>(r)) = vec(j[r], item(where, r)).transpose();
    return M;
}

/// The constructors' own checks, with the place in the file added.
template <class Make>
auto made(const std::string& where, Make&& make) -> decltype(make())
{
    try {
        return make();
    } catch (const MbdError& e) {
        throw MbdError(std::string(e.what()) + " (at " + where + " in the file)");
    }
}

inline Curve curve(const Json& j, const std::string& where)
{
    const Fields f(j, where, {"slope", "offset", "x", "y", "shape"});
    const int kinds = (f.has("x") || f.has("y")) + (f.has("slope") || f.has("offset")) + f.has("shape");
    if (kinds > 1) {
        fail("MBD-I006", where, "a curve is either a table (x, y), a line (slope, offset) or a bushing's shape");
    }
    if (f.has("x") || f.has("y")) {
        const std::vector<Real> x = reals(f["x"], f.at("x")), y = reals(f["y"], f.at("y"));
        return made(where, [&] { return Curve::table(x, y); });
    }
    if (f.has("shape")) {
        const std::string at = f.at("shape");
        const Fields s(f["shape"], at, {"stiffness", "linear_range", "stop", "stop_stiffness"});
        BushingShape p;   // each number optional, its default the C++ one
        if (s.has("stiffness")) p.stiffness = real(s["stiffness"], s.at("stiffness"));
        if (s.has("linear_range")) p.linear_range = real(s["linear_range"], s.at("linear_range"));
        if (s.has("stop")) p.stop = real(s["stop"], s.at("stop"));
        if (s.has("stop_stiffness")) p.stop_stiffness = real(s["stop_stiffness"], s.at("stop_stiffness"));
        return made(at, [&] { return Curve::bushing(p); });
    }
    return Curve::linear(f.has("slope") ? real(f["slope"], f.at("slope")) : 0.0,
                         f.has("offset") ? real(f["offset"], f.at("offset")) : 0.0);
}

/// Parsed text, each object's keys checked for one given twice (which the
/// parser would otherwise keep one of without a word).
inline Json parse(const std::string& source)
{
    std::vector<std::set<std::string>> keys;
    const Json::parser_callback_t check = [&keys](int, Json::parse_event_t event, Json& parsed) {
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(parsed.get<std::string>()).second) {
            throw MbdError("MBD-I004: the key '" + parsed.get<std::string>() + "' is given twice in one object");
        }
        return true;
    };
    try {
        return Json::parse(source, check);
    } catch (const Json::exception& e) {   // a number beyond a double's range included
        throw MbdError(std::string("MBD-I002: not valid JSON: ") + e.what());
    }
}

} // namespace mbd::io::json
