// Vehicle files (plan task 8.2, decision D76): a VehicleTemplate as JSON and
// back. See include/mbd/io/vehicle_file.hpp and docs/vehicle-files.md.
//
// The reader, the writer and the schema all go through the one list of a
// template's fields (src/vehicle/vehicle_fields.hpp), as a tree of the
// paths' names: what the reader accepts, the writer writes and the schema
// describes cannot drift apart. The reader walks the file against the tree,
// so that a key that is not in it is an error, then writes the values into
// the template in the list's order (a left table before the right one that
// starts as its mirror image), whatever the file's order, and last asks each
// field that was not given whether the car needs it.

#include "mbd/io/vehicle_file.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../vehicle/vehicle_fields.hpp"
#include "file_text.hpp"
#include "json_text.hpp"

#include "mbd/forces/magic_formula.hpp"
#include "mbd/forces/simple_tyres.hpp"
#include "mbd/io/table_file.hpp"
#include "mbd/io/tir_file.hpp"
#include "mbd/vehicle/mass_properties.hpp"

namespace mbd::io {
namespace {

using namespace mbd::io::json;
using mbd::detail::VehicleField;
using mbd::detail::VehicleFields;
using mbd::detail::VehiclePart;

const char* const kFormat = "multibody vehicle";
const char* const kSetFormat = "multibody parameter set";
constexpr int kVersion = 1;

// --- The tree of the paths' names -------------------------------------------

/// "a.b[2].c" as a, b, [2], c.
std::vector<std::string> tokens(const std::string& path)
{
    std::vector<std::string> out(1);
    for (const char c : path) {
        if (c == '.') {
            out.emplace_back();
        } else {
            if (c == '[') out.emplace_back();
            out.back() += c;
        }
    }
    return out;
}

/// A name's place in the tree: an object with members, a list with items
/// ("[0]", "[1]", ...), or a leaf: a field or a part.
struct Node {
    std::vector<std::pair<std::string, std::unique_ptr<Node>>> children;
    int field{-1};
    int part{-1};
    bool list{false};
    bool any_length{false};   ///< A list whose length is the car's

    const Node* find(const std::string& name) const
    {
        for (const auto& c : children) {
            if (c.first == name) return c.second.get();
        }
        return nullptr;
    }
    Node& at(const std::string& name)
    {
        for (const auto& c : children) {
            if (c.first == name) return *c.second;
        }
        if (name.front() == '[') list = true;
        children.emplace_back(name, std::make_unique<Node>());
        return *children.back().second;
    }
};

Node tree_of(const VehicleFields& f)
{
    Node root;
    const auto node = [&root](const std::string& path) -> Node& {
        Node* n = &root;
        for (const std::string& t : tokens(path)) n = &n->at(t);
        return *n;
    };
    for (std::size_t i = 0; i < f.list.size(); ++i) node(f.list[i].info.path).field = static_cast<int>(i);
    for (std::size_t i = 0; i < f.parts.size(); ++i) node(f.parts[i].path).part = static_cast<int>(i);
    for (const std::string& path : f.lists) {
        Node& n = node(path);
        n.list = n.any_length = true;
    }
    return root;
}

// --- Files named in a file --------------------------------------------------

/// Where a vehicle file's data files are.
struct Folder {
    std::filesystem::path directory;

    /// The text of the file that `j` names at `where`, and its name.
    std::pair<std::string, std::string> read(const Json& j, const std::string& where) const
    {
        const std::string name = text(j, where);
        const std::filesystem::path path(std::u8string(name.begin(), name.end()));
        return {made(where, [&] { return file_text(path.is_absolute() ? path : directory / path, name); }), name};
    }
};

// --- Curves -----------------------------------------------------------------

Curve read_curve(const Json& j, const std::string& where, const VehiclePart& part, const Folder& folder)
{
    Curve c;
    if (j.is_object() && j.contains("file")) {
        const Fields f(j, where, {"file"});
        const auto [source, name] = folder.read(f["file"], f.at("file"));
        std::vector<TableColumn> columns{{part.x_column, part.x_unit}, {part.y_column, part.y_unit}};
        for (const std::string& other : part.other_columns) columns.push_back({other, part.y_unit, false});
        c = made(where, [&, &source = source, &name = name] {
            const Table t = parse_table(source, columns, name);
            return Curve::table(t[part.x_column], t[part.y_column]);
        });
    } else {
        const Fields f(j, where, {"file", "x", "y", "slope", "offset", "shape"});
        c = curve(j, where);
    }
    if (part.not_zero && c.is_zero()) {
        fail("MBD-I009", where, "the curve is zero everywhere; leave the key out for none");
    }
    return c;
}

// --- The aerodynamic map ----------------------------------------------------

const std::array<const char*, 5> kVariables{{"front_height", "rear_height", "pitch", "roll", "yaw"}};

Json aero_map(const AeroMap& m, const std::string& where)
{
    Json j = Json::object();
    for (std::size_t v = 0; v < 5; ++v) {
        if (m.nodes[v].size() == 1) continue;   // the coefficients do not depend on it
        j[kVariables[v]] = reals(m.nodes[v], where);
    }
    Json rows = Json::array();
    for (const Vec6& c : m.values) rows.push_back(reals(std::vector<Real>(c.data(), c.data() + 6), where));
    j["coefficients"] = rows;
    return j;
}

AeroMap read_map(const Json& j, const std::string& where, const Folder& folder)
{
    const Fields f(j, where, {"file", "front_height", "rear_height", "pitch", "roll", "yaw", "coefficients"});
    if (f.has("file")) {
        const Fields only(j, where, {"file"});
        const auto [source, name] = folder.read(only["file"], only.at("file"));
        return made(where, [&, &source = source, &name = name] { return parse_aero_map(source, name); });
    }
    AeroMap m;
    std::size_t count = 1;
    for (std::size_t v = 0; v < 5; ++v) {
        if (!f.has(kVariables[v])) continue;
        m.nodes[v] = reals(f[kVariables[v]], f.at(kVariables[v]));
        const std::vector<Real>& n = m.nodes[v];
        for (std::size_t i = 0; i < n.size(); ++i) {
            if (i > 0 && !(n[i] > n[i - 1])) {
                fail("MBD-I009", f.at(kVariables[v]), "the values must rise from each to the next");
            }
        }
        if (n.empty()) fail("MBD-I009", f.at(kVariables[v]), "a variable needs at least one value");
        count *= n.size();
    }
    const std::string at = f.at("coefficients");
    const Json& rows = list(f["coefficients"], at);
    if (rows.size() != count) {
        fail("MBD-I009", at, "expected " + std::to_string(count) + " rows, one for each point of the grid, found "
                                 + std::to_string(rows.size()));
    }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::vector<Real> x = reals(rows[r], item(at, r));
        if (x.size() != 6) {
            fail("MBD-I006", item(at, r), "expected 6 numbers (A_x, A_y, A_z, B_x, B_y, B_z), found "
                                              + std::to_string(x.size()));
        }
        Vec6 c;
        for (std::size_t k = 0; k < 6; ++k) c(static_cast<Index>(k)) = x[k];
        m.values.push_back(c);
    }
    made(where, [&] { return m.validate(), 0; });
    return m;
}

// --- Tyres ------------------------------------------------------------------

/// A simple tyre's numbers by name, in a file's order.
template <class P>
using Numbers = std::vector<std::pair<const char*, Real P::*>>;

template <class P>
Numbers<P> with_common(Numbers<P> own)
{
    Numbers<P> all{{"free_radius", &P::free_radius},
                   {"vertical_stiffness", &P::vertical_stiffness},
                   {"vertical_damping", &P::vertical_damping},
                   {"nominal_load", &P::nominal_load},
                   {"low_speed", &P::low_speed},
                   {"rolling_resistance", &P::rolling_resistance},
                   {"carcass_stiffness_x", &P::carcass_stiffness_x},
                   {"carcass_stiffness_y", &P::carcass_stiffness_y}};
    all.insert(all.end(), own.begin(), own.end());
    return all;
}

Numbers<LinearTyreParams> linear_numbers()
{
    using P = LinearTyreParams;
    return with_common<P>({{"slip_stiffness", &P::slip_stiffness},
                           {"cornering_stiffness", &P::cornering_stiffness},
                           {"friction", &P::friction},
                           {"trail", &P::trail}});
}

Numbers<FialaTyreParams> fiala_numbers()
{
    using P = FialaTyreParams;
    return with_common<P>({{"slip_stiffness", &P::slip_stiffness},
                           {"cornering_stiffness", &P::cornering_stiffness},
                           {"friction_max", &P::friction_max},
                           {"friction_min", &P::friction_min},
                           {"width", &P::width}});
}

Numbers<BrushTyreParams> brush_numbers()
{
    using P = BrushTyreParams;
    return with_common<P>({{"slip_stiffness", &P::slip_stiffness},
                           {"half_contact_length", &P::half_contact_length},
                           {"friction", &P::friction}});
}

const std::vector<std::pair<const char*, Real MagicFormulaParameters::*>>& magic_numbers()
{
    static const std::vector<std::pair<const char*, Real MagicFormulaParameters::*>> table = {
#define MBD_MF_ENTRY(section, name, value) {#name, &MagicFormulaParameters::name},
        MBD_MAGIC_FORMULA_PARAMETERS(MBD_MF_ENTRY)
#undef MBD_MF_ENTRY
    };
    return table;
}

const char* const kTyres = "magic_formula, linear, fiala, brush";

/// An object's keys against a list made while running (Fields' check, with
/// the nearest name).
void check_keys(const Json& j, const std::string& where, const std::vector<std::string>& names, bool show_all = true)
{
    if (!j.is_object()) fail("MBD-I006", where, "expected an object, found " + kind_of(j));
    const std::set<std::string> known(names.begin(), names.end());
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (known.count(it.key()) != 0) continue;
        std::string all;
        if (show_all) {
            for (const std::string& n : names) all += (all.empty() ? "; the keys here are " : ", ") + n;
        }
        fail("MBD-I004", where,
             "unknown key '" + it.key() + "'; the nearest here is '" + mbd::detail::nearest_name(it.key(), names) + "'"
                 + all);
    }
}

template <class P>
Json simple_tyre(const char* type, const P& p, const Numbers<P>& numbers, const std::string& where)
{
    Json j;
    j["type"] = type;
    for (const auto& [name, member] : numbers) j[name] = real(p.*member, where + "." + name);
    return j;
}

/// Every number is needed: a default would be some other tyre's.
template <class Tyre, class P>
std::shared_ptr<const TyreModel> read_simple_tyre(const Json& j, const std::string& where, const Numbers<P>& numbers)
{
    std::vector<std::string> names{"type"};
    for (const auto& n : numbers) names.emplace_back(n.first);
    check_keys(j, where, names);
    P p;
    for (const auto& [name, member] : numbers) {
        if (!j.contains(name)) fail("MBD-I005", where, "the key '" + std::string(name) + "' is missing");
        p.*member = real(j.at(name), place(where, name));
    }
    return made(where, [&] { return std::make_shared<Tyre>(p); });
}

Json magic_formula(const MagicFormulaParameters& p, const std::string& where)
{
    // The version decides the formulas; FITTYP is written with it.
    const bool mf52 = p.version == MagicFormulaVersion::MF52;
    const bool agree = mf52 ? p.FITTYP == 6 || p.FITTYP == 21 : p.FITTYP == 61 || p.FITTYP == 62;
    const MagicFormulaParameters defaults;
    Json j;
    j["type"] = "magic_formula";
    j["FITTYP"] = agree ? p.FITTYP : mf52 ? 6 : 61;
    j["TYRESIDE"] = p.side == TyreSide::Right ? "RIGHT" : "LEFT";
    j["FNOMIN"] = real(p.FNOMIN, where + ".FNOMIN");
    j["UNLOADED_RADIUS"] = real(p.UNLOADED_RADIUS, where + ".UNLOADED_RADIUS");
    for (const auto& [name, member] : magic_numbers()) {
        if (!j.contains(name) && p.*member != defaults.*member) j[name] = real(p.*member, where + "." + name);
    }
    return j;
}

/// As a .tir file's: FITTYP, FNOMIN and UNLOADED_RADIUS are needed, every
/// other parameter takes its default (no effect, or a scale of 1).
MagicFormulaParameters read_magic_formula(const Json& j, const std::string& where)
{
    std::vector<std::string> names{"type", "FITTYP", "TYRESIDE"};
    for (const auto& n : magic_numbers()) names.emplace_back(n.first);
    check_keys(j, where, names, false);
    for (const char* key : {"FITTYP", "FNOMIN", "UNLOADED_RADIUS"}) {
        if (!j.contains(key)) fail("MBD-I005", where, "the key '" + std::string(key) + "' is missing");
    }
    MagicFormulaParameters p;
    p.FITTYP = integer(j.at("FITTYP"), place(where, "FITTYP"));
    if (p.FITTYP == 6 || p.FITTYP == 21) {
        p.version = MagicFormulaVersion::MF52;
    } else if (p.FITTYP == 61 || p.FITTYP == 62) {
        p.version = MagicFormulaVersion::MF61;
    } else {
        fail("MBD-I009", place(where, "FITTYP"),
             "must be 6 or 21 (MF 5.2), or 61 or 62 (MF 6.1); it is " + std::to_string(p.FITTYP));
    }
    if (j.contains("TYRESIDE")) {
        const std::string side = text(j.at("TYRESIDE"), place(where, "TYRESIDE"));
        if (side != "LEFT" && side != "RIGHT") {
            fail("MBD-I009", place(where, "TYRESIDE"), "'" + side + "' is not one of LEFT, RIGHT");
        }
        p.side = side == "RIGHT" ? TyreSide::Right : TyreSide::Left;
    }
    for (const auto& [name, member] : magic_numbers()) {
        if (j.contains(name)) p.*member = real(j.at(name), place(where, name));
    }
    return p;
}

/// Keys that .tir files of MF-Tyre 5.2, MF-Tyre/MF-Swift 6.1 and 6.2 and of
/// Adams have and the tyre does not use: the header, the ranges the
/// parameters were fitted over, the inertias, the belt and the contact patch
/// (MF-Swift), turn slip. Any other key a vehicle's .tir file has is refused.
const std::set<std::string>& unused_tir_keys()
{
    static const std::set<std::string> keys{
        "FILE_TYPE", "FILE_VERSION", "FILE_FORMAT", "PROPERTY_FILE_FORMAT", "USE_MODE", "USER_SUB_ID", "N_TIRE_STATES",
        "TIME_SWITCH_INTEG", "HMAX_LOCAL", "FUNCTION_NAME", "TYRE_MODEL", "ROAD_INCREMENT", "ROAD_DIRECTION",
        "PRESMIN", "PRESMAX", "FZMIN", "FZMAX", "KPUMIN", "KPUMAX", "ALPMIN", "ALPMAX", "CAMMIN", "CAMMAX",
        "MASS", "IXX", "IYY", "GRAVITY", "BELT_MASS", "BELT_IXX", "BELT_IYY", "MBELT",
        "BOTTOM_OFFST", "BOTTOM_STIFF", "MC_CONTOUR_A", "MC_CONTOUR_B", "Q_CAM", "Q_CAM1", "Q_CAM2", "Q_CAM3", "Q_FCY2",
        "Q_FYS1", "Q_FYS2", "Q_FYS3", "ENV_C1", "ENV_C2",
        "YAW_STIFFNESS", "FREQ_LAT", "FREQ_LONG", "FREQ_YAW", "FREQ_WINDUP", "DAMP_LAT", "DAMP_LONG", "DAMP_YAW",
        "DAMP_WINDUP", "DAMP_RESIDUAL", "DAMP_VLOW", "Q_BVX", "Q_BVT", "Q_RA1", "Q_RA2", "Q_RB1", "Q_RB2",
        "ELLIPS_SHIFT", "ELLIPS_LENGTH", "ELLIPS_HEIGHT", "ELLIPS_ORDER", "ELLIPS_MAX_STEP", "ELLIPS_NWIDTH",
        "ELLIPS_NLENGTH", "LMP", "LGYR", "QTZ1",
        "PDXP1", "PDXP2", "PDXP3", "PDYP1", "PDYP2", "PDYP3", "PDYP4", "PKYP1", "PECP1", "PECP2", "PHYP1", "PHYP2",
        "PHYP3", "PHYP4", "PCMZ1", "QBRP1", "QCRP1", "QCRP2", "QDRP1", "QDTP1"};
    return keys;
}

MagicFormulaParameters read_tir_text(const std::string& source, const std::string& name)
{
    const TirFile file = parse_tir(source, name);
    for (const std::string& ignored : file.ignored) {
        const std::string key = ignored.substr(ignored.rfind('.') + 1);
        if (unused_tir_keys().count(key) != 0) continue;
        std::vector<std::string> names{"FITTYP", "TYRESIDE"};
        for (const auto& n : magic_numbers()) names.emplace_back(n.first);
        throw MbdError("MBD-I011: " + name + ": " + ignored + ": not a key of a Magic Formula tyre; the nearest is '"
                       + mbd::detail::nearest_name(key, names) + "'");
    }
    return file.parameters;
}

Json tyre(const AxleConfig& ax, const std::string& where)
{
    const TyreModel* m = ax.tyre_model.get();
    if (m == nullptr) return magic_formula(ax.tyre, where);
    if (const auto* mf = dynamic_cast<const MagicFormulaTyre*>(m)) return magic_formula(mf->parameters(), where);
    if (const auto* l = dynamic_cast<const LinearTyre*>(m)) {
        return simple_tyre("linear", l->parameters(), linear_numbers(), where);
    }
    if (const auto* f = dynamic_cast<const FialaTyre*>(m)) {
        return simple_tyre("fiala", f->parameters(), fiala_numbers(), where);
    }
    if (const auto* b = dynamic_cast<const BrushTyre*>(m)) {
        return simple_tyre("brush", b->parameters(), brush_numbers(), where);
    }
    cannot_write(where, std::string("a tyre of the kind '") + m->name() + "'");
}

void read_tyre(const Json& j, const std::string& where, const Folder& folder, AxleConfig& ax)
{
    if (!j.is_object()) fail("MBD-I006", where, "expected an object, found " + kind_of(j));
    ax.tyre_model = nullptr;
    if (j.contains("file")) {
        const Fields f(j, where, {"file"});
        const auto [source, name] = folder.read(f["file"], f.at("file"));
        ax.tyre = made(where, [&, &source = source, &name = name] { return read_tir_text(source, name); });
    } else {
        if (!j.contains("type")) {
            // A key that no tyre has (a misspelt 'type') is the mistake to name.
            std::vector<std::string> names{"type", "file", "FITTYP", "TYRESIDE"};
            for (const auto& n : linear_numbers()) names.emplace_back(n.first);
            for (const auto& n : fiala_numbers()) names.emplace_back(n.first);
            for (const auto& n : brush_numbers()) names.emplace_back(n.first);
            for (const auto& n : magic_numbers()) names.emplace_back(n.first);
            check_keys(j, where, names, false);
            fail("MBD-I005", where, "the key 'type' is missing (or 'file', a .tir file's name)");
        }
        const std::string type = text(j.at("type"), place(where, "type"));
        if (type == "magic_formula") {
            ax.tyre = read_magic_formula(j, where);
        } else if (type == "linear") {
            ax.tyre_model = read_simple_tyre<LinearTyre>(j, where, linear_numbers());
        } else if (type == "fiala") {
            ax.tyre_model = read_simple_tyre<FialaTyre>(j, where, fiala_numbers());
        } else if (type == "brush") {
            ax.tyre_model = read_simple_tyre<BrushTyre>(j, where, brush_numbers());
        } else {
            fail("MBD-I007", place(where, "type"), "unknown tyre type '" + type + "'; the types are " + kTyres);
        }
    }
    if (!ax.tyre_model) made(where, [&] { return MagicFormulaTyre(ax.tyre), 0; });   // its own checks
    if (!(ax.tyre_body().vertical_stiffness > 0.0)) {
        fail("MBD-I009", where, "the tyre's vertical stiffness must be positive");
    }
}

// --- Writing ----------------------------------------------------------------

/// The place of `path` in j, made on the way.
Json& slot(Json& root, const std::string& path)
{
    Json* j = &root;
    for (const std::string& t : tokens(path)) {
        if (t.front() == '[') {
            const std::size_t k = std::stoul(t.substr(1));
            while (j->size() <= k) j->push_back(nullptr);
            j = &(*j)[k];
        } else {
            j = &(*j)[t];
        }
    }
    return *j;
}

Json value(const ParameterValue& v, const std::string& where)
{
    if (const Real* x = std::get_if<Real>(&v)) return real(*x, where);
    if (const Vec3* p = std::get_if<Vec3>(&v)) return vec(*p, where);
    if (const bool* b = std::get_if<bool>(&v)) return Json(*b);
    return Json(std::get<std::string>(v));
}

/// The text, or MBD-I008 if a name in it is not text (bytes that are not UTF-8).
std::string printed_or_refused(const Json& j)
{
    try {
        return printed(j);
    } catch (const Json::exception&) {
        cannot_write("the file", "a text that is not UTF-8");
    }
}

/// The unused tables that are still the example's, moved to the axle.
std::set<std::string> example_tables(const VehicleFields& f, const VehicleTemplate& vehicle)
{
    VehicleTemplate example;
    example.front_axle.move_to(vehicle.front_axle.wheel_centre);
    example.rear_axle.move_to(vehicle.rear_axle.wheel_centre);
    std::map<std::string, ParameterValue> of_example;
    for (const VehicleField& field : mbd::detail::fields_of(example).list) {
        if (!field.table.empty()) of_example.emplace(field.info.path, field.get());
    }
    std::set<std::string> same, differ;
    for (const VehicleField& field : f.list) {
        if (field.table.empty()) continue;
        const Vec3 d = std::get<Vec3>(field.get()) - std::get<Vec3>(of_example.at(field.info.path));
        // Moved there by another way, the same points to rounding.
        const bool kept = !field.table_used() && d.norm() <= 1e-12;
        (kept ? same : differ).insert(field.table);
    }
    for (const std::string& table : differ) same.erase(table);
    return same;
}

// --- Reading ----------------------------------------------------------------

/// The value at the members `names` of j, null if there is none.
const Json* member(const Json& j, const std::vector<std::string>& names)
{
    const Json* at = &j;
    for (const std::string& n : names) {
        if (!at->is_object() || !at->contains(n)) return nullptr;
        at = &at->at(n);
    }
    return at;
}

void check_header(const Json& j, const char* format, const std::string& what)
{
    if (!j.is_object() || !j.contains("format") || !j.at("format").is_string()
        || j.at("format").get<std::string>() != format) {
        fail("MBD-I003", "", "not a " + what + " file: it must begin with \"format\": \"" + format + "\"");
    }
    if (!j.contains("version") || !j.at("version").is_number_integer() || j.at("version").get<long long>() != kVersion) {
        fail("MBD-I003", "version",
             "this program reads version " + std::to_string(kVersion) + "; the file has "
                 + (j.contains("version") ? kind_of(j.at("version")) : std::string("none")));
    }
    if (j.contains("units") && text(j.at("units"), "units") != "SI") {
        fail("MBD-I003", "units", "this program reads SI units (m, kg, s, rad, N), \"units\": \"SI\"");
    }
    if (j.contains("$schema")) (void)text(j.at("$schema"), "$schema");   // an editor's; not read
}

/// What the file gives, by field and by part (null: not given).
struct Found {
    std::vector<const Json*> fields, parts;
};

/// j against the tree: every key must be there.
void walk(const Json& j, const Node& n, const std::string& where, Found& found,
          const std::vector<std::string>& more_keys = {})
{
    if (n.field >= 0) {
        found.fields[static_cast<std::size_t>(n.field)] = &j;
        return;
    }
    if (n.part >= 0) {
        found.parts[static_cast<std::size_t>(n.part)] = &j;
        return;
    }
    if (n.list) {
        (void)list(j, where);
        if (j.size() != n.children.size()) {
            fail("MBD-I006", where, "expected a list of " + std::to_string(n.children.size()) + ", found one of "
                                        + std::to_string(j.size()));
        }
        for (std::size_t k = 0; k < j.size(); ++k) walk(j[k], *n.children[k].second, item(where, k), found);
        return;
    }
    std::vector<std::string> names = more_keys;
    for (const auto& c : n.children) names.push_back(c.first);
    check_keys(j, where, names);
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (const Node* child = n.find(it.key())) walk(it.value(), *child, place(where, it.key()), found);
    }
}

ParameterValue read_value(const Json& j, const ParameterInfo& info)
{
    switch (info.kind) {
        case ParameterKind::Number: return real(j, info.path, info.may_be_infinite);
        case ParameterKind::Point: return vec(j, info.path);
        case ParameterKind::Flag:
            if (!j.is_boolean()) fail("MBD-I006", info.path, "expected true or false, found " + kind_of(j));
            return j.get<bool>();
        case ParameterKind::Choice:
        case ParameterKind::Text: return text(j, info.path);
    }
    fail("MBD-I006", info.path, "a parameter of no kind");
}

/// MBD-I005 for the path: the first name of it the file does not have.
[[noreturn]] void missing(const Json& j, const std::string& path, const std::string& alternative)
{
    const Json* at = &j;
    std::string where;
    for (const std::string& t : tokens(path)) {
        if (t.front() == '[') {
            const std::size_t k = std::stoul(t.substr(1));
            at = &(*at)[k];
            where += t;
        } else {
            if (!at->contains(t)) {
                const bool last = path.size() >= t.size() && path.compare(path.size() - t.size(), t.size(), t) == 0;
                fail("MBD-I005", where,
                     "the key '" + t + "' is missing"
                         + (last && !alternative.empty() ? " (or '" + alternative + "' in its place)" : ""));
            }
            at = &at->at(t);
            where = place(where, t);
        }
    }
    fail("MBD-I005", where, "the value is missing");
}

void check(bool ok, const std::string& where, const std::string& what)
{
    if (!ok) fail("MBD-I009", where, what);
}

/// The checks that need more than one value, by the path they are about.
void check_vehicle(const VehicleTemplate& t, const std::set<std::string>& given)
{
    const auto axle = [&](const std::string& a, const AxleConfig& ax) {
        check(ax.wheel_centre.y() > 0.0, a + ".wheel_centre",
              "the left wheel's centre must be on the left (a positive y): Y points left");
        check(!ax.wheel_centre_right || ax.wheel_centre_right->y() < 0.0, a + ".wheel_centre_right",
              "the right wheel's centre must be on the right (a negative y): Y points left");
        const SuspensionType s = ax.suspension_type;
        check(!ax.is_steered || (s != SuspensionType::TrailingArm && s != SuspensionType::SolidAxle), a + ".is_steered",
              "a trailing arm or a solid axle cannot be steered");
        const auto without = [&](const char* key, bool set) {
            if (s == SuspensionType::Simple && set) {
                fail("MBD-I010", a + "." + key,
                     "has no effect on a simple corner, whose spring and damper are straight (k_spring, c_damper)");
            }
        };
        without("spring_curve", !ax.spring_curve.is_zero());
        without("damper_curve", !ax.damper_curve.is_zero());
        without("bump_travel", std::isfinite(ax.bump_travel));
        without("rebound_travel", std::isfinite(ax.rebound_travel));
        without("top_mount_stiffness", ax.top_mount_stiffness > 0.0);
        for (const auto& [stop, travel, limit] : {std::tuple<const char*, const char*, Real>{"bump_stop", "bump_travel", ax.bump_travel},
                                                  {"rebound_stop", "rebound_travel", ax.rebound_travel}}) {
            if (given.count(a + "." + stop) != 0 && !std::isfinite(limit)) {
                fail("MBD-I010", a + "." + stop, std::string("has no effect without '") + travel + "'");
            }
        }
        check(ax.spring_curve.is_zero() || ax.spring_curve.is_increasing(), a + ".spring_curve",
              "the force must rise with the compression everywhere");
        check(ax.top_mount_stiffness == 0.0 || ax.damper_curve.is_zero() || ax.damper_curve.is_increasing(),
              a + ".damper_curve", "with a top mount the force must rise with the rate everywhere");
        check(ax.top_mount_stiffness == 0.0 || !ax.damper_curve.is_zero() || ax.c_damper > 0.0, a + ".c_damper",
              "with a top mount the damper must have a positive rate");
    };
    axle("front_axle", t.front_axle);
    axle("rear_axle", t.rear_axle);
    check(t.wheelbase() > 0.0, "rear_axle.wheel_centre", "the rear axle must be behind the front one: X points forward");
    made("chassis", [&] { return chassis_inertia(t.chassis); });

    const SteeringConfig& s = t.steering;
    if (s.input != SteeringInput::RackTravel) {
        check(std::abs(s.column_axis.normalized().y()) <= 1.0 - 1e-9, "steering.column_axis",
              "the column must not lie along the rack (Y)");
    }

    if (given.count("drivetrain.engine.max_torque") != 0) {
        const EngineParams& e = t.drivetrain.engine;
        const GearboxParams& g = t.drivetrain.gearbox;
        check(e.idle_rpm < e.peak_torque_rpm, "drivetrain.engine.peak_torque_rpm", "must be above idle_rpm");
        check(e.peak_torque_rpm < e.redline_rpm, "drivetrain.engine.redline_rpm", "must be above peak_torque_rpm");
        check(!g.ratios.empty(), "drivetrain.gearbox.ratios", "a gearbox needs at least one ratio");
        check(g.shift_down_rpm < g.shift_up_rpm, "drivetrain.gearbox.shift_down_rpm", "must be below shift_up_rpm");
    }
    if (t.powertrain) {
        const PowertrainParams& p = *t.powertrain;
        check(!p.gear_ratios.empty(), "powertrain.gear_ratios", "a gearbox needs at least one ratio");
        check(p.engine.idle_speed < p.engine.redline_speed, "powertrain.engine.redline_speed", "must be above idle_speed");
        check(!p.automatic || p.shift_down_speed < p.shift_up_speed, "powertrain.shift_down_speed",
              "must be below shift_up_speed");
        if (p.coupling == Coupling::TorqueConverter) {
            check(p.converter_stall_ratio >= 1.0, "powertrain.converter_stall_ratio", "must not be below 1");
            check(p.converter_coupling_point < 1.0, "powertrain.converter_coupling_point", "must be below 1");
        }
        const BoucWen& i = p.isolator;
        if (i.stiffness > 0.0) {
            check(i.n >= 1.0, "powertrain.isolator.n", "must not be below 1");
            check(i.beta + i.gamma > 0.0 && i.beta >= i.gamma, "powertrain.isolator.beta",
                  "beta + gamma must be positive, and beta not below gamma");
        }
        made("powertrain", [&] { return Powertrain(p), 0; });   // its own checks
    }
    if (t.brake_system) {
        const BrakeSystemParams& b = *t.brake_system;
        check(b.abs_apply_slip < b.abs_release_slip, "brake_system.abs_apply_slip", "must be below abs_release_slip");
        made("brake_system", [&] { return BrakeSystem(b), 0; });
    }
}

VehicleTemplate read_vehicle(const Json& j, const Folder& folder)
{
    check_header(j, kFormat, "vehicle");
    VehicleTemplate t;

    // What the list of fields depends on: the lists' lengths, the systems the
    // car has; and each axle's tables start where its wheel is.
    if (const Json* l = member(j, {"chassis", "lumped_masses"}); l != nullptr && l->is_array()) {
        t.chassis.lumped_masses.resize(l->size());
    }
    if (const Json* l = member(j, {"drivetrain", "gearbox", "ratios"}); l != nullptr && l->is_array()) {
        t.drivetrain.gearbox.ratios.assign(l->size(), 1.0);
    }
    if (member(j, {"powertrain"}) != nullptr) {
        t.powertrain.emplace();
        if (const Json* l = member(j, {"powertrain", "gear_ratios"}); l != nullptr && l->is_array()) {
            t.powertrain->gear_ratios.assign(l->size(), 1.0);
        }
    }
    if (member(j, {"brake_system"}) != nullptr) t.brake_system.emplace();
    for (const auto& [name, ax] : {std::pair<const char*, AxleConfig*>{"front_axle", &t.front_axle},
                                   {"rear_axle", &t.rear_axle}}) {
        if (const Json* c = member(j, {name, "wheel_centre"})) ax->move_to(vec(*c, std::string(name) + ".wheel_centre"));
    }

    const VehicleFields f = mbd::detail::fields_of(t);
    const Node root = tree_of(f);
    Found found{std::vector<const Json*>(f.list.size(), nullptr), std::vector<const Json*>(f.parts.size(), nullptr)};
    walk(j, root, "", found, {"$schema", "format", "version", "units", "powertrain", "brake_system"});

    std::set<std::string> given;
    for (std::size_t i = 0; i < f.list.size(); ++i) {
        if (found.fields[i] == nullptr) continue;
        const ParameterInfo& info = f.list[i].info;
        const ParameterValue v = read_value(*found.fields[i], info);
        const std::string fault = mbd::detail::parameter_fault(info, v);
        check(fault.empty(), info.path, fault);
        f.list[i].set(v);
        given.insert(info.path);
    }
    for (std::size_t i = 0; i < f.parts.size(); ++i) {
        if (found.parts[i] == nullptr) continue;
        const VehiclePart& part = f.parts[i];
        const Json& from = *found.parts[i];
        switch (part.kind) {
            case VehiclePart::Kind::Curve: *part.curve = read_curve(from, part.path, part, folder); break;
            case VehiclePart::Kind::Tyre: read_tyre(from, part.path, folder, *part.axle); break;
            case VehiclePart::Kind::AeroMap:
                *part.map = std::make_shared<const AeroMap>(read_map(from, part.path, folder));
                break;
        }
        given.insert(part.path);
    }

    for (std::size_t i = 0; i < f.list.size(); ++i) {
        const VehicleField& field = f.list[i];
        const bool is_given = found.fields[i] != nullptr;
        if (!is_given && field.needed && field.needed() && !(field.replaced && field.replaced())) {
            missing(j, field.info.path, field.alternative);
        }
        if (is_given && field.replaced && field.replaced()) {
            fail("MBD-I010", field.info.path,
                 "has no effect beside '" + field.alternative + "', which takes its place: give one of them");
        }
    }
    for (std::size_t i = 0; i < f.parts.size(); ++i) {
        if (found.parts[i] == nullptr && f.parts[i].needed && f.parts[i].needed()) missing(j, f.parts[i].path, "");
    }
    check_vehicle(t, given);
    return t;
}

// --- The schema -------------------------------------------------------------

Json closed(const Json& properties, const std::vector<std::string>& required)
{
    Json s;
    s["type"] = "object";
    s["additionalProperties"] = false;
    s["properties"] = properties;
    if (!required.empty()) s["required"] = required;
    return s;
}

Json numbers_schema(std::size_t at_least, std::size_t at_most)
{
    Json s;
    s["type"] = "array";
    s["items"] = {{"type", "number"}};
    s["minItems"] = at_least;
    if (at_most != 0) s["maxItems"] = at_most;
    return s;
}

Json field_schema(const VehicleField& field)
{
    const ParameterInfo& info = field.info;
    const std::string unit = info.unit.empty() ? "" : info.unit == "1" ? "no unit" : info.unit;
    Json s;
    switch (info.kind) {
        case ParameterKind::Number: {
            Json n;
            n["type"] = "number";
            switch (info.range) {
                case ParameterRange::Positive: n["exclusiveMinimum"] = 0; break;
                case ParameterRange::NotNegative: n["minimum"] = 0; break;
                case ParameterRange::Fraction:
                    n["minimum"] = 0;
                    n["maximum"] = 1;
                    break;
                case ParameterRange::PositiveFraction:
                    n["exclusiveMinimum"] = 0;
                    n["maximum"] = 1;
                    break;
                case ParameterRange::Any:
                case ParameterRange::Direction: break;
            }
            if (info.may_be_infinite) {
                s["anyOf"] = Json::array({n, Json{{"const", "inf"}}});
            } else {
                s = n;
            }
            break;
        }
        case ParameterKind::Point: s = numbers_schema(3, 3); break;
        case ParameterKind::Flag: s["type"] = "boolean"; break;
        case ParameterKind::Choice: s["enum"] = info.choices; break;
        case ParameterKind::Text: s["type"] = "string"; break;
    }
    if (info.range == ParameterRange::Direction) {
        s["description"] = "a direction [x, y, z], forward, left, up";
    } else if (info.kind == ParameterKind::Point) {
        s["description"] = "[x, y, z] [" + unit + "]";
    } else if (!unit.empty()) {
        s["description"] = "[" + unit + "]";
    }
    return s;
}

Json part_schema(const VehiclePart& part)
{
    Json s;
    switch (part.kind) {
        case VehiclePart::Kind::Curve:
            s["$ref"] = "#/$defs/curve";
            s["description"] = part.description + " [" + part.y_unit + " against " + part.x_unit
                             + "]; a table file's columns: " + part.x_column + ", " + part.y_column;
            break;
        case VehiclePart::Kind::Tyre:
            s["$ref"] = "#/$defs/tyre";
            s["description"] = part.description;
            break;
        case VehiclePart::Kind::AeroMap:
            s["$ref"] = "#/$defs/aero_map";
            s["description"] = part.description;
            break;
    }
    return s;
}

/// The node's schema, and whether the car always needs something in it.
std::pair<Json, bool> node_schema(const Node& n, const VehicleFields& f)
{
    if (n.field >= 0) {
        const VehicleField& field = f.list[static_cast<std::size_t>(n.field)];
        return {field_schema(field), field.always_needed};
    }
    if (n.part >= 0) {
        const VehiclePart& part = f.parts[static_cast<std::size_t>(n.part)];
        return {part_schema(part), part.always_needed};
    }
    if (n.list) {
        Json s;
        s["type"] = "array";
        s["items"] = node_schema(*n.children.front().second, f).first;
        if (!n.any_length) {
            s["minItems"] = n.children.size();
            s["maxItems"] = n.children.size();
        }
        return {s, false};
    }
    Json properties = Json::object();
    std::vector<std::string> required;
    for (const auto& c : n.children) {
        const auto [s, needed] = node_schema(*c.second, f);
        properties[c.first] = s;
        if (needed) required.push_back(c.first);
    }
    return {closed(properties, required), !required.empty()};
}

Json file_schema(const std::string& what)
{
    return closed({{"file", {{"type", "string"}, {"description", what + ", from this file's folder"}}}}, {"file"});
}

template <class Names>
Json tyre_schema(const std::string& type, const Names& names)
{
    Json p;
    p["type"] = {{"const", type}};
    std::vector<std::string> required{"type"};
    for (const auto& n : names) {
        p[n.first] = {{"type", "number"}};
        required.emplace_back(n.first);
    }
    return closed(p, required);
}

Json definitions()
{
    Json d;
    Json table = closed({{"x", numbers_schema(2, 0)}, {"y", numbers_schema(2, 0)}}, {"x", "y"});
    Json line = closed({{"slope", {{"type", "number"}}}, {"offset", {{"type", "number"}}}}, {});
    Json shape_numbers = Json::object();
    for (const char* key : {"stiffness", "linear_range", "stop", "stop_stiffness"}) {
        shape_numbers[key] = {{"type", "number"}, {"minimum", 0}};
    }
    Json shape = closed({{"shape", closed(shape_numbers, {})}}, {"shape"});
    d["curve"] = {{"anyOf", Json::array({file_schema("a table file"), table, line, shape})}};

    Json map = Json::object();
    for (const char* v : kVariables) map[v] = numbers_schema(1, 0);
    map["coefficients"] = {{"type", "array"}, {"items", numbers_schema(6, 6)}};
    d["aero_map"] = {{"anyOf", Json::array({file_schema("a table file"), closed(map, {"coefficients"})})}};

    Json magic;
    magic["type"] = {{"const", "magic_formula"}};
    magic["FITTYP"] = {{"enum", {6, 21, 61, 62}}};
    magic["TYRESIDE"] = {{"enum", {"LEFT", "RIGHT"}}};
    for (const auto& n : magic_numbers()) magic[n.first] = {{"type", "number"}};
    d["tyre"] = {{"anyOf", Json::array({file_schema("a .tir file"),
                                        closed(magic, {"type", "FITTYP", "FNOMIN", "UNLOADED_RADIUS"}),
                                        tyre_schema("linear", linear_numbers()), tyre_schema("fiala", fiala_numbers()),
                                        tyre_schema("brush", brush_numbers())})}};
    return d;
}

// --- Files ------------------------------------------------------------------

void write_file(const std::string& path, const std::string& what, const std::string& content)
{
    std::ofstream out(path, std::ios::binary);
    MBD_THROW_IF(!out, "MBD-I001: cannot write the " + what + " file " + path);
    out << content;
    out.close();
    MBD_THROW_IF(!out, "MBD-I001: cannot write the " + what + " file " + path);
}

template <class Read>
auto read_file(const std::string& path, const std::string& what, Read&& read)
{
    std::ifstream in(path, std::ios::binary);
    MBD_THROW_IF(!in, "MBD-I001: cannot read the " + what + " file " + path);
    std::ostringstream content;
    content << in.rdbuf();
    try {
        return read(content.str());
    } catch (const MbdError& e) {
        throw MbdError(std::string(e.what()) + " (in " + path + ")");
    }
}

} // namespace

std::string vehicle_to_json(const VehicleTemplate& vehicle)
{
    VehicleTemplate t = vehicle;
    const VehicleFields f = mbd::detail::fields_of(t);
    Json j;
    j["format"] = kFormat;
    j["version"] = kVersion;
    j["units"] = "SI";
    const std::set<std::string> left_out = example_tables(f, t);
    for (const VehicleField& field : f.list) {
        const std::string& path = field.info.path;
        if (field.given && !field.given()) continue;
        if (field.replaced && field.replaced()) continue;
        if (left_out.count(field.table) != 0) continue;
        const ParameterValue v = field.get();
        const std::string fault = mbd::detail::parameter_fault(field.info, v);
        if (!fault.empty()) cannot_write(path, "a value out of its range (" + fault + ")");
        slot(j, path) = value(v, path);
    }
    for (const VehiclePart& part : f.parts) {
        switch (part.kind) {
            case VehiclePart::Kind::Curve:
                if (!part.curve->is_zero() || (part.needed && part.needed())) {
                    slot(j, part.path) = curve(*part.curve, part.path);
                }
                break;
            case VehiclePart::Kind::Tyre: slot(j, part.path) = tyre(*part.axle, part.path); break;
            case VehiclePart::Kind::AeroMap:
                if (*part.map) slot(j, part.path) = aero_map(**part.map, part.path);
                break;
        }
    }
    return printed_or_refused(j);
}

VehicleTemplate vehicle_from_json(const std::string& source, const std::string& directory)
{
    return read_vehicle(parse(source), Folder{directory});
}

void save_vehicle(const VehicleTemplate& vehicle, const std::string& path)
{
    write_file(path, "vehicle", vehicle_to_json(vehicle));
}

VehicleTemplate load_vehicle(const std::string& path)
{
    return read_file(path, "vehicle", [&](const std::string& source) {
        return read_vehicle(parse(source), Folder{std::filesystem::path(path).parent_path()});
    });
}

std::string vehicle_schema()
{
    VehicleTemplate t;
    t.chassis.lumped_masses.resize(1);
    t.powertrain.emplace();
    t.brake_system.emplace();
    const VehicleFields f = mbd::detail::fields_of(t);
    const Json body = node_schema(tree_of(f), f).first;
    Json properties;
    properties["$schema"] = {{"type", "string"}};
    properties["format"] = {{"const", kFormat}};
    properties["version"] = {{"const", kVersion}};
    properties["units"] = {{"const", "SI"}};
    for (auto it = body.at("properties").begin(); it != body.at("properties").end(); ++it) {
        properties[it.key()] = it.value();
    }
    std::vector<std::string> required{"format", "version"};
    for (const Json& r : body.at("required")) required.push_back(r.get<std::string>());
    Json s;
    s["$schema"] = "https://json-schema.org/draft/2020-12/schema";
    s["title"] = "multibody vehicle file, version " + std::to_string(kVersion);
    s["description"] = "Generated from the program's list of parameters (mbd::io::vehicle_schema); see "
                       "docs/vehicle-files.md. Units are SI.";
    const Json object = closed(properties, required);
    for (auto it = object.begin(); it != object.end(); ++it) s[it.key()] = it.value();
    s["$defs"] = definitions();
    return printed(s);
}

std::string parameter_set_to_json(const ParameterSet& set)
{
    Json j;
    j["format"] = kSetFormat;
    j["version"] = kVersion;
    j["units"] = "SI";
    j["name"] = set.name;
    Json values = Json::object();
    for (const auto& [path, v] : set.values) {
        // JSON has no order of application and no repeats: a path given twice
        // would lose one of its values.
        if (values.contains(path)) cannot_write("values", "the path '" + path + "' given twice");
        values[path] = value(v, path);
    }
    j["values"] = values;
    return printed_or_refused(j);
}

ParameterSet parameter_set_from_json(const std::string& source)
{
    const Json j = parse(source);
    check_header(j, kSetFormat, "parameter set");
    const Fields f(j, "", {"$schema", "format", "version", "units", "name", "values"});
    ParameterSet set;
    set.name = text(f["name"], f.at("name"));
    const Json& values = f["values"];
    if (!values.is_object()) fail("MBD-I006", "values", "expected an object, found " + kind_of(values));
    for (auto it = values.begin(); it != values.end(); ++it) {
        const std::string where = "values." + it.key();
        const Json& v = it.value();
        if (v.is_number()) {
            set.values.emplace_back(it.key(), real(v, where));
        } else if (v.is_boolean()) {
            set.values.emplace_back(it.key(), v.get<bool>());
        } else if (v.is_array()) {
            set.values.emplace_back(it.key(), vec(v, where));
        } else if (v.is_string() && (v.get<std::string>() == "inf" || v.get<std::string>() == "-inf")) {
            set.values.emplace_back(it.key(), real(v, where, true));
        } else if (v.is_string()) {
            set.values.emplace_back(it.key(), v.get<std::string>());
        } else {
            fail("MBD-I006", where, "expected a number, three numbers, true or false, or a text, found " + kind_of(v));
        }
    }
    return set;
}

void save_parameter_set(const ParameterSet& set, const std::string& path)
{
    write_file(path, "parameter set", parameter_set_to_json(set));
}

ParameterSet load_parameter_set(const std::string& path)
{
    return read_file(path, "parameter set", [](const std::string& source) { return parameter_set_from_json(source); });
}

} // namespace mbd::io
