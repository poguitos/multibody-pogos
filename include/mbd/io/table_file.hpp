#pragma once

// Table files (plan task 8.2, decision D76): columns of numbers in a CSV file,
// for the curves and maps a vehicle file refers to (dampers, springs, stops,
// engines, aerodynamics). docs/vehicle-files.md describes them.
//
//     # multibody table, version 1
//     # a comment
//     extension_rate [mm/s], force [N]
//     -500, -1450
//     0, 0
//     500, 1900
//
//   - The first line names the format and its version (MBD-I031).
//   - Each column's heading gives its name and its unit in brackets. The unit
//     must be one the quantity has (MBD-I032): SI, or mm, cm, mm/s, kN, kN m,
//     rpm, deg, which are converted. A column the table does not have is
//     refused, as is a column given twice or one that is missing.
//   - The separator is a comma, or a semicolon or a tab where the headings
//     have one; decimals are written with a point.
//   - Every row gives every column (MBD-I033, naming the line).

#include <string>
#include <vector>

#include "mbd/core/core.hpp"
#include "mbd/forces/aerodynamics.hpp"
#include "mbd/forces/curve.hpp"

namespace mbd::io {

/// A column a table may have: its name, its SI unit, and whether it must be
/// there.
struct TableColumn {
    std::string name;
    std::string unit;
    bool required{true};
};

/// What a table file gave, in SI units.
struct Table {
    std::vector<std::string> names;            ///< The columns present, in the file's order
    std::vector<std::vector<Real>> columns;    ///< columns[c][row]
    std::vector<int> lines;                    ///< Each row's line in the file

    bool has(const std::string& name) const;
    const std::vector<Real>& operator[](const std::string& name) const;
};

/// The table in `text`; `name` names it in messages.
[[nodiscard]] Table parse_table(const std::string& text, const std::vector<TableColumn>& columns,
                                const std::string& name = "table text");

/// The table's text of the file at `path` (MBD-I030 if it cannot be read).
[[nodiscard]] Table read_table(const std::string& path, const std::vector<TableColumn>& columns);

/// The aerodynamic map in a table: the variables it depends on (any of
/// front_height, rear_height [m], pitch, roll, yaw [rad]) and the six
/// coefficients A_x, A_y, A_z [m^2], B_x, B_y, B_z [m^3]
/// (mbd/forces/aerodynamics.hpp), one row for every combination of the
/// variables' values, in any order (MBD-I034).
[[nodiscard]] AeroMap parse_aero_map(const std::string& text, const std::string& name = "table text");

/// parse_aero_map() of the file at `path`.
[[nodiscard]] AeroMap read_aero_map(const std::string& path);

} // namespace mbd::io
