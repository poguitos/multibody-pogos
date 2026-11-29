#include "mbd/io/table_file.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "file_text.hpp"

namespace mbd::io {

namespace {

const char* const kFirstLine = "# multibody table, version 1";

std::string trim(const std::string& s)
{
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

std::vector<std::string> split(const std::string& line, char separator)
{
    std::vector<std::string> cells;
    std::size_t start = 0;
    for (;;) {
        const std::size_t end = line.find(separator, start);
        cells.push_back(trim(line.substr(start, end == std::string::npos ? end : end - start)));
        if (end == std::string::npos) return cells;
        start = end + 1;
    }
}

/// A unit a column may be written in: its value in SI is x times `times`
/// over `over`. Two numbers, so that 12 mm is 12 / 1000, the double nearest
/// to 0.012, and not 12 times a rounded 0.001.
struct Unit {
    std::string name;
    Real times{1.0};
    Real over{1.0};
};

std::vector<Unit> units_of(const std::string& si)
{
    if (si == "m") return {{"m"}, {"mm", 1.0, 1000.0}, {"cm", 1.0, 100.0}};
    if (si == "m/s") return {{"m/s"}, {"mm/s", 1.0, 1000.0}};
    if (si == "N") return {{"N"}, {"kN", 1000.0}};
    if (si == "N m") return {{"N m"}, {"Nm"}, {"kN m", 1000.0}};
    if (si == "rad/s") return {{"rad/s"}, {"rpm", pi, 30.0}};
    if (si == "rad") return {{"rad"}, {"deg", pi, 180.0}};
    return {{si}};
}

std::string names_of(const std::vector<TableColumn>& columns)
{
    std::string s;
    for (const TableColumn& c : columns) s += (s.empty() ? "" : ", ") + c.name + " [" + c.unit + "]";
    return s;
}

const std::vector<TableColumn>& aero_columns()
{
    static const std::vector<TableColumn> columns{
        {"front_height", "m", false}, {"rear_height", "m", false}, {"pitch", "rad", false}, {"roll", "rad", false},
        {"yaw", "rad", false},        {"A_x", "m^2"},              {"A_y", "m^2"},          {"A_z", "m^2"},
        {"B_x", "m^3"},               {"B_y", "m^3"},              {"B_z", "m^3"}};
    return columns;
}

} // namespace

bool Table::has(const std::string& name) const { return std::find(names.begin(), names.end(), name) != names.end(); }

const std::vector<Real>& Table::operator[](const std::string& name) const
{
    const auto it = std::find(names.begin(), names.end(), name);
    MBD_THROW_IF(it == names.end(), "MBD-I032: the table has no column '" + name + "'");
    return columns[static_cast<std::size_t>(it - names.begin())];
}

Table parse_table(const std::string& text, const std::vector<TableColumn>& columns, const std::string& name)
{
    Table table;
    std::vector<Unit> unit;
    char separator = ',';
    bool first = true, headed = false;
    int line_number = 0;
    std::istringstream lines(text.compare(0, 3, "\xEF\xBB\xBF") == 0 ? text.substr(3) : text);   // Excel's mark
    std::string raw;
    while (std::getline(lines, raw)) {
        ++line_number;
        const std::string where = name + ", line " + std::to_string(line_number) + ": ";
        std::string line = trim(raw);
        if (line.empty()) continue;
        if (first) {
            // A spreadsheet may pad the line with empty cells.
            while (!line.empty() && (line.back() == ',' || line.back() == ';' || line.back() == ' ')) line.pop_back();
            if (line.size() > 1 && line.front() == '"' && line.back() == '"') line = line.substr(1, line.size() - 2);
            MBD_THROW_IF(line != kFirstLine,
                         "MBD-I031: " + where + "not a table this program reads: the first line must be \""
                             + kFirstLine + "\"");
            first = false;
            continue;
        }
        if (line.front() == '#') continue;

        if (!headed) {
            headed = true;
            if (line.find(';') != std::string::npos) {
                separator = ';';
            } else if (line.find('\t') != std::string::npos) {
                separator = '\t';
            }
            for (const std::string& cell : split(line, separator)) {
                const std::size_t open = cell.find('['), close = cell.rfind(']');
                MBD_THROW_IF(open == std::string::npos || close != cell.size() - 1,
                             "MBD-I032: " + where + "the heading '" + cell
                                 + "' must be a column's name and its unit in brackets, as \"force [N]\"; the columns "
                                   "here are " + names_of(columns));
                const std::string column = trim(cell.substr(0, open)), u = trim(cell.substr(open + 1, close - open - 1));
                const auto known = std::find_if(columns.begin(), columns.end(),
                                                [&](const TableColumn& c) { return c.name == column; });
                MBD_THROW_IF(known == columns.end(), "MBD-I032: " + where + "unknown column '" + column
                                                         + "'; the columns here are " + names_of(columns));
                MBD_THROW_IF(table.has(column), "MBD-I032: " + where + "the column '" + column + "' is given twice");
                const std::vector<Unit> units = units_of(known->unit);
                const auto it = std::find_if(units.begin(), units.end(), [&](const Unit& x) { return x.name == u; });
                if (it == units.end()) {
                    std::string list;
                    for (const Unit& x : units) list += (list.empty() ? "" : ", ") + x.name;
                    MBD_THROW_IF(true, "MBD-I032: " + where + "the column '" + column + "' is in '" + u
                                           + "'; its units here are " + list);
                }
                table.names.push_back(column);
                unit.push_back(*it);
            }
            for (const TableColumn& c : columns) {
                MBD_THROW_IF(c.required && !table.has(c.name),
                             "MBD-I032: " + where + "the column '" + c.name + " [" + c.unit + "]' is missing");
            }
            table.columns.resize(table.names.size());
            continue;
        }

        const std::vector<std::string> cells = split(line, separator);
        MBD_THROW_IF(cells.size() != table.names.size(),
                     "MBD-I033: " + where + std::to_string(cells.size()) + " values for "
                         + std::to_string(table.names.size()) + " columns"
                         + (separator == ',' && cells.size() > table.names.size()
                                ? " (decimals are written with a point)" : ""));
        for (std::size_t c = 0; c < cells.size(); ++c) {
            Real x = 0.0;
            const char* const end = cells[c].data() + cells[c].size();
            const auto [stop, error] = std::from_chars(cells[c].data(), end, x);
            MBD_THROW_IF(error != std::errc() || stop != end || !std::isfinite(x),
                         "MBD-I033: " + where + table.names[c] + ": '" + cells[c]
                             + "' is not a number (decimals are written with a point)");
            table.columns[c].push_back(x * unit[c].times / unit[c].over);
        }
        table.lines.push_back(line_number);
    }
    MBD_THROW_IF(first, "MBD-I031: " + name + ": the file is empty: the first line must be \"" + kFirstLine + "\"");
    MBD_THROW_IF(!headed, "MBD-I032: " + name + ": the line of column headings is missing; the columns here are "
                              + names_of(columns));
    MBD_THROW_IF(table.lines.empty(), "MBD-I033: " + name + ": the table has no rows");
    return table;
}

Table read_table(const std::string& path, const std::vector<TableColumn>& columns)
{
    return parse_table(json::file_text(path, path), columns, path);
}

AeroMap parse_aero_map(const std::string& text, const std::string& name)
{
    const Table t = parse_table(text, aero_columns(), name);
    const std::size_t rows = t.lines.size();
    AeroMap map;
    std::array<const std::vector<Real>*, 5> variable{};
    std::size_t count = 1;
    for (std::size_t v = 0; v < 5; ++v) {
        const std::string& column = aero_columns()[v].name;
        if (!t.has(column)) continue;   // one node: the coefficients do not depend on it
        variable[v] = &t[column];
        const std::set<Real> nodes(variable[v]->begin(), variable[v]->end());
        map.nodes[v].assign(nodes.begin(), nodes.end());
        count *= nodes.size();
        // Every further variable at least doubles the count or leaves it, so
        // a product beyond the rows is already wrong; stop before it overflows.
        MBD_THROW_IF(count > 1000000000u, "MBD-I034: " + name + ": the rows are not a grid of the variables' values");
    }
    const auto at = [&](std::size_t row) {
        std::string s;
        for (std::size_t v = 0; v < 5; ++v) {
            if (!variable[v]) continue;
            std::ostringstream x;
            x.precision(12);
            x << (*variable[v])[row];
            s += (s.empty() ? "" : ", ") + aero_columns()[v].name + " " + x.str();
        }
        return s.empty() ? std::string("no variable") : s;
    };
    std::map<std::size_t, std::size_t> row_of;   // each grid point's row
    std::vector<std::size_t> index_of(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        std::size_t index = 0, stride = 1;
        for (std::size_t v = 0; v < 5; ++v) {
            const std::vector<Real>& nodes = map.nodes[v];
            if (variable[v]) {
                const auto it = std::lower_bound(nodes.begin(), nodes.end(), (*variable[v])[r]);
                index += stride * static_cast<std::size_t>(it - nodes.begin());
            }
            stride *= nodes.size();
        }
        const auto [it, added] = row_of.emplace(index, r);
        MBD_THROW_IF(!added, "MBD-I034: " + name + ", line " + std::to_string(t.lines[r]) + ": the point (" + at(r)
                                 + ") is given before, on line " + std::to_string(t.lines[it->second]));
        index_of[r] = index;
    }
    if (rows != count) {
        std::size_t missing = 0;
        while (row_of.count(missing) != 0) ++missing;
        std::string point;
        std::size_t rest = missing;
        for (std::size_t v = 0; v < 5; ++v) {
            const std::vector<Real>& nodes = map.nodes[v];
            if (variable[v]) {
                std::ostringstream x;
                x.precision(12);
                x << nodes[rest % nodes.size()];
                point += (point.empty() ? "" : ", ") + aero_columns()[v].name + " " + x.str();
            }
            rest /= nodes.size();
        }
        MBD_THROW_IF(true, "MBD-I034: " + name + ": the rows must give every combination of the variables' values ("
                               + std::to_string(count) + " points); " + std::to_string(count - rows)
                               + " are missing, the first (" + point + ")");
    }
    map.values.assign(count, Vec6::Zero());
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t k = 0; k < 6; ++k) {
            map.values[index_of[r]](static_cast<Index>(k)) = t[aero_columns()[5 + k].name][r];
        }
    }
    map.validate();
    return map;
}

AeroMap read_aero_map(const std::string& path) { return parse_aero_map(json::file_text(path, path), path); }

} // namespace mbd::io
