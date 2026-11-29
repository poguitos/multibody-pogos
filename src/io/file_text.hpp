#pragma once

// A file's text, for the readers of src/io. Internal.

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "mbd/core/core.hpp"

namespace mbd::io::json {

/// The text of the file at `path`, called `name` in the message when it
/// cannot be read (MBD-I030).
inline std::string file_text(const std::filesystem::path& path, const std::string& name)
{
    std::ifstream in(path, std::ios::binary);
    MBD_THROW_IF(!in, "MBD-I030: cannot read the file " + name);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

} // namespace mbd::io::json
