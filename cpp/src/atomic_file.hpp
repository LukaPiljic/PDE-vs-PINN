//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include <filesystem>
#include <functional>
#include <ostream>

namespace pde {

// Lets write fill path + ".tmp", then renames that to path. A reader therefore sees the old file,
// the complete new file or no file, but never half a file. On failure the .tmp file is removed
// and a std::runtime_error is thrown.
void write_atomically(const std::filesystem::path& path,
                      const std::function<void(std::ostream&)>& write);

} // namespace pde
