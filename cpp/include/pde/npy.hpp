//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include "pde/field.hpp"

#include <filesystem>

namespace pde {

// Writes f, boundary included, as an NPY v1.0 file: shape (ny + 2, nx + 2), dtype '<f8', C order.
// In NumPy, node (i, j) is therefore a[j, i]. The write is atomic (path + ".tmp", then rename).
// Throws std::runtime_error if the file cannot be written.
void write_npy(const std::filesystem::path& path, const Field2D& f);

} // namespace pde
