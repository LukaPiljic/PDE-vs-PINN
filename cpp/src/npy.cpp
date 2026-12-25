//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/npy.hpp"

#include "atomic_file.hpp"
#include "pde/field.hpp"
#include "pde/grid.hpp"

#include <bit>
#include <cstddef>
#include <filesystem>
#include <ios>
#include <ostream>
#include <span>
#include <string>

namespace pde {

namespace {

// The payload is written as it lies in memory, and '<f8' promises little-endian.
static_assert(std::endian::native == std::endian::little);

// Magic, version, header length and the padded header dict: everything before the payload.
std::string npy_preamble(const Grid& g) {
    constexpr std::size_t prefix_size = 10; // 6 magic + 2 version + 2 header length
    constexpr std::size_t alignment = 64;

    std::string dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (" +
                       std::to_string(g.ny + 2) + ", " + std::to_string(g.nx + 2) + "), }";
    const std::size_t unpadded = prefix_size + dict.size() + 1; // + 1 for the '\n'
    dict.append((alignment - (unpadded % alignment)) % alignment, ' ');
    dict += '\n';

    std::string preamble = "\x93NUMPY";
    preamble += '\x01';
    preamble += '\x00';
    preamble += static_cast<char>(dict.size() % 256); // little-endian uint16
    preamble += static_cast<char>(dict.size() / 256);
    return preamble + dict;
}

} // namespace

void write_npy(const std::filesystem::path& path, const Field2D& f) {
    write_atomically(path, [&f](std::ostream& out) {
        out << npy_preamble(f.grid());
        const std::span<const double> values = f.data();
        // Looking at an object's bytes through char* is allowed, and ostream::write needs it.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size_bytes()));
    });
}

} // namespace pde
