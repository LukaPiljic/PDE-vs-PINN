//
// Created by luka-piljic on 24/12/2026.
//

#include "atomic_file.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <ostream>
#include <stdexcept>
#include <system_error>

namespace pde {

void write_atomically(const std::filesystem::path& path,
                      const std::function<void(std::ostream&)>& write) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    try {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot open " + tmp.string() + " for writing");
        }
        write(out);
        out.close(); // flushes, so a full disk is noticed here
        if (!out) {
            throw std::runtime_error("failed to write " + tmp.string());
        }
        std::filesystem::rename(tmp, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        throw;
    }
}

} // namespace pde
