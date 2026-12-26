//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/npy.hpp"
#include "scratch_dir.hpp"

#include <gtest/gtest.h>

#include <csignal>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/resource.h>

using pde::Field2D;
using pde::Grid;

namespace {

constexpr std::size_t prefix_size = 10; // 6 magic + 2 version + 2 header length

// Every value is different, so a transposed or shifted payload cannot go unnoticed.
Field2D make_field() {
    return pde::sample(Grid::make(7, 13), [](double x, double y) { return x + (10.0 * y); });
}

std::string npy_bytes(const Field2D& f) {
    const ScratchDir dir;
    pde::write_npy(dir.path() / "f.npy", f);
    return read_file(dir.path() / "f.npy");
}

// The little-endian uint16 at bytes 8 and 9.
std::size_t header_length(const std::string& bytes) {
    const auto low = static_cast<unsigned char>(bytes.at(8));
    const auto high = static_cast<unsigned char>(bytes.at(9));
    return low + (std::size_t{256} * high);
}

} // namespace

TEST(Npy, MagicAndVersion) {
    const std::string expected("\x93NUMPY\x01\x00", 8); // the length keeps the final zero byte
    EXPECT_EQ(npy_bytes(make_field()).substr(0, 8), expected);
}

TEST(Npy, HeaderAligned64) {
    const std::string bytes = npy_bytes(make_field());
    const std::size_t total = prefix_size + header_length(bytes);
    EXPECT_EQ(total % 64, 0U);
    EXPECT_EQ(bytes.at(total - 1), '\n');
}

// RF 5: rows (y) come first, so 7×13 gives (13 + 2, 7 + 2).
TEST(Npy, ShapeIsRowsThenCols) {
    const std::string bytes = npy_bytes(make_field());
    const std::string header = bytes.substr(prefix_size, header_length(bytes));
    EXPECT_NE(header.find("'shape': (15, 9)"), std::string::npos) << header;
    EXPECT_NE(header.find("'descr': '<f8'"), std::string::npos) << header;
    EXPECT_NE(header.find("'fortran_order': False"), std::string::npos) << header;
}

TEST(Npy, PayloadRoundTrip) {
    const Field2D f = make_field();
    const std::string bytes = npy_bytes(f);
    const std::string payload = bytes.substr(prefix_size + header_length(bytes));
    ASSERT_EQ(payload.size(), f.data().size_bytes());
    std::vector<double> values(f.data().size());
    std::memcpy(values.data(), payload.data(), payload.size());
    EXPECT_EQ(values, std::vector<double>(f.data().begin(), f.data().end()));
}

TEST(Npy, BadPathThrows) {
    const ScratchDir dir;
    EXPECT_THROW(pde::write_npy(dir.path() / "missing" / "f.npy", make_field()),
                 std::runtime_error);
}

// RF 4: writing replaces an old file and leaves no .tmp file behind, whether it works or not.
TEST(Npy, LeavesNoTemporaryFile) {
    const ScratchDir dir;
    pde::write_npy(dir.path() / "f.npy", make_field());
    pde::write_npy(dir.path() / "f.npy", make_field());
    // A directory in the way makes the final rename fail.
    std::filesystem::create_directories(dir.path() / "blocked.npy" / "x");
    EXPECT_THROW(pde::write_npy(dir.path() / "blocked.npy", make_field()), std::runtime_error);
    const std::filesystem::directory_iterator entries(dir.path());
    EXPECT_EQ(std::distance(begin(entries), end(entries)), 2); // f.npy and blocked.npy
}

// RF 4: a write that fails half-way, as on a full disk, throws and keeps the old file.
TEST(Npy, FailedWriteKeepsOldFile) {
    const ScratchDir dir;
    const auto path = dir.path() / "f.npy";
    pde::write_npy(path, make_field());
    const std::string old_bytes = read_file(path);

    // Files may not grow beyond 1 KiB. Without SIG_IGN, exceeding that would kill the process.
    rlimit old_limit{};
    ASSERT_EQ(getrlimit(RLIMIT_FSIZE, &old_limit), 0);
    const auto old_handler = std::signal(SIGXFSZ, SIG_IGN);
    const rlimit small{.rlim_cur = 1024, .rlim_max = old_limit.rlim_max};
    ASSERT_EQ(setrlimit(RLIMIT_FSIZE, &small), 0);
    EXPECT_THROW(pde::write_npy(path, Field2D(Grid::make(50, 50))), std::runtime_error);
    setrlimit(RLIMIT_FSIZE, &old_limit);
    std::signal(SIGXFSZ, old_handler);

    EXPECT_EQ(read_file(path), old_bytes);
}
