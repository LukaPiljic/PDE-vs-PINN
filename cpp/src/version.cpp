#include "pde/version.hpp"

namespace pde {

std::string_view version() noexcept {
    return PDE_VERSION;
}

std::string_view git_sha() noexcept {
    return PDE_GIT_SHA;
}

} // namespace pde
