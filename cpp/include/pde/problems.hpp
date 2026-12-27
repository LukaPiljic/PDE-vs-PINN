//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include <functional>
#include <string>
#include <string_view>

namespace pde {

// A test problem with a known solution: -Δu = f in the unit square, u = g on its boundary.
struct Problem {
    std::string name;

    std::function<double(double, double)> exact; // u

    std::function<double(double, double)> rhs; // f = -Δu

    std::function<double(double, double)> boundary; // g (= exact here)
};

// name is "sine", "poly" or "mixed"; anything else throws std::invalid_argument.
[[nodiscard]] Problem make_problem(std::string_view name);

} // namespace pde
