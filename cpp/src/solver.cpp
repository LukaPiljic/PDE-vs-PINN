//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/solver.hpp"

#include "pde/field.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pde {

void check_options(const SolverOptions& opt) {
    if (!std::isfinite(opt.rtol) || opt.rtol <= 0.0) {
        throw std::invalid_argument("rtol must be a positive number");
    }
}

SolverKind parse_solver(std::string_view name) {
    if (name == "jacobi") {
        return SolverKind::Jacobi;
    }
    if (name == "cg") {
        return SolverKind::CG;
    }
    throw std::invalid_argument("parse_solver: unknown solver '" + std::string(name) +
                                "' (expected 'jacobi' or 'cg')");
}

SolveResult solve(SolverKind kind, const Field2D& b, Field2D& w, const SolverOptions& opt) {
    switch (kind) {
    case SolverKind::Jacobi:
        return jacobi(b, w, opt);
    case SolverKind::CG:
        return cg(b, w, opt);
    }
    throw std::invalid_argument("solve: invalid SolverKind");
}

} // namespace pde
