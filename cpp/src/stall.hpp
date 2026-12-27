#pragma once

#include "pde/field.hpp"
#include "pde/kernels.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

namespace pde {

// Tells CG when to give up, because round-off keeps b − A w above rtol.
class StallCheck {
public:
    // Call it whenever r = b − A w was computed from w. Returns true if CG should stop.
    //
    // A residual that does not get smaller is not enough: CG's residual can stay above its first
    // value for long, at 2047 × 2047 for more than 1000 iterations. It must also be close to the
    // round-off in A w, which is about ε ‖A‖ ‖w‖.
    [[nodiscard]] bool stalled(double r_dot_r, const Field2D& w) {
        if (r_dot_r < smallest_) {
            smallest_ = r_dot_r;
            count_ = 0;
            return false;
        }
        ++count_;
        return count_ >= max_count && std::sqrt(r_dot_r) <= 100.0 * roundoff(w);
    }

private:
    // In a row, without a new smallest residual. In a healthy run at 2047 × 2047, there were 3.
    static constexpr std::size_t max_count = 20;

    static double roundoff(const Field2D& w) {
        const Grid& g = w.grid();
        const double norm_a = 4.0 / (g.hx * g.hx) + 4.0 / (g.hy * g.hy);
        return std::numeric_limits<double>::epsilon() * norm_a * norm2(w);
    }

    double smallest_ = std::numeric_limits<double>::infinity();
    std::size_t count_ = 0;
};

} // namespace pde
