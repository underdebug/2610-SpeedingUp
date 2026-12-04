#include <cmath>
#include <cstddef>
#include <cstdlib>

#include "CurveSamples.h"

namespace {

constexpr double kFullTurn = 6.2831853071795864769;

constexpr CurveValuePoints kLineStripValues = {{
    {0, 0},
    {1, 1.8},
    {2, 3.1},
    {3, 3.4},
    {4, 2.8},
    {5, 1.6},
    {6, 0.9},
    {7, 1.2},
    {8, 2.3},
    {9, 3.0},
}};

CurveValuePoints MakeLoopValues() {
    CurveValuePoints values{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double angle = kFullTurn * i / values.size();
        values[i] = {4 * std::cos(angle), 3 * std::sin(angle)};
    }
    return values;
}

SurfaceControlNet MakeSurfaceControls(bool periodic) {
    SurfaceControlNet controls{};
    for (std::size_t u = 0; u < controls.size(); ++u) {
        const double angle = kFullTurn * u / controls.size();
        for (std::size_t v = 0; v < controls[u].size(); ++v) {
            if (periodic) {
                const double radius =
                    2.7 + 0.25 * v + 0.2 * std::cos(2 * angle);
                controls[u][v] = {radius * std::cos(angle),
                                  radius * std::sin(angle), 2.0 * v};
            } else {
                controls[u][v] = {static_cast<double>(u), 1.7 * v,
                                  1.6 * std::sin(angle) * std::cos(0.8 * v)};
            }
        }
    }
    return controls;
}

}  // namespace

int main() {
    try {
        //const auto line_strip = InterpolateCurve(kLineStripValues);
        //const auto line_loop = InterpolateCurve(MakeLoopValues(), true);
        const auto surface = SampleSurface(MakeSurfaceControls(false), false);
        const auto closed_surface = SampleSurface(MakeSurfaceControls(true), true);
        return EXIT_SUCCESS;
    } catch (...) {
        return EXIT_FAILURE;
    }
}
