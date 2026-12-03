#ifndef NURBS_CURVE_SAMPLES_H_
#define NURBS_CURVE_SAMPLES_H_

#include <array>
#include <vector>

struct CurvePoint {
    double x;
    double y;
};

using CurveValuePoints = std::array<CurvePoint, 10>;

struct InterpolatedCurve {
    CurveValuePoints value_points;
    CurveValuePoints control_points;
    std::vector<CurvePoint> points;
};

struct SurfacePoint {
    double x;
    double y;
    double z;
};

// The outer index is U. The inner index is V.
using SurfaceControlNet = std::array<std::array<SurfacePoint, 4>, 10>;

struct SampledSurface {
    std::vector<SurfacePoint> points;
    int u_count;
    int v_count;
};

InterpolatedCurve InterpolateCurve(const CurveValuePoints& values,
                                   bool periodic = false);
SampledSurface SampleSurface(const SurfaceControlNet& controls,
                             bool periodic_u);

#endif  // NURBS_CURVE_SAMPLES_H_
