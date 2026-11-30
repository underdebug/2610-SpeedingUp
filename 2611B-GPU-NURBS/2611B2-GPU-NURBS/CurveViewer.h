#ifndef NURBS_CURVE_VIEWER_H_
#define NURBS_CURVE_VIEWER_H_

#include <variant>

#include "CurveSamples.h"

using NurbsGeometry = std::variant<InterpolatedCurve, SampledSurface>;
using NurbsInitializer = NurbsGeometry (*)(NurbsType);

int RunNurbsViewer(int argc, char* argv[], NurbsType type,
                   const NurbsGeometry& geometry, NurbsInitializer initialize);

#endif  // NURBS_CURVE_VIEWER_H_
