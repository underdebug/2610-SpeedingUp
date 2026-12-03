#include "CurveSamples.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cuda_runtime.h"

#include "Evaluate.cuh"

namespace {

constexpr int kDegree = 3;
constexpr int kControlCount = std::tuple_size_v<CurveValuePoints>;
constexpr int kVControlCount = std::tuple_size_v<SurfaceControlNet::value_type>;
constexpr int kMaxUControls = kControlCount + kDegree;
constexpr int kMaxUKnots = kMaxUControls + kDegree + 1;
constexpr int kStepsPerInterval = 24;
constexpr int kMaxUSamples = kControlCount * kStepsPerInterval + 1;
constexpr int kSurfaceUSamples = 61;
constexpr int kSurfaceVSamples = 25;
constexpr int kMaxSamples = kSurfaceUSamples * kSurfaceVSamples;
constexpr int kThreadsPerBlock = 128;

using Parameters = std::array<double, kControlCount>;
using BasisRow = std::array<double, kControlCount>;
using BasisMatrix = std::array<BasisRow, kControlCount>;

struct Spline {
    int u_controls;
    int v_controls;
    int v_degree;
    int u_samples;
    int v_samples;
    double knots_u[kMaxUKnots];
    double knots_v[kVControlCount + kDegree + 1];
    double3 controls[kMaxUControls * kVControlCount];
    double weights[kMaxUControls * kVControlCount];
    double parameters_u[kMaxUSamples];
    double parameters_v[kSurfaceVSamples];
};

struct DeviceSpline {
    Spline spline;
    double matrix[(kMaxUControls + kDegree) * (kVControlCount + kDegree) * 4 *
                  (kDegree + 1) * (kDegree + 1)];
    SurfacePoint samples[kMaxSamples];
};

struct LocalBasis {
    int first;
    std::array<double, kDegree + 1> weights;
};

void ValidateValuePoints(const CurveValuePoints& values, bool periodic) {
    for (const auto& point : values) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
            throw std::invalid_argument("Enter finite X and Y coordinates.");
        }
    }
    for (int i = 1; i < kControlCount; ++i) {
        if (values[i].x == values[i - 1].x && values[i].y == values[i - 1].y) {
            throw std::invalid_argument(
                "Consecutive value points must be different.");
        }
    }
    if (periodic && values.front().x == values.back().x &&
        values.front().y == values.back().y) {
        throw std::invalid_argument(
            "For a loop, enter the first value point only once.");
    }
}

Parameters ChordParameters(const CurveValuePoints& values) {
    std::array<long double, kControlCount> lengths{};
    for (int i = 1; i < kControlCount; ++i) {
        const long double dx =
            static_cast<long double>(values[i].x) - values[i - 1].x;
        const long double dy =
            static_cast<long double>(values[i].y) - values[i - 1].y;
        lengths[i] = lengths[i - 1] + std::hypot(dx, dy);
    }

    Parameters parameters{};
    for (int i = 1; i < kControlCount; ++i) {
        parameters[i] = static_cast<double>(lengths[i] / lengths.back());
        if (!(parameters[i] > parameters[i - 1])) {
            throw std::invalid_argument(
                "Consecutive chord lengths differ too much for a stable "
                "solve.");
        }
    }

    return parameters;
}

LocalBasis CalculateBasis(const double* knots, int degree, int count,
                          double u) {
    const int span = findSpan(degree, count, knots, u);
    LocalBasis basis{span - degree, {1.0}};
    std::array<double, kDegree + 1> left{};
    std::array<double, kDegree + 1> right{};
    for (int order = 1; order <= degree; ++order) {
        left[order] = u - knots[span + 1 - order];
        right[order] = knots[span + order] - u;
        double carry = 0;
        for (int i = 0; i < order; ++i) {
            const double term =
                basis.weights[i] / (right[i + 1] + left[order - i]);
            basis.weights[i] = carry + right[i + 1] * term;
            carry = left[order - i] * term;
        }
        basis.weights[order] = carry;
    }
    return basis;
}

int WrappedControl(int index) {
    return (index + kControlCount - 1) % kControlCount;
}

void InitializeUKnots(Spline& spline, bool periodic) {
    spline.u_controls = periodic ? kMaxUControls : kControlCount;
    if (periodic) {
        // Uniform knots with three wrapped controls give a C2 seam.
        for (int i = 0; i < kMaxUKnots; ++i) {
            spline.knots_u[i] = i - kDegree;
        }
    } else {

		// MINGJIE: Line strip Knots Setting 

        for (int i = kDegree + 1; i < kControlCount; ++i) {
            spline.knots_u[i] =
                static_cast<double>(i - kDegree) / (kControlCount - kDegree);
        }
        std::fill_n(spline.knots_u + kControlCount, kDegree + 1, 1.0);
    }
}

CurveValuePoints SolveControlPoints(const CurveValuePoints& values,
                                    const BasisMatrix& matrix) {
    // Solve both coordinates using the augmented matrix [N | X | Y].
    std::array<std::array<long double, kControlCount + 2>, kControlCount>
        system{};
    for (int i = 0; i < kControlCount; ++i) {
        std::copy(matrix[i].begin(), matrix[i].end(), system[i].begin());
        system[i][kControlCount] = values[i].x;
        system[i][kControlCount + 1] = values[i].y;
    }

    for (int column = 0; column < kControlCount; ++column) {
        int pivot = column;
        for (int row = column + 1; row < kControlCount; ++row) {
            if (std::abs(system[row][column]) >
                std::abs(system[pivot][column])) {
                pivot = row;
            }
        }
        if (std::abs(system[pivot][column]) <=
            64 * std::numeric_limits<double>::epsilon()) {
            throw std::invalid_argument(
                "These points produce an ill-conditioned interpolation.");
        }

        std::swap(system[column], system[pivot]);
        for (int row = column + 1; row < kControlCount; ++row) {
            const long double multiplier =
                system[row][column] / system[column][column];
            for (int entry = column + 1; entry < kControlCount + 2; ++entry) {
                system[row][entry] -= multiplier * system[column][entry];
            }
        }
    }

    CurveValuePoints controls{};
    for (int row = kControlCount - 1; row >= 0; --row) {
        long double x = system[row][kControlCount];
        long double y = system[row][kControlCount + 1];
        for (int column = row + 1; column < kControlCount; ++column) {
            x -= system[row][column] * controls[column].x;
            y -= system[row][column] * controls[column].y;
        }
        controls[row] = {static_cast<double>(x / system[row][row]),
                         static_cast<double>(y / system[row][row])};
        if (!std::isfinite(controls[row].x) ||
            !std::isfinite(controls[row].y)) {
            throw std::invalid_argument(
                "The calculated control points exceed the coordinate range.");
        }
    }
    return controls;
}

void CheckCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(result));
    }
}

bool HasCudaDevice() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        status == cudaErrorInitializationError) {
        return false;
    }
    CheckCuda(status, "Check for a CUDA device");
    return count > 0;
}

__global__ void EvaluateSamples(DeviceSpline* device) {
    auto& spline = device->spline;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= spline.u_samples * spline.v_samples) {
        return;
    }

    const double u = spline.parameters_u[index / spline.v_samples];
    const double v = spline.parameters_v[index % spline.v_samples];
    const int span_u = findSpan(kDegree, spline.u_controls, spline.knots_u, u);
    const int span_v =
        findSpan(spline.v_degree, spline.v_controls, spline.knots_v, v);
    const double local_u =
        (u - spline.knots_u[span_u]) /
        (spline.knots_u[span_u + 1] - spline.knots_u[span_u]);
    const double local_v =
        (v - spline.knots_v[span_v]) /
        (spline.knots_v[span_v + 1] - spline.knots_v[span_v]);
    double* coefficients =
        device->matrix + MatrixNPosition(span_u, span_v, kDegree,
                                         spline.v_degree, spline.u_controls,
                                         spline.v_controls, 0);
    const double3 point = homogenousToCartesian(MatrixSurfacePoint(
        coefficients, kDegree, spline.v_degree, spline.u_controls,
        spline.v_controls, spline.knots_u, spline.knots_v, local_u, local_v));
    device->samples[index] = {point.x, point.y, point.z};
}

std::vector<SurfacePoint> EvaluateOnCuda(const Spline& spline) {
    DeviceSpline* device = nullptr;
    CheckCuda(cudaMalloc(&device, sizeof(DeviceSpline)), "Allocate spline");
    const std::unique_ptr<DeviceSpline, decltype(&cudaFree)> allocation(
        device, cudaFree);
    CheckCuda(cudaMemcpy(&device->spline, &spline, sizeof(spline),
                         cudaMemcpyHostToDevice),
              "Upload spline");

	// MINGJIE: call GetMatrixN
    GetMatrixN<<<spline.u_controls + kDegree,
                 spline.v_controls + spline.v_degree>>>(
        device->matrix, kDegree, spline.v_degree, spline.u_controls,
        spline.v_controls, device->spline.knots_u, device->spline.knots_v,
        device->spline.controls, device->spline.weights);
    CheckCuda(cudaGetLastError(), "Launch GetMatrixN");
    const int count = spline.u_samples * spline.v_samples;
    EvaluateSamples<<<(count + kThreadsPerBlock - 1) / kThreadsPerBlock,
                      kThreadsPerBlock>>>(device);
    CheckCuda(cudaGetLastError(), "Launch spline evaluation");

    std::vector<SurfacePoint> samples(count);
    CheckCuda(cudaMemcpy(samples.data(), device->samples,
                         count * sizeof(SurfacePoint), cudaMemcpyDeviceToHost),
              "Download spline samples");
    return samples;
}

std::vector<SurfacePoint> EvaluateOnCpu(const Spline& spline) {
    std::vector<SurfacePoint> samples;
    samples.reserve(spline.u_samples * spline.v_samples);
    for (int u = 0; u < spline.u_samples; ++u) {
        const auto basis_u = CalculateBasis(
            spline.knots_u, kDegree, spline.u_controls, spline.parameters_u[u]);
        for (int v = 0; v < spline.v_samples; ++v) {
            const auto basis_v =
                CalculateBasis(spline.knots_v, spline.v_degree,
                               spline.v_controls, spline.parameters_v[v]);
            SurfacePoint point{};
            for (int i = 0; i <= kDegree; ++i) {
                for (int j = 0; j <= spline.v_degree; ++j) {
                    const auto control =
                        spline
                            .controls[(basis_u.first + i) * spline.v_controls +
                                      basis_v.first + j];
                    const double weight =
                        basis_u.weights[i] * basis_v.weights[j];
                    point.x += weight * control.x;
                    point.y += weight * control.y;
                    point.z += weight * control.z;
                }
            }
            samples.push_back(point);
        }
    }
    return samples;
}

std::vector<SurfacePoint> EvaluateSpline(Spline& spline, bool use_cuda) {
    std::fill_n(spline.weights, spline.u_controls * spline.v_controls, 1.0);
    auto samples = use_cuda ? EvaluateOnCuda(spline) : EvaluateOnCpu(spline);
    for (const auto& point : samples) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(point.z)) {
            throw std::runtime_error(
                "Spline evaluation produced a non-finite point.");
        }
    }
    return samples;
}

}  // namespace

InterpolatedCurve InterpolateCurve(const CurveValuePoints& values,
                                   bool periodic) {
    ValidateValuePoints(values, periodic);
    Parameters parameters{};
    Spline spline{};
    InitializeUKnots(spline, periodic);
    if (periodic) {
        for (int i = 0; i < kControlCount; ++i) {
            parameters[i] = i;
        }
    } else {
        parameters = ChordParameters(values);
        for (int i = kDegree + 1; i < kControlCount; ++i) {
            spline.knots_u[i] = 0;
            for (int j = i - kDegree; j < i; ++j) {
                spline.knots_u[i] += parameters[j];
            }
            spline.knots_u[i] /= kDegree;
        }
    }

    BasisMatrix matrix{};
    for (int i = 0; i < kControlCount; ++i) {
        const auto basis = CalculateBasis(spline.knots_u, kDegree,
                                          spline.u_controls, parameters[i]);
        for (int j = 0; j <= kDegree; ++j) {
            const int index = basis.first + j;
            matrix[i][periodic ? WrappedControl(index) : index] +=
                basis.weights[j];
        }
    }
    const auto controls = SolveControlPoints(values, matrix);
    for (int i = 0; i < spline.u_controls; ++i) {
        const auto point = controls[periodic ? WrappedControl(i) : i];
        spline.controls[i] = make_double3(point.x, point.y, 0);
    }

    // Include each interpolation parameter in the display samples.
    const int intervals = periodic ? kControlCount : kControlCount - 1;
    for (int i = 0; i < intervals; ++i) {
        const double begin = parameters[i];
        const double end =
            i + 1 == kControlCount ? kControlCount : parameters[i + 1];
        for (int step = 0; step < kStepsPerInterval; ++step) {
            spline.parameters_u[i * kStepsPerInterval + step] =
                begin + (end - begin) * step / kStepsPerInterval;
        }
    }
    spline.u_samples = intervals * kStepsPerInterval + 1;
    spline.parameters_u[spline.u_samples - 1] = periodic ? kControlCount : 1.0;
    spline.v_controls = spline.v_samples = 1;
    spline.knots_v[1] = 1.0;

    const bool use_cuda = HasCudaDevice();
    const auto points = EvaluateSpline(spline, use_cuda);

	// -exec source CurveSamples.cu_.py points

    std::vector<CurvePoint> samples;
    samples.reserve(points.size());
    for (const auto& point : points) {
        samples.push_back({point.x, point.y});
    }
    return {values, controls, std::move(samples), use_cuda};
}

SampledSurface SampleSurface(const SurfaceControlNet& controls,
                             bool periodic_u) {
    Spline spline{};
    InitializeUKnots(spline, periodic_u);
    spline.v_controls = kVControlCount;
    spline.v_degree = kDegree;
    std::fill_n(spline.knots_v + kVControlCount, kDegree + 1, 1.0);
    for (int u = 0; u < spline.u_controls; ++u) {
        const auto& row = controls[periodic_u ? WrappedControl(u) : u];
        for (int v = 0; v < kVControlCount; ++v) {
            const auto point = row[v];
            if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
                !std::isfinite(point.z)) {
                throw std::invalid_argument(
                    "Enter finite surface control points.");
            }
            spline.controls[u * kVControlCount + v] =
                make_double3(point.x, point.y, point.z);
        }
    }

    spline.u_samples = kSurfaceUSamples;
    spline.v_samples = kSurfaceVSamples;
    const double u_end = spline.knots_u[spline.u_controls];
    for (int u = 0; u < spline.u_samples; ++u) {
        spline.parameters_u[u] = u_end * u / (spline.u_samples - 1);
    }
    for (int v = 0; v < spline.v_samples; ++v) {
        spline.parameters_v[v] =
            static_cast<double>(v) / (spline.v_samples - 1);
    }
    const bool use_cuda = HasCudaDevice();
    return {EvaluateSpline(spline, use_cuda), spline.u_samples,
            spline.v_samples, use_cuda};
}
