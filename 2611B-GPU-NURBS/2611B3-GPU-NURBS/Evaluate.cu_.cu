#include <cuda_runtime.h>

#include "Evaluate.cuh"

int GetMatrixTest1()
{
	const double kKnots[] = {0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9};
	const int kDegree = 2;
	const int kKnotCount = sizeof(kKnots) / sizeof(kKnots[0]);
	const int kControlCount = kKnotCount - kDegree - 1;
	// A degree-zero V direction lets the surface kernel evaluate a curve.
	const int kVDegree = 0;
	const int kVControlCount = 1;
	const int kMatrixSize =
		MatrixNPosition(kControlCount, 0, kDegree, kVDegree, kControlCount, kVControlCount, 0);

	struct TestData {
		double knots[kKnotCount];
		double knotsV[2];
		double3 controls[kControlCount];
		double weights[kControlCount];
	};
	TestData* inputs = nullptr;
	double* matrix = nullptr;
	cudaError_t status = cudaMallocManaged(&inputs, sizeof(TestData));
	if (status == cudaSuccess) {
		status = cudaMallocManaged(&matrix, kMatrixSize * sizeof(double));
	}
	if (status != cudaSuccess) {
		fprintf(stderr, "Allocate test data: %s\n", cudaGetErrorString(status));
		cudaFree(inputs);
		return 1;
	}

	double* data = inputs->knots;
	for (int i = 0; i < kKnotCount; ++i) {
		data[i] = kKnots[i];
	}
	inputs->knotsV[0] = 0.0;
	inputs->knotsV[1] = 1.0;
	for (int i = 0; i < kControlCount; ++i) {
		inputs->controls[i] = make_double3(i, 0.0, 0.0);
		inputs->weights[i] = 1.0;
	}

	// -exec source Evaluate.cu_.py data

	GetMatrixN<<<kControlCount, kVControlCount>>>(
		matrix, kDegree, kVDegree, kControlCount, kVControlCount,
		data, inputs->knotsV, inputs->controls, inputs->weights);
	status = cudaDeviceSynchronize();
	cudaFree(matrix);
	cudaFree(inputs);
	if (status != cudaSuccess) {
		fprintf(stderr, "GetMatrixN: %s\n", cudaGetErrorString(status));
		return 1;
	}
	return 0;
}

int Main() {
	freopen("log.txt", "w", stdout);
    setvbuf(stdout, nullptr, _IONBF, 0);
    // tail -f log.txt
	printf("log");

	return GetMatrixTest1();
}
