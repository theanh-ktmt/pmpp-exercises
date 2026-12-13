#include "timer.h"
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>


// Abort with a readable message if a CUDA call fails.
#define CUDA_CHECK(call) do {                                              \
    cudaError_t err_ = (call);                                             \
    if (err_ != cudaSuccess) {                                             \
        fprintf(stderr, "CUDA error: %s (%s:%d)\n",                        \
                cudaGetErrorString(err_), __FILE__, __LINE__);             \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while (0)


__host__ __device__ float f(float a, float b) {
    return a + b;
}


void vecadd_cpu(float* x, float* y, float* z, unsigned int N) {
    for(unsigned int i = 0; i < N; i++) {
        z[i] = f(x[i], y[i]);
    }
}


// all threads execute the same kernel on different data (single program, multiple data)
__global__ void vecadd_kernel(float* x, float* y, float* z, unsigned int N) {
    unsigned int i = blockDim.x * blockIdx.x + threadIdx.x; // thread index
    if (i < N) {
        z[i] = f(x[i], y[i]);
    }
}


void vecadd_gpu(float* x, float* y, float* z, unsigned int N) {
    Timer t;
    const size_t bytes = (size_t)N * sizeof(float);

    // allocate memory
    float *x_d, *y_d, *z_d;
    startTime(&t);
    CUDA_CHECK(cudaMalloc((void**)&x_d, bytes));
    CUDA_CHECK(cudaMalloc((void**)&y_d, bytes));
    CUDA_CHECK(cudaMalloc((void**)&z_d, bytes));
    stopTime(&t);
    printElapsedTime(t, "  GPU allocate");

    // copy data to GPU
    startTime(&t);
    CUDA_CHECK(cudaMemcpy(x_d, x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(y_d, y, bytes, cudaMemcpyHostToDevice));
    stopTime(&t);
    printElapsedTime(t, "  copy to GPU");

    // call a GPU Kernel
    const unsigned int numThreadsPerBlock = 512;
    const unsigned int numBlocks = (N + numThreadsPerBlock - 1) / numThreadsPerBlock;
    startTime(&t);
    vecadd_kernel<<< numBlocks, numThreadsPerBlock >>>(x_d, y_d, z_d, N);
    CUDA_CHECK(cudaGetLastError());       // launch errors
    CUDA_CHECK(cudaDeviceSynchronize());  // wait for the kernel so we time it, and catch run-time errors
    stopTime(&t);
    printElapsedTime(t, "  kernel");

    // copy data from GPU
    startTime(&t);
    CUDA_CHECK(cudaMemcpy(z, z_d, bytes, cudaMemcpyDeviceToHost));
    stopTime(&t);
    printElapsedTime(t, "  copy from GPU");

    // deallocate GPU memory
    startTime(&t);
    CUDA_CHECK(cudaFree(x_d));
    CUDA_CHECK(cudaFree(y_d));
    CUDA_CHECK(cudaFree(z_d));
    stopTime(&t);
    printElapsedTime(t, "  GPU free");
}


// Compare the CPU and GPU results.
bool verify(const float* expected, const float* actual, unsigned int N) {
    for (unsigned int i = 0; i < N; i++) {
        if (fabsf(expected[i] - actual[i]) > 1e-5f) {
            fprintf(stderr, "Mismatch at index %u: cpu = %f, gpu = %f\n", i, expected[i], actual[i]);
            return false;
        }
    }
    return true;
}


int main(int argc, char** argv) {
    CUDA_CHECK(cudaDeviceSynchronize());  // initialize the CUDA context before timing

    // read N (default 1<<25)
    unsigned int N = 1u << 25;
    if (argc > 1) {
        long long v = atoll(argv[1]);
        if (v <= 0 || v > UINT_MAX) {
            fprintf(stderr, "N must be between 1 and %u\n", UINT_MAX);
            return EXIT_FAILURE;
        }
        N = (unsigned int)v;
    }

    // allocate memory and initialize data
    Timer timer;
    float* x     = (float*) malloc((size_t)N * sizeof(float));
    float* y     = (float*) malloc((size_t)N * sizeof(float));
    float* z_cpu = (float*) malloc((size_t)N * sizeof(float));
    float* z_gpu = (float*) malloc((size_t)N * sizeof(float));
    if (!x || !y || !z_cpu || !z_gpu) {
        fprintf(stderr, "Out of host memory for N = %u\n", N);
        return EXIT_FAILURE;
    }

    for (unsigned int i = 0; i < N; i++) {
        x[i] = rand();
        y[i] = rand();
    }

    // vector addition on CPU
    startTime(&timer);
    vecadd_cpu(x, y, z_cpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "CPU Time", CYAN);

    // vector addition on GPU
    printf("GPU steps:\n");
    startTime(&timer);
    vecadd_gpu(x, y, z_gpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "GPU Time (total)", GREEN);

    // check the GPU result against the CPU result
    bool ok = verify(z_cpu, z_gpu, N);
    printf("%sResult: %s%s\n", ok ? GREEN : RED, ok ? "PASS" : "FAIL", RESET);

    // free memory
    free(x); free(y); free(z_cpu); free(z_gpu);
    return ok ? 0 : 1;
}
