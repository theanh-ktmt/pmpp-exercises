#include "timer.h"
#include <string.h>
#include <math.h>


__global__ void matmul_kernel(float* A, float* B, float* C, unsigned int N) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (unsigned int i = 0; i < N; i++) {
            sum += A[(size_t) row * N + i] * B[(size_t) i * N + col];
        }
        C[(size_t) row * N + col] = sum;
    }
}


void matmul_gpu(float* A, float* B, float* C, unsigned int N) {
    Timer timer;

    // allocate GPU memory
    startTime(&timer);
    float *A_d, *B_d, *C_d;
    cudaMalloc((void**) &A_d, (size_t) N * N * sizeof(float ));
    cudaMalloc((void**) &B_d, (size_t) N * N * sizeof(float));
    cudaMalloc((void**) &C_d, (size_t) N * N * sizeof(float));
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Allocation time");

    // copy data to GPU
    startTime(&timer);
    cudaMemcpy(A_d, A, (size_t) N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B, (size_t) N * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy to GPU time");

    // run kernel
    startTime(&timer);
    dim3 numThreadsPerBlock(32, 32); // z default to 1
    dim3 numBlocks(
        (N + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x, // ceiling
        (N + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y // ceiling
    );
    matmul_kernel<<< numBlocks, numThreadsPerBlock >>>(A_d, B_d, C_d, N);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Kernel time", GREEN);

    // copy data from GPU
    startTime(&timer);
    cudaMemcpy(C, C_d, (size_t) N * N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy from GPU time");

    // free GPU memory
    startTime(&timer);
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Deallocation time");
}


void matmul_cpu(float* A, float* B, float* C, unsigned int N) {
    // row -> k -> col order is cache friendly
    memset(C, 0, (size_t) N * N * sizeof(float));
    for (unsigned int row = 0; row < N; row++) {
        for (unsigned int k = 0; k < N; k++) {
            float a = A[(size_t) row * N + k];
            for (unsigned int col = 0; col < N; col++) {
                C[(size_t) row * N + col] += a * B[(size_t) k * N + col];
            }
        }
    }
}


// compare with a tolerance, CPU and GPU floats can differ in the last bits
bool verify(const float* expected, const float* actual, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float diff = fabsf(expected[i] - actual[i]);
        if (diff > 1e-3f * fabsf(expected[i]) + 1e-4f) {
            printf("Mismatch at index %zu: cpu = %f, gpu = %f\n", i, expected[i], actual[i]);
            return false;
        }
    }
    return true;
}


int main(int argc, char** argv) {
    // initialize the CUDA context before timing
    cudaDeviceSynchronize();

    unsigned int N = (argc > 1) ? atoi(argv[1]) : 1000;

    // allocate host memory and fill with random floats
    size_t n = (size_t) N * N; // 64-bit to avoid overflow
    float* A = (float*) malloc(n * sizeof(float));
    float* B = (float*) malloc(n * sizeof(float));
    float* C_cpu = (float*) malloc(n * sizeof(float));
    float* C_gpu = (float*) malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        A[i] = rand() / (float) RAND_MAX;
        B[i] = rand() / (float) RAND_MAX;
    }

    Timer timer;

    // CPU
    startTime(&timer);
    matmul_cpu(A, B, C_cpu, N);
    stopTime(&timer);
    printElapsedTime(timer, "CPU Time", CYAN);

    // GPU
    matmul_gpu(A, B, C_gpu, N);

    // check output
    bool ok = verify(C_cpu, C_gpu, n);
    printf("%sResult: %s%s\n", ok ? GREEN : RED, ok ? "PASS" : "FAIL", RESET);

    // free data
    free(A); free(B); free(C_cpu); free(C_gpu);
    return ok ? 0 : 1;
}
