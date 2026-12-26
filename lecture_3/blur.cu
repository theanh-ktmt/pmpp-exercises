#include "timer.h"
#include <string.h>

#define BLUR_SIZE 1
#define BLUR_AREA ((BLUR_SIZE * 2 + 1) * (BLUR_SIZE * 2 + 1))


__global__ void blur_kernel(unsigned char* image, unsigned char* blurred, unsigned int width, unsigned int height) {
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outI = outRow * width + outCol;

    if (outRow < (int) height && outCol < (int) width) { // boundary condition
        int average = 0;
        for (int inRow = outRow - BLUR_SIZE; inRow <= outRow + BLUR_SIZE; inRow++) {
            for (int inCol = outCol - BLUR_SIZE; inCol <= outCol + BLUR_SIZE; inCol++) {
                if (inRow >= 0 && inRow < (int) height && inCol >= 0 && inCol < (int) width){
                    int inI = inRow * width + inCol;
                    average = average + image[inI];
                }
            }
        }

        blurred[outI] = (unsigned char) (average / BLUR_AREA);
    }
}


void blur_gpu(unsigned char* image, unsigned char* blurred, unsigned int width, unsigned int height) {
    Timer timer;

    // allocate GPU memory
    startTime(&timer);
    unsigned char *image_d, *blurred_d;
    cudaMalloc((void**) &image_d, (size_t) width * height * sizeof(unsigned char));
    cudaMalloc((void**) &blurred_d, (size_t) width * height * sizeof(unsigned char));
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Allocation time");

    // copy data to GPU
    startTime(&timer);
    cudaMemcpy(image_d, image, (size_t) width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy to GPU time");

    // run kernel
    startTime(&timer);
    dim3 numThreadsPerBlock(16, 16); // z default to 1
    dim3 numBlocks(
        (width + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x, // ceiling
        (height + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y // ceiling
    );
    blur_kernel<<< numBlocks, numThreadsPerBlock >>>(image_d, blurred_d, width, height);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Kernel time", GREEN);

    // copy data from GPU
    startTime(&timer);
    cudaMemcpy(blurred, blurred_d, (size_t) width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy from GPU time");

    // free GPU memory
    startTime(&timer);
    cudaFree(image_d); cudaFree(blurred_d);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Deallocation time");
}


void blur_cpu(unsigned char* image, unsigned char* blurred, unsigned int width, unsigned int height) {
    for (int row = 0; row < (int) height; row++) {
        for (int col = 0; col < (int) width; col++) {
            int average = 0;
            for (int inRow = row - BLUR_SIZE; inRow <= row + BLUR_SIZE; inRow++) {
                for (int inCol = col - BLUR_SIZE; inCol <= col + BLUR_SIZE; inCol++) {
                    if (inRow >= 0 && inRow < (int) height && inCol >= 0 && inCol < (int) width) {
                        average += image[(size_t) inRow * width + inCol];
                    }
                }
            }
            blurred[(size_t) row * width + col] = (unsigned char) (average / BLUR_AREA);
        }
    }
}


int main(int argc, char** argv) {
    // initialize the CUDA context before timing
    cudaDeviceSynchronize();

    unsigned int width = (argc > 1) ? atoi(argv[1]) : 8000;
    unsigned int height = (argc > 2) ? atoi(argv[2]) : 6000;
    size_t n = (size_t) width * height;

    // allocate host memory and fill with random pixels
    unsigned char* image = (unsigned char*) malloc(n * sizeof(unsigned char));
    unsigned char* blurred_cpu = (unsigned char*) malloc(n * sizeof(unsigned char));
    unsigned char* blurred_gpu = (unsigned char*) malloc(n * sizeof(unsigned char));
    for (size_t i = 0; i < n; i++) {
        image[i] = rand() % 256;
    }

    Timer timer;

    // CPU
    startTime(&timer);
    blur_cpu(image, blurred_cpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "CPU Time", CYAN);

    // GPU
    blur_gpu(image, blurred_gpu, width, height);

    // check output
    bool ok = memcmp(blurred_cpu, blurred_gpu, n) == 0;
    printf("%sResult: %s%s\n", ok ? GREEN : RED, ok ? "PASS" : "FAIL", RESET);

    // free data
    free(image); free(blurred_cpu); free(blurred_gpu);
    return ok ? 0 : 1;
}
