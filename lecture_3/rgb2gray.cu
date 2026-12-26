#include "timer.h"
#include <cuda_runtime.h>
#include <string.h>


__host__ __device__ unsigned char rgb2gray_func(
    unsigned char red,
    unsigned char green,
    unsigned char blue
) {
    return (red * 3 + green * 6 + blue) / 10; // one way to convert RGB to grayscale
}


__global__ void rgb2gray_kernel(
    unsigned char* red, 
    unsigned char* green, 
    unsigned char* blue, 
    unsigned char* gray, 
    unsigned int width, 
    unsigned int height
) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;

    // pixel convert
    if (row < height && col < width) {
        unsigned int i = row * width + col; // row-major order
        gray[i] = rgb2gray_func(red[i], green[i], blue[i]); 
    }
    
}


void rgb2gray_gpu(
    unsigned char* red, 
    unsigned char* green, 
    unsigned char* blue, 
    unsigned char* gray, 
    unsigned int width, 
    unsigned int height
) {
    Timer timer;

    // allocate GPU memory
    startTime(&timer);
    unsigned char *red_d, *green_d, *blue_d, *gray_d;
    cudaMalloc((void**) &red_d, width * height * sizeof(unsigned char));
    cudaMalloc((void**) &green_d, width * height * sizeof(unsigned char));
    cudaMalloc((void**) &blue_d, width * height * sizeof(unsigned char));
    cudaMalloc((void**) &gray_d, width * height * sizeof(unsigned char));
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Allocate time");

    // copy data to GPU
    startTime(&timer);
    cudaMemcpy(red_d, red, width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(green_d, green, width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaMemcpy(blue_d, blue, width * height * sizeof(unsigned char), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy to GPU time");

    // call kernel
    startTime(&timer);
    // 32 threads in x dim, 32 threads in y dim and 1 thread in z dim
    // if not provide z dim, default is 1
    dim3 numThreadsPerBlock(32, 32);
    dim3 numBlocks(
        (width + numThreadsPerBlock.x - 1) / numThreadsPerBlock.x, 
        (height + numThreadsPerBlock.y - 1) / numThreadsPerBlock.y
    );
    rgb2gray_kernel<<< numBlocks, numThreadsPerBlock >>>(red_d, green_d, blue_d, gray_d, width, height);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Kernel time", GREEN);

    // copy data from GPU
    startTime(&timer);
    cudaMemcpy(gray, gray_d, width * height * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Copy from GPU time");

    // free GPU memory
    startTime(&timer);
    cudaFree(red_d);
    cudaFree(green_d);
    cudaFree(blue_d);
    cudaFree(gray_d);
    cudaDeviceSynchronize();
    stopTime(&timer);
    printElapsedTime(timer, "Deallocation time");
}


void rgb2gray_cpu(
    unsigned char* red,
    unsigned char* green,
    unsigned char* blue,
    unsigned char* gray,
    unsigned int width,
    unsigned int height
) {
    for (unsigned int row = 0; row < height; row++) {
        for (unsigned int col = 0; col < width; col++) {
            unsigned int i = row * width + col;
            gray[i] = rgb2gray_func(red[i], green[i], blue[i]);
        }
    }
}


int main(int argc, char** argv) {
    //initialize the CUDA context
    cudaDeviceSynchronize();

    unsigned int width = (argc > 1)? atoi(argv[1]) : 8000;
    unsigned int height = (argc > 2)? atoi(argv[2]) : 6000;
    size_t n = (size_t) width * height;

    // allocate host memory and fill with random number
    unsigned char* red = (unsigned char*) malloc(n * sizeof(unsigned char));
    unsigned char* green = (unsigned char*) malloc(n * sizeof(unsigned char));
    unsigned char* blue = (unsigned char*) malloc(n * sizeof(unsigned char));
    unsigned char* gray_cpu = (unsigned char*) malloc(n * sizeof(unsigned char));
    unsigned char* gray_gpu = (unsigned char*) malloc(n * sizeof(unsigned char));
    
    for (size_t i = 0; i < n; i++) {
        red[i] = rand() % 256;
        green[i] = rand() % 256;
        blue[i] = rand() % 256;
    }

    Timer timer;

    // CPU
    startTime(&timer);
    rgb2gray_cpu(red, green, blue, gray_cpu, width, height);
    stopTime(&timer);
    printElapsedTime(timer, "CPU Time", CYAN);

    // GPU
    rgb2gray_gpu(red, green, blue, gray_gpu, width, height);

    // check output
    bool ok = memcmp(gray_cpu, gray_gpu, n) == 0;
    printf("%sResult: %s%s\n", ok? GREEN : RED, ok? "PASS" : "FAIL", RESET);

    // free data
    free(red), free(green), free(blue), free(gray_cpu), free(gray_gpu);
    return ok? 0 : 1;
}