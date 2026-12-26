#include <stdio.h>
#include <cuda_runtime.h>


int main(int argc, char** argv) {
    int devId = 0;
    cudaDeviceProp devProp;
    cudaGetDeviceProperties(&devProp, devId);

    int maxThreadsPerBlock = devProp.maxThreadsPerBlock;
    int maxThreadsPerMultiProcessor = devProp.maxThreadsPerMultiProcessor;

    printf("Max Threads Per Block: %d\n", maxThreadsPerBlock);
    printf("Max Threads Per SM: %d\n", maxThreadsPerMultiProcessor);
    return 0;
}
