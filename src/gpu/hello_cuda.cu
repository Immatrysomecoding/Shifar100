#include <stdio.h>
#include <cuda_runtime.h>

__global__ void hello_from_gpu() {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    printf("Hello from GPU thread %d!\n", idx);
}

int main() {
    printf("Testing CUDA...\n\n");
    
    // Launch 2 blocks, 4 threads each = 8 threads total
    hello_from_gpu<<<2, 4>>>();
    
    // Wait for GPU to finish
    cudaDeviceSynchronize();
    
    // Get GPU info
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    printf("GPU Name: %s\n", prop.name);
    printf("CUDA Cores: ~%d\n", prop.multiProcessorCount * 128);
    printf("Memory: %.2f GB\n", prop.totalGlobalMem / 1e9);
    printf("Max Threads/Block: %d\n", prop.maxThreadsPerBlock);
    printf("Shared Memory/Block: %.2f KB\n", prop.sharedMemPerBlock / 1024.0);

    
    return 0;
}
