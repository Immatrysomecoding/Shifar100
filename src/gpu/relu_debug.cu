#include <stdio.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

__global__ void relu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        output[idx] = (input[idx] > 0.0f) ? input[idx] : 0.0f;
    }
}

int main() {
    printf("Testing ReLU with Full Error Checking\n");
    
    const int N = 10;
    float h_input[N] = {-1.5f, 2.3f, -0.5f, 4.2f, 0.0f, 
                        -3.1f, 1.7f, -0.8f, 5.0f, -2.0f};
    float h_output[N];
    
    printf("Input:  ");
    for (int i = 0; i < N; i++) printf("%.1f ", h_input[i]);
    printf("\n");
    
    // Allocate
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, N * sizeof(float)));
    
    printf("✓ Memory allocated\n");
    
    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice));
    printf("✓ Data copied to GPU\n");
    
    // Launch kernel
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    printf("Launching kernel: %d blocks, %d threads\n", blocks, threads);
    
    relu_kernel<<<blocks, threads>>>(d_input, d_output, N);
    
    // Check for launch error
    CUDA_CHECK(cudaGetLastError());
    printf("✓ Kernel launched\n");
    
    // Wait for completion
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("✓ Kernel completed\n");
    
    // Copy back
    CUDA_CHECK(cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost));
    printf("✓ Data copied back\n\n");
    
    printf("Output: ");
    for (int i = 0; i < N; i++) printf("%.1f ", h_output[i]);
    printf("\n\n");
    
    // Verify
    bool correct = true;
    for (int i = 0; i < N; i++) {
        float expected = (h_input[i] > 0.0f) ? h_input[i] : 0.0f;
        if (fabs(h_output[i] - expected) > 1e-5) {
            printf("Error at %d: expected %.1f, got %.1f\n", i, expected, h_output[i]);
            correct = false;
        }
    }
    
    if (correct) {
        printf("ReLU kernel working correctly!\n");
    } else {
        printf("ReLU kernel has errors!\n");
    }
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    
    return 0;
}
