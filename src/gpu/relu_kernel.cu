#include <stdio.h>
#include <cuda_runtime.h>

// GPU kernel: ReLU activation
__global__ void relu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < size) {
        float val = input[idx];
        output[idx] = (val > 0.0f) ? val : 0.0f;
    }
}

// Host function
void relu_gpu(const float* d_input, float* d_output, int size) {
    int threads_per_block = 256;
    int num_blocks = (size + threads_per_block - 1) / threads_per_block;
    
    relu_kernel<<<num_blocks, threads_per_block>>>(d_input, d_output, size);
    
    // Check for errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }
    
    cudaDeviceSynchronize();
}

int main() {
    printf("Testing GPU ReLU Kernel (Fixed)\n");
    
    const int N = 10;
    float h_input[N] = {-1.5f, 2.3f, -0.5f, 4.2f, 0.0f, 
                        -3.1f, 1.7f, -0.8f, 5.0f, -2.0f};
    float h_output[N] = {0};  // Initialize to zero
    
    printf("Input:  ");
    for (int i = 0; i < N; i++) printf("%.1f ", h_input[i]);
    printf("\n");
    
    // Allocate GPU memory
    float *d_input, *d_output;
    size_t bytes = N * sizeof(float);
    
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, bytes);
    
    // Check allocation
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Malloc Error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    
    // Copy to GPU
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);
    
    // Initialize output to -999 to verify it's being written
    float init_val = -999.0f;
    for (int i = 0; i < N; i++) h_output[i] = init_val;
    cudaMemcpy(d_output, h_output, bytes, cudaMemcpyHostToDevice);
    
    // Run ReLU on GPU
    relu_gpu(d_input, d_output, N);
    
    // Copy result back
    cudaMemcpy(h_output, d_output, bytes, cudaMemcpyDeviceToHost);
    
    printf("Output: ");
    for (int i = 0; i < N; i++) printf("%.1f ", h_output[i]);
    printf("\n\n");
    
    // Verify correctness
    bool correct = true;
    for (int i = 0; i < N; i++) {
        float expected = (h_input[i] > 0.0f) ? h_input[i] : 0.0f;
        if (fabs(h_output[i] - expected) > 1e-5) {
            printf("Error at index %d: expected %.1f, got %.1f\n", 
                   i, expected, h_output[i]);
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
