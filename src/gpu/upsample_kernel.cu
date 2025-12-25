#include <stdio.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA Error: %s\n", cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// Upsample2D kernel: Nearest neighbor, scale 2x
// Input: (H, W, C), Output: (2H, 2W, C)
__global__ void upsample2d_kernel(
    const float* input,
    float* output,
    int H, int W, int C) {
    
    // Each thread handles one output pixel
    int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.z;
    
    int H_out = H * 2;
    int W_out = W * 2;
    
    if (out_h < H_out && out_w < W_out && c < C) {
        // Map output position to input position (divide by 2)
        int in_h = out_h / 2;
        int in_w = out_w / 2;
        
        // Input index: [in_h][in_w][c]
        int in_idx = (in_h * W + in_w) * C + c;
        
        // Output index: [out_h][out_w][c]
        int out_idx = (out_h * W_out + out_w) * C + c;
        
        // Copy value (nearest neighbor)
        output[out_idx] = input[in_idx];
    }
}

// Host function
void upsample2d_gpu(
    const float* d_input,
    float* d_output,
    int H, int W, int C) {
    
    int H_out = H * 2;
    int W_out = W * 2;
    
    // Configure grid and blocks
    dim3 threads(16, 16);
    dim3 blocks(
        (W_out + threads.x - 1) / threads.x,
        (H_out + threads.y - 1) / threads.y,
        C
    );
    
    upsample2d_kernel<<<blocks, threads>>>(d_input, d_output, H, W, C);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Test
int main() {
    printf("Testing GPU Upsample2D Kernel\n");
    // Test: 2x2x2 → 4x4x2
    const int H = 2, W = 2, C = 2;
    const int input_size = H * W * C;
    const int output_size = (H*2) * (W*2) * C;
    
    // Create test input
    float h_input[input_size] = {
        1.0f, 2.0f,  // (0,0) ch0, ch1
        3.0f, 4.0f,  // (0,1) ch0, ch1
        5.0f, 6.0f,  // (1,0) ch0, ch1
        7.0f, 8.0f   // (1,1) ch0, ch1
    };
    
    printf("Input shape: (%d, %d, %d)\n", H, W, C);
    printf("Output shape: (%d, %d, %d)\n", H*2, W*2, C);
    
    printf("\nInput (first channel):\n");
    for (int h = 0; h < H; h++) {
        for (int w = 0; w < W; w++) {
            int idx = (h * W + w) * C + 0;  // Channel 0
            printf("%.0f ", h_input[idx]);
        }
        printf("\n");
    }
    
    float h_output[output_size];
    
    // Allocate GPU memory
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, input_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, output_size * sizeof(float)));
    
    // Copy to GPU
    CUDA_CHECK(cudaMemcpy(d_input, h_input, input_size * sizeof(float), 
                          cudaMemcpyHostToDevice));
    
    // Run Upsample
    upsample2d_gpu(d_input, d_output, H, W, C);
    
    // Copy back
    CUDA_CHECK(cudaMemcpy(h_output, d_output, output_size * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    
    printf("\nOutput (first channel):\n");
    for (int h = 0; h < H*2; h++) {
        for (int w = 0; w < W*2; w++) {
            int idx = (h * (W*2) + w) * C + 0;  // Channel 0
            printf("%.0f ", h_output[idx]);
        }
        printf("\n");
    }
    
    // Verify: each 2x2 block should have same value
    bool correct = true;
    for (int in_h = 0; in_h < H; in_h++) {
        for (int in_w = 0; in_w < W; in_w++) {
            for (int c = 0; c < C; c++) {
                int in_idx = (in_h * W + in_w) * C + c;
                float expected = h_input[in_idx];
                
                // Check all 4 corresponding output pixels
                for (int dh = 0; dh < 2; dh++) {
                    for (int dw = 0; dw < 2; dw++) {
                        int out_h = in_h * 2 + dh;
                        int out_w = in_w * 2 + dw;
                        int out_idx = (out_h * (W*2) + out_w) * C + c;
                        
                        if (fabs(h_output[out_idx] - expected) > 1e-5) {
                            printf("Error at (%d,%d,%d): expected %.1f, got %.1f\n",
                                   out_h, out_w, c, expected, h_output[out_idx]);
                            correct = false;
                        }
                    }
                }
            }
        }
    }
    
    if (correct) {
        printf("\n Upsample kernel working correctly!\n");
    } else {
        printf("\n Upsample kernel has errors!\n");
    }
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    
    
    return 0;
}
