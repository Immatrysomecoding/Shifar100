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

// MaxPool2D kernel: 2x2 pooling with stride 2
__global__ void maxpool2d_kernel(
    const float* input,
    float* output,
    int H, int W, int C) {
    
    // Each thread handles one output element
    int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.z;
    
    int H_out = H / 2;
    int W_out = W / 2;
    
    if (out_h < H_out && out_w < W_out && c < C) {
        // Input positions for 2x2 window
        int in_h = out_h * 2;
        int in_w = out_w * 2;
        
        // Find max in 2x2 window
        float max_val = -1e9f;
        
        for (int ph = 0; ph < 2; ph++) {
            for (int pw = 0; pw < 2; pw++) {
                int h = in_h + ph;
                int w = in_w + pw;
                
                if (h < H && w < W) {
                    // Index: [h][w][c] in HWC format
                    int idx = (h * W + w) * C + c;
                    max_val = fmaxf(max_val, input[idx]);
                }
            }
        }
        
        // Output index
        int out_idx = (out_h * W_out + out_w) * C + c;
        output[out_idx] = max_val;
    }
}

// Host function
void maxpool2d_gpu(
    const float* d_input,
    float* d_output,
    int H, int W, int C) {
    
    int H_out = H / 2;
    int W_out = W / 2;
    
    // Configure grid and blocks
    dim3 threads(16, 16);  // 16x16 threads per block
    dim3 blocks(
        (W_out + threads.x - 1) / threads.x,
        (H_out + threads.y - 1) / threads.y,
        C
    );
    
    maxpool2d_kernel<<<blocks, threads>>>(d_input, d_output, H, W, C);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Test
int main() {
    printf("Testing GPU MaxPool2D Kernel\n");
    
    // Test: 4x4x2 → 2x2x2
    const int H = 4, W = 4, C = 2;
    const int input_size = H * W * C;
    const int output_size = (H/2) * (W/2) * C;
    
    // Create test input
    float h_input[input_size];
    for (int i = 0; i < input_size; i++) {
        h_input[i] = (float)(i % 10);
    }
    
    printf("Input shape: (%d, %d, %d)\n", H, W, C);
    printf("Output shape: (%d, %d, %d)\n", H/2, W/2, C);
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
    
    // Run MaxPool
    maxpool2d_gpu(d_input, d_output, H, W, C);
    
    // Copy back
    CUDA_CHECK(cudaMemcpy(h_output, d_output, output_size * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    
    printf("\nOutput (first channel):\n");
    for (int h = 0; h < H/2; h++) {
        for (int w = 0; w < W/2; w++) {
            int idx = (h * (W/2) + w) * C + 0;  // Channel 0
            printf("%.0f ", h_output[idx]);
        }
        printf("\n");
    }
    bool correct = true;
    for (int out_h = 0; out_h < H/2; out_h++) {
        for (int out_w = 0; out_w < W/2; out_w++) {
            for (int c = 0; c < C; c++) {
                int out_idx = (out_h * (W/2) + out_w) * C + c;
                
                // Find expected max
                float expected_max = -1e9f;
                for (int ph = 0; ph < 2; ph++) {
                    for (int pw = 0; pw < 2; pw++) {
                        int in_h = out_h * 2 + ph;
                        int in_w = out_w * 2 + pw;
                        int in_idx = (in_h * W + in_w) * C + c;
                        expected_max = fmaxf(expected_max, h_input[in_idx]);
                    }
                }
                
                if (fabs(h_output[out_idx] - expected_max) > 1e-5) {
                    correct = false;
                    printf("Error at (%d,%d,%d): expected %.1f, got %.1f\n",
                           out_h, out_w, c, expected_max, h_output[out_idx]);
                }
            }
        }
    }
    
    if (correct) {
        printf("\n MaxPool kernel working correctly!\n");
    } else {
        printf("\n MaxPool kernel has errors!\n");
    }
    
    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);

    
    return 0;
}
