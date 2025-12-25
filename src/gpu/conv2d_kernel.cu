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

// Naive Conv2D kernel
// Input: (H, W, C_in), Filters: (K, K, C_in, C_out), Output: (H, W, C_out)
// Assumes: padding=1, stride=1, kernel_size=3
__global__ void conv2d_kernel(
    const float* input,      // [H][W][C_in]
    const float* filters,    // [K][K][C_in][C_out]
    const float* bias,       // [C_out]
    float* output,           // [H][W][C_out]
    int H, int W, int C_in, int C_out) {
    
    const int K = 3;         // Kernel size
    const int padding = 1;
    
    // Each thread computes one output element
    int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;
    int out_c = blockIdx.z;
    
    if (out_h < H && out_w < W && out_c < C_out) {
        float sum = 0.0f;
        
        // Convolve: loop over kernel and input channels
        for (int kh = 0; kh < K; kh++) {
            for (int kw = 0; kw < K; kw++) {
                for (int in_c = 0; in_c < C_in; in_c++) {
                    // Input position (with padding)
                    int in_h = out_h + kh - padding;
                    int in_w = out_w + kw - padding;
                    
                    // Check bounds (zero padding)
                    if (in_h >= 0 && in_h < H && in_w >= 0 && in_w < W) {
                        // Input index: [in_h][in_w][in_c]
                        int input_idx = (in_h * W + in_w) * C_in + in_c;
                        
                        // Filter index: [kh][kw][in_c][out_c]
                        int filter_idx = ((kh * K + kw) * C_in + in_c) * C_out + out_c;
                        
                        sum += input[input_idx] * filters[filter_idx];
                    }
                }
            }
        }
        
        // Add bias
        sum += bias[out_c];
        
        // Output index: [out_h][out_w][out_c]
        int output_idx = (out_h * W + out_w) * C_out + out_c;
        output[output_idx] = sum;
    }
}

// Host function
void conv2d_gpu(
    const float* d_input,
    const float* d_filters,
    const float* d_bias,
    float* d_output,
    int H, int W, int C_in, int C_out) {
    
    // Configure grid and blocks
    dim3 threads(16, 16);  // 16x16 threads per block
    dim3 blocks(
        (W + threads.x - 1) / threads.x,
        (H + threads.y - 1) / threads.y,
        C_out  // One block per output channel
    );
    
    conv2d_kernel<<<blocks, threads>>>(
        d_input, d_filters, d_bias, d_output,
        H, W, C_in, C_out);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Test
int main() {
    printf("Testing GPU Conv2D Kernel (Naive)\n");
    printf("═══════════════════════════════════════\n\n");
    
    // Small test: 4x4x2 → 4x4x3
    const int H = 4, W = 4, C_in = 2, C_out = 3, K = 3;
    
    const int input_size = H * W * C_in;
    const int filter_size = K * K * C_in * C_out;
    const int bias_size = C_out;
    const int output_size = H * W * C_out;
    
    printf("Input shape:  (%d, %d, %d)\n", H, W, C_in);
    printf("Filter shape: (%d, %d, %d, %d)\n", K, K, C_in, C_out);
    printf("Output shape: (%d, %d, %d)\n\n", H, W, C_out);
    
    // Allocate host memory
    float *h_input = new float[input_size];
    float *h_filters = new float[filter_size];
    float *h_bias = new float[bias_size];
    float *h_output = new float[output_size];
    
    // Initialize with simple values
    for (int i = 0; i < input_size; i++) {
        h_input[i] = 1.0f;  // All ones
    }
    
    for (int i = 0; i < filter_size; i++) {
        h_filters[i] = 0.1f;  // Small weights
    }
    
    for (int i = 0; i < bias_size; i++) {
        h_bias[i] = 0.0f;  // Zero bias
    }
    
    // Allocate device memory
    float *d_input, *d_filters, *d_bias, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, input_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_filters, filter_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, bias_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, output_size * sizeof(float)));
    
    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_input, h_input, input_size * sizeof(float), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_filters, h_filters, filter_size * sizeof(float), 
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, bias_size * sizeof(float), 
                          cudaMemcpyHostToDevice));
    
    printf("Running convolution...\n");
    
    // Run convolution
    conv2d_gpu(d_input, d_filters, d_bias, d_output, H, W, C_in, C_out);
    
    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_output, d_output, output_size * sizeof(float), 
                          cudaMemcpyDeviceToHost));
    
    printf("✓ Convolution complete\n\n");
    
    // Display first few output values
    printf("Output sample (first channel, first row):\n");
    for (int w = 0; w < W; w++) {
        int idx = (0 * W + w) * C_out + 0;  // Row 0, channel 0
        printf("%.2f ", h_output[idx]);
    }
    printf("\n\n");
    
    // Sanity check: output should be non-zero
    bool has_nonzero = false;
    for (int i = 0; i < output_size; i++) {
        if (fabs(h_output[i]) > 1e-6) {
            has_nonzero = true;
            break;
        }
    }
    
    if (has_nonzero) {
        printf("Conv2D kernel working (produces non-zero output)!\n");
        
        // Calculate expected value for center pixels
        // With all-ones input and 0.1 weights:
        // Center pixel sees full 3x3x2 = 18 values
        // Sum = 18 * 1.0 * 0.1 = 1.8
        float expected_center = 1.8f;
        int center_idx = (H/2 * W + W/2) * C_out + 0;
        float center_val = h_output[center_idx];
        
        printf("Center pixel value: %.2f (expected ~%.2f)\n", 
               center_val, expected_center);
        
        if (fabs(center_val - expected_center) < 0.1f) {
            printf("Value looks correct!\n");
        }
    } else {
        printf("Conv2D kernel produced all zeros!\n");
    }
    
    // Cleanup
    delete[] h_input;
    delete[] h_filters;
    delete[] h_bias;
    delete[] h_output;
    
    cudaFree(d_input);
    cudaFree(d_filters);
    cudaFree(d_bias);
    cudaFree(d_output);
    
    return 0;
}
