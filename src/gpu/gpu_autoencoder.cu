#include <stdio.h>
#include <cuda_runtime.h>
#include <chrono>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// KERNEL DECLARATIONS


__global__ void conv2d_kernel(
    const float* input, const float* filters, const float* bias, float* output,
    int H, int W, int C_in, int C_out);

__global__ void relu_kernel(const float* input, float* output, int size);

__global__ void maxpool2d_kernel(
    const float* input, float* output,
    int H, int W, int C);

__global__ void upsample2d_kernel(
    const float* input, float* output,
    int H, int W, int C);

// KERNEL IMPLEMENTATIONS


__global__ void conv2d_kernel(
    const float* input, const float* filters, const float* bias, float* output,
    int H, int W, int C_in, int C_out) {
    
    const int K = 3, padding = 1;
    int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;
    int out_c = blockIdx.z;
    
    if (out_h < H && out_w < W && out_c < C_out) {
        float sum = 0.0f;
        
        for (int kh = 0; kh < K; kh++) {
            for (int kw = 0; kw < K; kw++) {
                for (int in_c = 0; in_c < C_in; in_c++) {
                    int in_h = out_h + kh - padding;
                    int in_w = out_w + kw - padding;
                    
                    if (in_h >= 0 && in_h < H && in_w >= 0 && in_w < W) {
                        int input_idx = (in_h * W + in_w) * C_in + in_c;
                        int filter_idx = ((kh * K + kw) * C_in + in_c) * C_out + out_c;
                        sum += input[input_idx] * filters[filter_idx];
                    }
                }
            }
        }
        
        sum += bias[out_c];
        int output_idx = (out_h * W + out_w) * C_out + out_c;
        output[output_idx] = sum;
    }
}

__global__ void relu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

__global__ void maxpool2d_kernel(
    const float* input, float* output,
    int H, int W, int C) {
    
    int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.z;
    
    int H_out = H / 2, W_out = W / 2;
    
    if (out_h < H_out && out_w < W_out && c < C) {
        int in_h = out_h * 2;
        int in_w = out_w * 2;
        
        float max_val = -1e9f;
        for (int ph = 0; ph < 2; ph++) {
            for (int pw = 0; pw < 2; pw++) {
                int h = in_h + ph;
                int w = in_w + pw;
                if (h < H && w < W) {
                    int idx = (h * W + w) * C + c;
                    max_val = fmaxf(max_val, input[idx]);
                }
            }
        }
        
        int out_idx = (out_h * W_out + out_w) * C + c;
        output[out_idx] = max_val;
    }
}

__global__ void upsample2d_kernel(
    const float* input, float* output,
    int H, int W, int C) {
    
    int out_h = blockIdx.y * blockDim.y + threadIdx.y;
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.z;
    
    int H_out = H * 2, W_out = W * 2;
    
    if (out_h < H_out && out_w < W_out && c < C) {
        int in_h = out_h / 2;
        int in_w = out_w / 2;
        
        int in_idx = (in_h * W + in_w) * C + c;
        int out_idx = (out_h * W_out + out_w) * C + c;
        
        output[out_idx] = input[in_idx];
    }
}


// GPU AUTOENCODER CLASS


class GPUAutoencoder {
public:
    // Network dimensions
    static const int INPUT_H = 32;
    static const int INPUT_W = 32;
    static const int INPUT_C = 3;
    
    // Device pointers for weights (simplified - random init)
    float *d_conv1_w, *d_conv1_b;  // 3x3x3x256
    float *d_conv2_w, *d_conv2_b;  // 3x3x256x128
    float *d_conv3_w, *d_conv3_b;  // 3x3x128x128
    float *d_conv4_w, *d_conv4_b;  // 3x3x128x256
    float *d_conv5_w, *d_conv5_b;  // 3x3x256x3
    
    // Device pointers for activations
    float *d_input, *d_output;
    float *d_x1, *d_x1_relu, *d_x1_pool;
    float *d_x2, *d_x2_relu, *d_x2_pool;
    float *d_x3, *d_x3_relu, *d_x3_up;
    float *d_x4, *d_x4_relu, *d_x4_up;
    
    GPUAutoencoder() {
        printf("Initializing GPU Autoencoder...\n");
        
        // Allocate weights (with random initialization)
        allocate_weights();
        
        // Allocate activation buffers
        allocate_activations();
        
        printf("✓ GPU Autoencoder initialized\n");
    }
    
    ~GPUAutoencoder() {
        // Free all memory
        cudaFree(d_conv1_w); cudaFree(d_conv1_b);
        cudaFree(d_conv2_w); cudaFree(d_conv2_b);
        cudaFree(d_conv3_w); cudaFree(d_conv3_b);
        cudaFree(d_conv4_w); cudaFree(d_conv4_b);
        cudaFree(d_conv5_w); cudaFree(d_conv5_b);
        
        cudaFree(d_input); cudaFree(d_output);
        cudaFree(d_x1); cudaFree(d_x1_relu); cudaFree(d_x1_pool);
        cudaFree(d_x2); cudaFree(d_x2_relu); cudaFree(d_x2_pool);
        cudaFree(d_x3); cudaFree(d_x3_relu); cudaFree(d_x3_up);
        cudaFree(d_x4); cudaFree(d_x4_relu); cudaFree(d_x4_up);
    }
    
    void allocate_weights() {
        // Conv1: 3x3x3x256
        CUDA_CHECK(cudaMalloc(&d_conv1_w, 3*3*3*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv1_b, 256 * sizeof(float)));
        init_weights_random(d_conv1_w, 3*3*3*256);
        init_bias_zero(d_conv1_b, 256);
        
        // Conv2: 3x3x256x128
        CUDA_CHECK(cudaMalloc(&d_conv2_w, 3*3*256*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv2_b, 128 * sizeof(float)));
        init_weights_random(d_conv2_w, 3*3*256*128);
        init_bias_zero(d_conv2_b, 128);
        
        // Conv3: 3x3x128x128
        CUDA_CHECK(cudaMalloc(&d_conv3_w, 3*3*128*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv3_b, 128 * sizeof(float)));
        init_weights_random(d_conv3_w, 3*3*128*128);
        init_bias_zero(d_conv3_b, 128);
        
        // Conv4: 3x3x128x256
        CUDA_CHECK(cudaMalloc(&d_conv4_w, 3*3*128*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv4_b, 256 * sizeof(float)));
        init_weights_random(d_conv4_w, 3*3*128*256);
        init_bias_zero(d_conv4_b, 256);
        
        // Conv5: 3x3x256x3
        CUDA_CHECK(cudaMalloc(&d_conv5_w, 3*3*256*3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv5_b, 3 * sizeof(float)));
        init_weights_random(d_conv5_w, 3*3*256*3);
        init_bias_zero(d_conv5_b, 3);
    }
    
    void allocate_activations() {
        CUDA_CHECK(cudaMalloc(&d_input, 32*32*3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, 32*32*3 * sizeof(float)));
        
        CUDA_CHECK(cudaMalloc(&d_x1, 32*32*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x1_relu, 32*32*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x1_pool, 16*16*256 * sizeof(float)));
        
        CUDA_CHECK(cudaMalloc(&d_x2, 16*16*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x2_relu, 16*16*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x2_pool, 8*8*128 * sizeof(float)));  // Latent!
        
        CUDA_CHECK(cudaMalloc(&d_x3, 8*8*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x3_relu, 8*8*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x3_up, 16*16*128 * sizeof(float)));
        
        CUDA_CHECK(cudaMalloc(&d_x4, 16*16*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x4_relu, 16*16*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x4_up, 32*32*256 * sizeof(float)));
    }
    
    void init_weights_random(float* d_weights, int size) {
        float* h_weights = new float[size];
        for (int i = 0; i < size; i++) {
            h_weights[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.2f;  // Small random
        }
        CUDA_CHECK(cudaMemcpy(d_weights, h_weights, size * sizeof(float), 
                              cudaMemcpyHostToDevice));
        delete[] h_weights;
    }
    
    void init_bias_zero(float* d_bias, int size) {
        CUDA_CHECK(cudaMemset(d_bias, 0, size * sizeof(float)));
    }
    
    void forward(const float* h_input, float* h_output) {
        // Copy input to GPU
        CUDA_CHECK(cudaMemcpy(d_input, h_input, 32*32*3 * sizeof(float), 
                              cudaMemcpyHostToDevice));
        
        // ENCODER
        // Layer 1: Conv(256) + ReLU + MaxPool
        launch_conv2d(d_input, d_conv1_w, d_conv1_b, d_x1, 32, 32, 3, 256);
        launch_relu(d_x1, d_x1_relu, 32*32*256);
        launch_maxpool(d_x1_relu, d_x1_pool, 32, 32, 256);
        
        // Layer 2: Conv(128) + ReLU + MaxPool  
        launch_conv2d(d_x1_pool, d_conv2_w, d_conv2_b, d_x2, 16, 16, 256, 128);
        launch_relu(d_x2, d_x2_relu, 16*16*128);
        launch_maxpool(d_x2_relu, d_x2_pool, 16, 16, 128);  // → Latent (8x8x128)
        
        // DECODER
        // Layer 3: Conv(128) + ReLU + Upsample
        launch_conv2d(d_x2_pool, d_conv3_w, d_conv3_b, d_x3, 8, 8, 128, 128);
        launch_relu(d_x3, d_x3_relu, 8*8*128);
        launch_upsample(d_x3_relu, d_x3_up, 8, 8, 128);
        
        // Layer 4: Conv(256) + ReLU + Upsample
        launch_conv2d(d_x3_up, d_conv4_w, d_conv4_b, d_x4, 16, 16, 128, 256);
        launch_relu(d_x4, d_x4_relu, 16*16*256);
        launch_upsample(d_x4_relu, d_x4_up, 16, 16, 256);
        
        // Layer 5: Conv(3) - Output
        launch_conv2d(d_x4_up, d_conv5_w, d_conv5_b, d_output, 32, 32, 256, 3);
        
        // Copy output back to host
        CUDA_CHECK(cudaMemcpy(h_output, d_output, 32*32*3 * sizeof(float), 
                              cudaMemcpyDeviceToHost));
    }
    
    void launch_conv2d(const float* input, const float* w, const float* b, 
                       float* output, int H, int W, int C_in, int C_out) {
        dim3 threads(16, 16);
        dim3 blocks((W + 15) / 16, (H + 15) / 16, C_out);
        conv2d_kernel<<<blocks, threads>>>(input, w, b, output, H, W, C_in, C_out);
    }
    
    void launch_relu(const float* input, float* output, int size) {
        int threads = 256;
        int blocks = (size + threads - 1) / threads;
        relu_kernel<<<blocks, threads>>>(input, output, size);
    }
    
    void launch_maxpool(const float* input, float* output, int H, int W, int C) {
        dim3 threads(16, 16);
        dim3 blocks((W/2 + 15) / 16, (H/2 + 15) / 16, C);
        maxpool2d_kernel<<<blocks, threads>>>(input, output, H, W, C);
    }
    
    void launch_upsample(const float* input, float* output, int H, int W, int C) {
        dim3 threads(16, 16);
        dim3 blocks((W*2 + 15) / 16, (H*2 + 15) / 16, C);
        upsample2d_kernel<<<blocks, threads>>>(input, output, H, W, C);
    }
};


// TEST


int main() {
    printf("  GPU Autoencoder Forward Pass Test\n");

    // Create autoencoder
    GPUAutoencoder ae;
    
    // Create test input (32x32x3)
    const int input_size = 32 * 32 * 3;
    float* h_input = new float[input_size];
    float* h_output = new float[input_size];
    
    // Initialize with random values [0, 1]
    srand(42);
    for (int i = 0; i < input_size; i++) {
        h_input[i] = (float)rand() / RAND_MAX;
    }
    
    printf("Input: 32x32x3 image\n");
    printf("First 10 pixels: ");
    for (int i = 0; i < 10; i++) printf("%.3f ", h_input[i]);
    printf("\n\n");
    
    // Run forward pass and time it
    printf("Running GPU forward pass...\n");
    
    auto start = std::chrono::high_resolution_clock::now();
    ae.forward(h_input, h_output);
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    
    printf("✓ Forward pass complete!\n");
    printf("Time: %ld ms\n\n", duration);
    
    printf("Output: 32x32x3 reconstruction\n");
    printf("First 10 pixels: ");
    for (int i = 0; i < 10; i++) printf("%.3f ", h_output[i]);
    printf("\n\n");
    
    // Check output is not all zeros
    bool has_output = false;
    for (int i = 0; i < input_size; i++) {
        if (fabs(h_output[i]) > 1e-6) {
            has_output = true;
            break;
        }
    }
    
    if (has_output) {
        printf("GPU Autoencoder working!\n");
        printf("   Forward pass time: %ld ms per image\n", duration);
    } else {
        printf("Output is all zeros - something wrong!\n");
    }
    
    delete[] h_input;
    delete[] h_output;
    
    printf("═══════════════════════════════════════\n");
    
    return 0;
}
