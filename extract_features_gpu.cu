#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <chrono>
#include <fstream>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA Error: %s\n", cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// Include all your GPU kernels from before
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
    const float* input, float* output, int H, int W, int C) {
    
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

// GPU Encoder class
class GPUEncoder {
public:
    float *d_conv1_w, *d_conv1_b;
    float *d_conv2_w, *d_conv2_b;
    
    float *d_input, *d_x1, *d_x1_relu, *d_x1_pool;
    float *d_x2, *d_x2_relu, *d_x2_pool;  // This is the 8192 features!
    
    GPUEncoder() {
        // Allocate weights
        CUDA_CHECK(cudaMalloc(&d_conv1_w, 3*3*3*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv1_b, 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv2_w, 3*3*256*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv2_b, 128 * sizeof(float)));
        
        // Initialize with random weights (in real code, load trained weights!)
        init_xavier(d_conv1_w, 3*3*3*256, 3*3*3, 256);
        init_xavier(d_conv2_w, 3*3*256*128, 3*3*256, 128);
        cudaMemset(d_conv1_b, 0, 256 * sizeof(float));
        cudaMemset(d_conv2_b, 0, 128 * sizeof(float));
        
        // Allocate activations
        CUDA_CHECK(cudaMalloc(&d_input, 32*32*3 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x1, 32*32*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x1_relu, 32*32*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x1_pool, 16*16*256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x2, 16*16*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x2_relu, 16*16*128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x2_pool, 8*8*128 * sizeof(float)));
    }
    
    ~GPUEncoder() {
        cudaFree(d_conv1_w); cudaFree(d_conv1_b);
        cudaFree(d_conv2_w); cudaFree(d_conv2_b);
        cudaFree(d_input); cudaFree(d_x1); cudaFree(d_x1_relu);
        cudaFree(d_x1_pool); cudaFree(d_x2); cudaFree(d_x2_relu);
        cudaFree(d_x2_pool);
    }
    
    void init_xavier(float* d_weights, int total_size, int fan_in, int fan_out) {
        float* h_weights = new float[total_size];
        float limit = sqrtf(6.0f / (fan_in + fan_out));
        for (int i = 0; i < total_size; i++) {
            h_weights[i] = ((float)rand() / RAND_MAX * 2.0f - 1.0f) * limit;
        }
        CUDA_CHECK(cudaMemcpy(d_weights, h_weights, total_size * sizeof(float),
                              cudaMemcpyHostToDevice));
        delete[] h_weights;
    }
    
    void encode(const float* h_image, float* h_features) {
        // Copy image to GPU
        CUDA_CHECK(cudaMemcpy(d_input, h_image, 32*32*3 * sizeof(float),
                              cudaMemcpyHostToDevice));
        
        // Layer 1: Conv + ReLU + MaxPool
        launch_conv2d(d_input, d_conv1_w, d_conv1_b, d_x1, 32, 32, 3, 256);
        launch_relu(d_x1, d_x1_relu, 32*32*256);
        launch_maxpool(d_x1_relu, d_x1_pool, 32, 32, 256);
        
        // Layer 2: Conv + ReLU + MaxPool (→ 8x8x128 = 8192 features!)
        launch_conv2d(d_x1_pool, d_conv2_w, d_conv2_b, d_x2, 16, 16, 256, 128);
        launch_relu(d_x2, d_x2_relu, 16*16*128);
        launch_maxpool(d_x2_relu, d_x2_pool, 16, 16, 128);
        
        // Copy features back
        CUDA_CHECK(cudaMemcpy(h_features, d_x2_pool, 8*8*128 * sizeof(float),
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
};

// Load CIFAR-10 data
void load_cifar10(const char* filename, float* images, int num_images) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("Error opening %s\n", filename);
        exit(1);
    }
    
    for (int i = 0; i < num_images; i++) {
        unsigned char label;
        unsigned char img[3072];
        
        fread(&label, 1, 1, f);
        fread(img, 1, 3072, f);
        
        for (int j = 0; j < 3072; j++) {
            images[i * 3072 + j] = img[j] / 255.0f;
        }
    }
    
    fclose(f);
}

int main() {
    printf("═══════════════════════════════════════\n");
    printf("  GPU Feature Extraction\n");
    printf("═══════════════════════════════════════\n\n");
    
    // For speed test, extract from 10,000 images
    const int num_images = 10000;
    const int image_size = 32 * 32 * 3;
    const int feature_size = 8 * 8 * 128;
    
    printf("Extracting features from %d images...\n", num_images);
    
    // Allocate host memory
    float* h_images = new float[num_images * image_size];
    float* h_features = new float[num_images * feature_size];
    
    // Load data (first batch only for speed test)
    printf("Loading images...\n");
    load_cifar10("data/cifar-10-batches-bin/data_batch_1.bin", h_images, num_images);
    printf("✓ Loaded %d images\n\n", num_images);
    
    // Create encoder
    printf("Initializing GPU encoder...\n");
    GPUEncoder encoder;
    printf("✓ Encoder ready\n\n");
    
    // Extract features with timing
    printf("Extracting features on GPU...\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < num_images; i++) {
        encoder.encode(&h_images[i * image_size], 
                      &h_features[i * feature_size]);
        
        if ((i + 1) % 1000 == 0) {
            printf("  Processed %d / %d images\n", i + 1, num_images);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    
    printf("\n✓ Feature extraction complete!\n\n");
    
    // Results
    printf("═══════════════════════════════════════\n");
    printf("Results:\n");
    printf("═══════════════════════════════════════\n");
    printf("Images processed: %d\n", num_images);
    printf("GPU time: %.2f seconds\n", duration / 1000.0f);
    printf("Time per image: %.2f ms\n", (float)duration / num_images);
    printf("\n");
    
    // Comparison
    float cpu_time_per_image = 140.0f;  // From your CPU baseline
    float estimated_cpu_total = cpu_time_per_image * num_images / 1000.0f;
    float speedup = estimated_cpu_total / (duration / 1000.0f);
    
    printf("Comparison:\n");
    printf("  CPU: ~%.1f seconds (%.0f ms per image)\n", 
           estimated_cpu_total, cpu_time_per_image);
    printf("  GPU: %.2f seconds (%.2f ms per image)\n",
           duration / 1000.0f, (float)duration / num_images);
    printf("  Speedup: %.1f×\n", speedup);
    printf("═══════════════════════════════════════\n");
    
    // Sample features
    printf("\nSample features from first image:\n");
    for (int i = 0; i < 10; i++) {
        printf("%.3f ", h_features[i]);
    }
    printf("...\n");
    
    delete[] h_images;
    delete[] h_features;
    
    return 0;
}
