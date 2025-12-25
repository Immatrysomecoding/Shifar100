#include "layers.h"
#include <iostream>
#include <random>
#include <cmath>

// ============================================
// CONVOLUTION 2D
// ============================================
void Layers::conv2d(
    const std::vector<float>& input,
    const std::vector<float>& filters,
    const std::vector<float>& bias,
    std::vector<float>& output,
    int H, int W, int C_in, int C_out,
    int kernel_size,
    int padding,
    int stride) {
    
    // Output dimensions (with padding, same size)
    int H_out = H;
    int W_out = W;
    
    // Initialize output
    output.resize(H_out * W_out * C_out, 0.0f);
    
    int K = kernel_size;
    int K_half = K / 2;  // For 3x3, this is 1
    
    // For each output channel
    for (int oc = 0; oc < C_out; oc++) {
        // For each output position
        for (int h_out = 0; h_out < H_out; h_out++) {
            for (int w_out = 0; w_out < W_out; w_out++) {
                
                float sum = 0.0f;
                
                // Apply kernel
                for (int kh = 0; kh < K; kh++) {
                    for (int kw = 0; kw < K; kw++) {
                        // Input position (considering padding)
                        int h_in = h_out * stride + kh - padding;
                        int w_in = w_out * stride + kw - padding;
                        
                        // Check bounds (padding with zeros)
                        if (h_in < 0 || h_in >= H || w_in < 0 || w_in >= W) {
                            continue;  // Zero padding
                        }
                        
                        // Sum over input channels
                        for (int ic = 0; ic < C_in; ic++) {
                            int input_idx = idx3d(h_in, w_in, ic, H, W, C_in);
                            
                            // Filter index: [kh][kw][ic][oc]
                            int filter_idx = ((kh * K + kw) * C_in + ic) * C_out + oc;
                            
                            sum += input[input_idx] * filters[filter_idx];
                        }
                    }
                }
                
                // Add bias
                sum += bias[oc];
                
                // Write to output
                int output_idx = idx3d(h_out, w_out, oc, H_out, W_out, C_out);
                output[output_idx] = sum;
            }
        }
    }
}

// ============================================
// RELU ACTIVATION
// ============================================
void Layers::relu(const std::vector<float>& input, std::vector<float>& output) {
    output.resize(input.size());
    for (size_t i = 0; i < input.size(); i++) {
        output[i] = std::max(0.0f, input[i]);
    }
}

void Layers::relu_inplace(std::vector<float>& data) {
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = std::max(0.0f, data[i]);
    }
}

// ============================================
// MAX POOLING 2D
// ============================================
void Layers::maxpool2d(
    const std::vector<float>& input,
    std::vector<float>& output,
    int H, int W, int C,
    int pool_size,
    int stride) {
    
    int H_out = H / stride;
    int W_out = W / stride;
    
    output.resize(H_out * W_out * C);
    
    for (int c = 0; c < C; c++) {
        for (int h_out = 0; h_out < H_out; h_out++) {
            for (int w_out = 0; w_out < W_out; w_out++) {
                
                float max_val = -1e9f;
                
                // Find max in pool_size x pool_size window
                for (int ph = 0; ph < pool_size; ph++) {
                    for (int pw = 0; pw < pool_size; pw++) {
                        int h_in = h_out * stride + ph;
                        int w_in = w_out * stride + pw;
                        
                        if (h_in < H && w_in < W) {
                            int input_idx = idx3d(h_in, w_in, c, H, W, C);
                            max_val = std::max(max_val, input[input_idx]);
                        }
                    }
                }
                
                int output_idx = idx3d(h_out, w_out, c, H_out, W_out, C);
                output[output_idx] = max_val;
            }
        }
    }
}

// ============================================
// UPSAMPLING 2D (Nearest Neighbor)
// ============================================
void Layers::upsample2d(
    const std::vector<float>& input,
    std::vector<float>& output,
    int H, int W, int C,
    int scale) {
    
    int H_out = H * scale;
    int W_out = W * scale;
    
    output.resize(H_out * W_out * C);
    
    for (int c = 0; c < C; c++) {
        for (int h_out = 0; h_out < H_out; h_out++) {
            for (int w_out = 0; w_out < W_out; w_out++) {
                
                // Find corresponding input position
                int h_in = h_out / scale;
                int w_in = w_out / scale;
                
                int input_idx = idx3d(h_in, w_in, c, H, W, C);
                int output_idx = idx3d(h_out, w_out, c, H_out, W_out, C);
                
                output[output_idx] = input[input_idx];
            }
        }
    }
}

// ============================================
// MSE LOSS
// ============================================
float Layers::mse_loss(
    const std::vector<float>& predicted,
    const std::vector<float>& target) {
    
    if (predicted.size() != target.size()) {
        std::cerr << "Error: predicted and target size mismatch!" << std::endl;
        return -1.0f;
    }
    
    float sum = 0.0f;
    for (size_t i = 0; i < predicted.size(); i++) {
        float diff = predicted[i] - target[i];
        sum += diff * diff;
    }
    
    return sum / predicted.size();
}

// ============================================
// WEIGHT INITIALIZATION
// ============================================
void Layers::init_weights_xavier(
    std::vector<float>& weights,
    int fan_in,
    int fan_out) {
    
    std::random_device rd;
    std::mt19937 gen(rd());
    
    // Xavier initialization: uniform(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out)))
    float limit = std::sqrt(6.0f / (fan_in + fan_out));
    std::uniform_real_distribution<float> dist(-limit, limit);
    
    for (size_t i = 0; i < weights.size(); i++) {
        weights[i] = dist(gen);
    }
}
