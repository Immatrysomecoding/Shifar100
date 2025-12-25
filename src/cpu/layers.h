#ifndef LAYERS_H
#define LAYERS_H

#include <vector>
#include <cmath>
#include <algorithm>

// Helper function to convert (H, W, C) indices to flat index
inline int idx3d(int h, int w, int c, int H, int W, int C) {
    return (h * W * C) + (w * C) + c;
}

// ============================================
// LAYER OPERATIONS
// ============================================

class Layers {
public:
    // Convolution 2D
    // Input: (H, W, C_in), Filters: (K, K, C_in, C_out)
    // Output: (H, W, C_out) with same padding
    static void conv2d(
        const std::vector<float>& input,    // H x W x C_in
        const std::vector<float>& filters,  // K x K x C_in x C_out
        const std::vector<float>& bias,     // C_out
        std::vector<float>& output,         // H x W x C_out
        int H, int W, int C_in, int C_out,
        int kernel_size = 3,
        int padding = 1,
        int stride = 1
    );
    
    // ReLU activation: max(0, x)
    static void relu(
        const std::vector<float>& input,
        std::vector<float>& output
    );
    
    // ReLU in-place
    static void relu_inplace(std::vector<float>& data);
    
    // MaxPooling 2D (2x2, stride 2)
    // Input: (H, W, C), Output: (H/2, W/2, C)
    static void maxpool2d(
        const std::vector<float>& input,
        std::vector<float>& output,
        int H, int W, int C,
        int pool_size = 2,
        int stride = 2
    );
    
    // Upsampling 2D (nearest neighbor, scale 2x)
    // Input: (H, W, C), Output: (2H, 2W, C)
    static void upsample2d(
        const std::vector<float>& input,
        std::vector<float>& output,
        int H, int W, int C,
        int scale = 2
    );
    
    // MSE Loss
    static float mse_loss(
        const std::vector<float>& predicted,
        const std::vector<float>& target
    );
    
    // Helper: Initialize weights with Xavier/He initialization
    static void init_weights_xavier(
        std::vector<float>& weights,
        int fan_in,
        int fan_out
    );
};

#endif
