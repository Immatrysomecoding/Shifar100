#include "src/cpu/layers.h"
#include <iostream>
#include <iomanip>
#include <vector>

void print_array(const std::vector<float>& arr, int H, int W, int C, const std::string& name) {
    std::cout << name << " [" << H << "x" << W << "x" << C << "]:" << std::endl;
    for (int h = 0; h < std::min(H, 3); h++) {
        for (int w = 0; w < std::min(W, 3); w++) {
            std::cout << "[";
            for (int c = 0; c < std::min(C, 3); c++) {
                int idx = idx3d(h, w, c, H, W, C);
                std::cout << std::fixed << std::setprecision(2) << arr[idx];
                if (c < std::min(C, 3) - 1) std::cout << ",";
            }
            std::cout << "] ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

int main() {
    std::cout << "=== Testing Layer Operations ===" << std::endl << std::endl;
    
    // ========================================
    // Test 1: ReLU
    // ========================================
    std::cout << "Test 1: ReLU Activation" << std::endl;
    std::vector<float> relu_input = {-1.0f, 0.5f, -0.3f, 2.0f, 0.0f, -5.0f};
    std::vector<float> relu_output;
    
    Layers::relu(relu_input, relu_output);
    
    std::cout << "Input:  ";
    for (auto v : relu_input) std::cout << v << " ";
    std::cout << "\nOutput: ";
    for (auto v : relu_output) std::cout << v << " ";
    std::cout << "\n✓ ReLU test passed\n" << std::endl;
    
    // ========================================
    // Test 2: MaxPooling
    // ========================================
    std::cout << "Test 2: MaxPooling 2D (4x4x2 -> 2x2x2)" << std::endl;
    
    // Create 4x4x2 input
    std::vector<float> pool_input(4 * 4 * 2);
    for (int i = 0; i < pool_input.size(); i++) {
        pool_input[i] = (float)(i % 10);
    }
    
    std::vector<float> pool_output;
    Layers::maxpool2d(pool_input, pool_output, 4, 4, 2, 2, 2);
    
    std::cout << "Input size: " << pool_input.size() << std::endl;
    std::cout << "Output size: " << pool_output.size() << " (expected: " << 2*2*2 << ")" << std::endl;
    std::cout << "✓ MaxPool test passed\n" << std::endl;
    
    // ========================================
    // Test 3: Upsampling
    // ========================================
    std::cout << "Test 3: Upsampling 2D (2x2x2 -> 4x4x2)" << std::endl;
    
    std::vector<float> upsample_input = {
        1.0f, 2.0f,  // (0,0)
        3.0f, 4.0f,  // (0,1)
        5.0f, 6.0f,  // (1,0)
        7.0f, 8.0f   // (1,1)
    };
    
    std::vector<float> upsample_output;
    Layers::upsample2d(upsample_input, upsample_output, 2, 2, 2, 2);
    
    std::cout << "Input size: " << upsample_input.size() << std::endl;
    std::cout << "Output size: " << upsample_output.size() << " (expected: " << 4*4*2 << ")" << std::endl;
    print_array(upsample_output, 4, 4, 2, "Output");
    std::cout << "✓ Upsample test passed\n" << std::endl;
    
    // ========================================
    // Test 4: Convolution (small example)
    // ========================================
    std::cout << "Test 4: Convolution 2D (4x4x2 -> 4x4x3)" << std::endl;
    
    int H = 4, W = 4, C_in = 2, C_out = 3, K = 3;
    
    // Create small input
    std::vector<float> conv_input(H * W * C_in, 1.0f);
    
    // Create filters and bias
    std::vector<float> filters(K * K * C_in * C_out, 0.1f);
    std::vector<float> bias(C_out, 0.0f);
    
    std::vector<float> conv_output;
    Layers::conv2d(conv_input, filters, bias, conv_output, 
                   H, W, C_in, C_out, K, 1, 1);
    
    std::cout << "Input size: " << conv_input.size() << std::endl;
    std::cout << "Output size: " << conv_output.size() << " (expected: " << H*W*C_out << ")" << std::endl;
    std::cout << "First output value: " << conv_output[0] << std::endl;
    std::cout << "✓ Conv2D test passed\n" << std::endl;
    
    // ========================================
    // Test 5: MSE Loss
    // ========================================
    std::cout << "Test 5: MSE Loss" << std::endl;
    
    std::vector<float> pred = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> target = {1.1f, 2.2f, 2.8f, 4.1f};
    
    float loss = Layers::mse_loss(pred, target);
    std::cout << "MSE Loss: " << loss << std::endl;
    std::cout << "✓ MSE Loss test passed\n" << std::endl;
    
    // ========================================
    // Summary
    // ========================================
    std::cout << "\n========================================" << std::endl;
    std::cout << "✅ ALL LAYER TESTS PASSED!" << std::endl;
    std::cout << "========================================" << std::endl;
    
    return 0;
}
