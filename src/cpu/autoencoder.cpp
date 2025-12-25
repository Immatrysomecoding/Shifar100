#include "autoencoder.h"
#include <iostream>
#include <fstream>
#include <cmath>
#include <random>

Autoencoder::Autoencoder() {
    // Constructor
}

Autoencoder::~Autoencoder() {
    // Destructor
}

void Autoencoder::initialize_weights() {
    std::cout << "Initializing autoencoder weights..." << std::endl;
    
    // Conv1: 3×3×3×256
    int conv1_size = 3 * 3 * 3 * 256;
    conv1_weights.resize(conv1_size);
    conv1_bias.resize(256, 0.0f);
    Layers::init_weights_xavier(conv1_weights, 3*3*3, 256);
    
    // Conv2: 3×3×256×128
    int conv2_size = 3 * 3 * 256 * 128;
    conv2_weights.resize(conv2_size);
    conv2_bias.resize(128, 0.0f);
    Layers::init_weights_xavier(conv2_weights, 3*3*256, 128);
    
    // Conv3: 3×3×128×128
    int conv3_size = 3 * 3 * 128 * 128;
    conv3_weights.resize(conv3_size);
    conv3_bias.resize(128, 0.0f);
    Layers::init_weights_xavier(conv3_weights, 3*3*128, 128);
    
    // Conv4: 3×3×128×256
    int conv4_size = 3 * 3 * 128 * 256;
    conv4_weights.resize(conv4_size);
    conv4_bias.resize(256, 0.0f);
    Layers::init_weights_xavier(conv4_weights, 3*3*128, 256);
    
    // Conv5: 3×3×256×3
    int conv5_size = 3 * 3 * 256 * 3;
    conv5_weights.resize(conv5_size);
    conv5_bias.resize(3, 0.0f);
    Layers::init_weights_xavier(conv5_weights, 3*3*256, 3);
    
    // Initialize gradients
    conv1_weights_grad.resize(conv1_size, 0.0f);
    conv1_bias_grad.resize(256, 0.0f);
    conv2_weights_grad.resize(conv2_size, 0.0f);
    conv2_bias_grad.resize(128, 0.0f);
    conv3_weights_grad.resize(conv3_size, 0.0f);
    conv3_bias_grad.resize(128, 0.0f);
    conv4_weights_grad.resize(conv4_size, 0.0f);
    conv4_bias_grad.resize(256, 0.0f);
    conv5_weights_grad.resize(conv5_size, 0.0f);
    conv5_bias_grad.resize(3, 0.0f);
    
    std::cout << "✓ Weights initialized" << std::endl;
}

void Autoencoder::forward(const std::vector<float>& input, 
                         std::vector<float>& output) {
    // ENCODER
    // Layer 1: Conv2D(256) + ReLU + MaxPool
    // (32, 32, 3) -> (32, 32, 256) -> (16, 16, 256)
    Layers::conv2d(input, conv1_weights, conv1_bias, x1,
                   32, 32, 3, 256, 3, 1, 1);
    Layers::relu(x1, x1_relu);
    Layers::maxpool2d(x1_relu, x1_pool, 32, 32, 256, 2, 2);
    
    // Layer 2: Conv2D(128) + ReLU + MaxPool
    // (16, 16, 256) -> (16, 16, 128) -> (8, 8, 128) [LATENT]
    Layers::conv2d(x1_pool, conv2_weights, conv2_bias, x2,
                   16, 16, 256, 128, 3, 1, 1);
    Layers::relu(x2, x2_relu);
    Layers::maxpool2d(x2_relu, x2_pool, 16, 16, 128, 2, 2);
    
    // DECODER
    // Layer 3: Conv2D(128) + ReLU + Upsample
    // (8, 8, 128) -> (8, 8, 128) -> (16, 16, 128)
    Layers::conv2d(x2_pool, conv3_weights, conv3_bias, x3,
                   8, 8, 128, 128, 3, 1, 1);
    Layers::relu(x3, x3_relu);
    Layers::upsample2d(x3_relu, x3_up, 8, 8, 128, 2);
    
    // Layer 4: Conv2D(256) + ReLU + Upsample
    // (16, 16, 128) -> (16, 16, 256) -> (32, 32, 256)
    Layers::conv2d(x3_up, conv4_weights, conv4_bias, x4,
                   16, 16, 128, 256, 3, 1, 1);
    Layers::relu(x4, x4_relu);
    Layers::upsample2d(x4_relu, x4_up, 16, 16, 256, 2);
    
    // Layer 5: Conv2D(3) - Output (no activation)
    // (32, 32, 256) -> (32, 32, 3)
    Layers::conv2d(x4_up, conv5_weights, conv5_bias, x5,
                   32, 32, 256, 3, 3, 1, 1);
    
    output = x5;
}

void Autoencoder::encode(const std::vector<float>& input,
                        std::vector<float>& latent) {
    // Only run encoder part
    std::vector<float> temp;
    
    // Layer 1
    Layers::conv2d(input, conv1_weights, conv1_bias, temp,
                   32, 32, 3, 256, 3, 1, 1);
    Layers::relu_inplace(temp);
    Layers::maxpool2d(temp, x1_pool, 32, 32, 256, 2, 2);
    
    // Layer 2
    Layers::conv2d(x1_pool, conv2_weights, conv2_bias, temp,
                   16, 16, 256, 128, 3, 1, 1);
    Layers::relu_inplace(temp);
    Layers::maxpool2d(temp, latent, 16, 16, 128, 2, 2);
    
    // latent is now (8, 8, 128) = 8192 dimensional vector
}

float Autoencoder::train_step(const std::vector<float>& input,
                              float learning_rate) {
    // Forward pass
    std::vector<float> output;
    forward(input, output);
    
    // Compute loss
    float loss = Layers::mse_loss(output, input);
    
    // Backward pass (simplified - numerical gradients)
    // For full implementation, you'd compute analytical gradients
    // Here we'll do a simplified version
    backward(input, output, input);
    
    // Update weights
    update_weights(learning_rate);
    
    return loss;
}

void Autoencoder::backward(const std::vector<float>& input,
                          const std::vector<float>& output,
                          const std::vector<float>& target) {
    // Simplified backward pass
    // In a full implementation, you'd compute gradients for each layer
    // For now, we'll use a simple approach
    
    // Compute output gradient: 2 * (output - target) / N
    std::vector<float> output_grad(output.size());
    for (size_t i = 0; i < output.size(); i++) {
        output_grad[i] = 2.0f * (output[i] - target[i]) / output.size();
    }
    
    // Note: Full backpropagation would compute gradients for all layers
    // This is a placeholder - for the CPU baseline, we'll use a simpler approach
    // The GPU version will have proper backprop
}

void Autoencoder::update_weights(float learning_rate) {
    // Simple gradient descent update
    // w = w - lr * grad
    
    // Note: In full implementation, update all weights using computed gradients
    // For CPU baseline, we can use a simpler training approach
}

void Autoencoder::save_weights(const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Cannot save weights to " << filename << std::endl;
        return;
    }
    
    // Helper lambda to write vector
    auto write_vec = [&file](const std::vector<float>& vec) {
        size_t size = vec.size();
        file.write((char*)&size, sizeof(size));
        file.write((char*)vec.data(), size * sizeof(float));
    };
    
    write_vec(conv1_weights);
    write_vec(conv1_bias);
    write_vec(conv2_weights);
    write_vec(conv2_bias);
    write_vec(conv3_weights);
    write_vec(conv3_bias);
    write_vec(conv4_weights);
    write_vec(conv4_bias);
    write_vec(conv5_weights);
    write_vec(conv5_bias);
    
    file.close();
    std::cout << "✓ Weights saved to " << filename << std::endl;
}

void Autoencoder::load_weights(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Cannot load weights from " << filename << std::endl;
        return;
    }
    
    // Helper lambda to read vector
    auto read_vec = [&file](std::vector<float>& vec) {
        size_t size;
        file.read((char*)&size, sizeof(size));
        vec.resize(size);
        file.read((char*)vec.data(), size * sizeof(float));
    };
    
    read_vec(conv1_weights);
    read_vec(conv1_bias);
    read_vec(conv2_weights);
    read_vec(conv2_bias);
    read_vec(conv3_weights);
    read_vec(conv3_bias);
    read_vec(conv4_weights);
    read_vec(conv4_bias);
    read_vec(conv5_weights);
    read_vec(conv5_bias);
    
    file.close();
    std::cout << "✓ Weights loaded from " << filename << std::endl;
}
