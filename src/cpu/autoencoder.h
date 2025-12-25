#ifndef AUTOENCODER_H
#define AUTOENCODER_H

#include <vector>
#include <string>
#include "layers.h"

class Autoencoder {
public:
    Autoencoder();
    ~Autoencoder();
    
    // Initialize weights
    void initialize_weights();
    
    // Forward pass (full autoencoder)
    void forward(const std::vector<float>& input, 
                std::vector<float>& output);
    
    // Forward pass (encoder only - for feature extraction)
    void encode(const std::vector<float>& input,
               std::vector<float>& latent);
    
    // Training step
    float train_step(const std::vector<float>& input,
                    float learning_rate);
    
    // Save/Load weights
    void save_weights(const std::string& filename);
    void load_weights(const std::string& filename);
    
    // Get latent dimension
    int get_latent_dim() const { return 8 * 8 * 128; }
    
private:
    // Network dimensions
    static const int INPUT_H = 32;
    static const int INPUT_W = 32;
    static const int INPUT_C = 3;
    
    // Layer 1: Conv2D(256) + MaxPool
    std::vector<float> conv1_weights;  // 3×3×3×256
    std::vector<float> conv1_bias;     // 256
    
    // Layer 2: Conv2D(128) + MaxPool
    std::vector<float> conv2_weights;  // 3×3×256×128
    std::vector<float> conv2_bias;     // 128
    
    // Layer 3: Conv2D(128) - decoder start
    std::vector<float> conv3_weights;  // 3×3×128×128
    std::vector<float> conv3_bias;     // 128
    
    // Layer 4: Conv2D(256)
    std::vector<float> conv4_weights;  // 3×3×128×256
    std::vector<float> conv4_bias;     // 256
    
    // Layer 5: Conv2D(3) - output
    std::vector<float> conv5_weights;  // 3×3×256×3
    std::vector<float> conv5_bias;     // 3
    
    // Intermediate activations (for backward pass)
    std::vector<float> x1, x1_relu, x1_pool;  // After conv1
    std::vector<float> x2, x2_relu, x2_pool;  // After conv2 (latent)
    std::vector<float> x3, x3_relu, x3_up;    // After conv3
    std::vector<float> x4, x4_relu, x4_up;    // After conv4
    std::vector<float> x5;                     // After conv5 (output)
    
    // Gradients (simplified - we'll do basic gradient descent)
    std::vector<float> conv1_weights_grad;
    std::vector<float> conv1_bias_grad;
    std::vector<float> conv2_weights_grad;
    std::vector<float> conv2_bias_grad;
    std::vector<float> conv3_weights_grad;
    std::vector<float> conv3_bias_grad;
    std::vector<float> conv4_weights_grad;
    std::vector<float> conv4_bias_grad;
    std::vector<float> conv5_weights_grad;
    std::vector<float> conv5_bias_grad;
    
    // Helper: Compute gradients (simplified backprop)
    void backward(const std::vector<float>& input,
                 const std::vector<float>& output,
                 const std::vector<float>& target);
    
    // Helper: Update weights
    void update_weights(float learning_rate);
};

#endif
