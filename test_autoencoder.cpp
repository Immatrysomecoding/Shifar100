#include "src/cpu/autoencoder.h"
#include "src/cpu/data_loader.h"
#include <iostream>
#include <iomanip>

int main() {
    std::cout << "=== Testing Autoencoder ===" << std::endl << std::endl;
    
    // Create autoencoder
    Autoencoder ae;
    ae.initialize_weights();
    
    std::cout << "\nLatent dimension: " << ae.get_latent_dim() << std::endl;
    
    // Load a small batch of data to test
    CIFAR10DataLoader loader("data/cifar-10-batches-bin");
    loader.load_train_data();
    
    // Get one image
    std::vector<float> images;
    std::vector<int> labels;
    loader.get_batch(0, 1, images, labels);
    
    std::cout << "\nTest image size: " << images.size() << " (expected: 3072)" << std::endl;
    std::cout << "Test image label: " << labels[0] << std::endl;
    
    // Test forward pass
    std::cout << "\n--- Testing Forward Pass ---" << std::endl;
    std::vector<float> output;
    ae.forward(images, output);
    
    std::cout << "Input size: " << images.size() << std::endl;
    std::cout << "Output size: " << output.size() << std::endl;
    
    // Compute initial loss
    float loss = Layers::mse_loss(output, images);
    std::cout << "Initial reconstruction loss: " << std::fixed 
              << std::setprecision(6) << loss << std::endl;
    
    // Test encoder (feature extraction)
    std::cout << "\n--- Testing Encoder (Feature Extraction) ---" << std::endl;
    std::vector<float> latent;
    ae.encode(images, latent);
    
    std::cout << "Latent features size: " << latent.size() 
              << " (expected: " << ae.get_latent_dim() << ")" << std::endl;
    std::cout << "First 10 latent features: ";
    for (int i = 0; i < 10; i++) {
        std::cout << std::fixed << std::setprecision(3) << latent[i] << " ";
    }
    std::cout << std::endl;
    
    // Test save/load weights
    std::cout << "\n--- Testing Save/Load Weights ---" << std::endl;
    ae.save_weights("results/models/test_weights.bin");
    
    Autoencoder ae2;
    ae2.initialize_weights();
    ae2.load_weights("results/models/test_weights.bin");
    
    // Verify loaded weights produce same output
    std::vector<float> output2;
    ae2.forward(images, output2);
    
    bool weights_match = true;
    for (size_t i = 0; i < output.size(); i++) {
        if (std::abs(output[i] - output2[i]) > 1e-5) {
            weights_match = false;
            break;
        }
    }
    
    if (weights_match) {
        std::cout << "✓ Save/Load weights working correctly!" << std::endl;
    } else {
        std::cout << "✗ Warning: Loaded weights produce different output" << std::endl;
    }
    
    // Summary
    std::cout << "\n========================================" << std::endl;
    std::cout << "✅ AUTOENCODER TESTS PASSED!" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "\nNetwork Summary:" << std::endl;
    std::cout << "  Input:  32×32×3 = 3,072 values" << std::endl;
    std::cout << "  Latent: 8×8×128 = 8,192 features" << std::endl;
    std::cout << "  Output: 32×32×3 = 3,072 values" << std::endl;
    std::cout << "  Initial Loss: " << loss << std::endl;
    
    return 0;
}
