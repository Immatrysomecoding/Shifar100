#include "src/cpu/data_loader.h"
#include <iostream>
#include <iomanip>

int main() {
    try {
        // Create data loader
        CIFAR10DataLoader loader("data/cifar-10-batches-bin");
        
        // Load training data
        loader.load_train_data();
        
        // Load test data
        loader.load_test_data();
        
        // Test getting a batch
        std::vector<float> images;
        std::vector<int> labels;
        loader.get_batch(0, 4, images, labels);  // Get first 4 images
        
        std::cout << "\n=== Batch Test ===" << std::endl;
        std::cout << "Batch size: " << labels.size() << std::endl;
        std::cout << "Images data size: " << images.size() 
                  << " (should be " << labels.size() * 3072 << ")" << std::endl;
        
        std::cout << "\nFirst 4 image labels: ";
        for (int i = 0; i < labels.size(); i++) {
            std::cout << labels[i] << " ";
        }
        std::cout << std::endl;
        
        std::cout << "\nFirst image, first 10 pixels: " << std::fixed << std::setprecision(3);
        for (int i = 0; i < 10; i++) {
            std::cout << images[i] << " ";
        }
        std::cout << std::endl;
        
        std::cout << "\n✓ Data loader test passed!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
