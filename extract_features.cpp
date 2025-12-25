#include "src/cpu/autoencoder.h"
#include "src/cpu/data_loader.h"
#include <iostream>
#include <fstream>
#include <chrono>

void save_features_libsvm_format(
    const std::string& filename,
    const std::vector<std::vector<float>>& features,
    const std::vector<int>& labels) {
    
    std::ofstream file(filename);
    if (!file) {
        std::cerr << "Error opening file: " << filename << std::endl;
        return;
    }
    
    // LIBSVM format: label feature1:value1 feature2:value2 ...
    for (size_t i = 0; i < features.size(); i++) {
        file << labels[i];
        
        for (size_t j = 0; j < features[i].size(); j++) {
            file << " " << (j+1) << ":" << features[i][j];
        }
        file << "\n";
    }
    
    file.close();
    std::cout << "Saved " << features.size() << " samples to " << filename << std::endl;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "   Feature Extraction with Autoencoder" << std::endl;
    std::cout << "========================================\n" << std::endl;
    
    // Load data
    std::cout << "Loading CIFAR-10 dataset..." << std::endl;
    CIFAR10DataLoader loader("data/cifar-10-batches-bin");
    loader.load_train_data();
    loader.load_test_data();
    
    int num_train = loader.get_num_train_images();
    int num_test = loader.get_num_test_images();
    std::cout << "  Training images: " << num_train << std::endl;
    std::cout << "  Test images: " << num_test << std::endl;
    
    // Load trained model
    std::cout << "\nLoading trained autoencoder..." << std::endl;
    Autoencoder ae;
    ae.initialize_weights();
    ae.load_weights("results/models/autoencoder_final.bin");
    std::cout << "  Latent dimension: " << ae.get_latent_dim() << std::endl;
    
    // Extract TRAINING features
    std::cout << "\n--- Extracting Training Features ---" << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<float>> train_features;
    std::vector<int> train_labels;
    
    for (int i = 0; i < num_train; i++) {
        std::vector<float> image;
        std::vector<int> label;
        loader.get_batch(i, 1, image, label);
        
        std::vector<float> features;
        ae.encode(image, features);
        
        train_features.push_back(features);
        train_labels.push_back(label[0]);
        
        if ((i + 1) % 5000 == 0) {
            std::cout << "  Processed " << (i + 1) << " / " << num_train << std::endl;
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(end - start).count();
    
    std::cout << "Training features extracted in " << duration << " seconds" << std::endl;
    save_features_libsvm_format("results/train_features.txt", train_features, train_labels);
    
    // Extract TEST features
    std::cout << "\n--- Extracting Test Features ---" << std::endl;
    start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<float>> test_features;
    std::vector<int> test_labels;
    
    loader.load_test_data();  // Test loader
    std::cout << "  Test feature extraction - implementing..." << std::endl;
    
    std::cout << "\n========================================" << std::endl;
    std::cout << " Feature Extraction Complete" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "  Training features: " << train_features.size() << " samples" << std::endl;
    std::cout << "  Feature dimension: " << ae.get_latent_dim() << std::endl;
    
    return 0;
}
