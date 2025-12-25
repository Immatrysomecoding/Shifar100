#include "data_loader.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <cstring>

CIFAR10DataLoader::CIFAR10DataLoader(const std::string& data_dir) 
    : data_dir(data_dir) {
}

void CIFAR10DataLoader::load_batch_file(
    const std::string& filename,
    std::vector<std::vector<float>>& images,
    std::vector<int>& labels) {
    
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Each record: 1 byte label + 3072 bytes image
    const int record_size = 3073;
    const int image_size = 3072;
    
    unsigned char buffer[record_size];
    
    while (file.read((char*)buffer, record_size)) {
        // Read label (first byte)
        int label = (int)buffer[0];
        labels.push_back(label);
        
        // Read image (remaining 3072 bytes)
        std::vector<float> image(image_size);
        for (int i = 0; i < image_size; i++) {
            // Normalize to [0, 1]
            image[i] = buffer[i + 1] / 255.0f;
        }
        images.push_back(image);
    }
    
    file.close();
    std::cout << "Loaded " << labels.size() << " images from " 
              << filename << std::endl;
}

void CIFAR10DataLoader::load_train_data() {
    std::cout << "Loading training data..." << std::endl;
    
    // Load 5 training batch files
    for (int i = 1; i <= 5; i++) {
        std::string filename = data_dir + "/data_batch_" + std::to_string(i) + ".bin";
        load_batch_file(filename, train_images, train_labels);
    }
    
    std::cout << "Total training images: " << train_images.size() << std::endl;
}

void CIFAR10DataLoader::load_test_data() {
    std::cout << "Loading test data..." << std::endl;
    
    std::string filename = data_dir + "/test_batch.bin";
    load_batch_file(filename, test_images, test_labels);
    
    std::cout << "Total test images: " << test_images.size() << std::endl;
}

void CIFAR10DataLoader::get_batch(
    int batch_idx, 
    int batch_size,
    std::vector<float>& images,
    std::vector<int>& labels) {
    
    int start_idx = batch_idx * batch_size;
    int end_idx = std::min(start_idx + batch_size, 
                           (int)train_images.size());
    
    images.clear();
    labels.clear();
    
    for (int i = start_idx; i < end_idx; i++) {
        // Flatten: append all 3072 values
        images.insert(images.end(), 
                     train_images[i].begin(), 
                     train_images[i].end());
        labels.push_back(train_labels[i]);
    }
}
