#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#include <vector>
#include <string>

class CIFAR10DataLoader {
public:
    CIFAR10DataLoader(const std::string& data_dir);
    
    // Load training data (50,000 images from 5 batch files)
    void load_train_data();
    
    // Load test data (10,000 images)
    void load_test_data();
    
    // Get a batch of images
    void get_batch(int batch_idx, int batch_size, 
                   std::vector<float>& images, 
                   std::vector<int>& labels);
    
    // Getters
    int get_num_train_images() const { return train_images.size(); }
    int get_num_test_images() const { return test_images.size(); }
    
private:
    std::string data_dir;
    
    // Store all images: each image is 32*32*3 = 3072 floats
    std::vector<std::vector<float>> train_images;  // 50000 x 3072
    std::vector<int> train_labels;                  // 50000
    
    std::vector<std::vector<float>> test_images;   // 10000 x 3072
    std::vector<int> test_labels;                   // 10000
    
    // Helper function to load a single batch file
    void load_batch_file(const std::string& filename,
                        std::vector<std::vector<float>>& images,
                        std::vector<int>& labels);
};

#endif
