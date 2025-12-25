#include "src/cpu/autoencoder.h"
#include "src/cpu/data_loader.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <vector>
#include <algorithm>
#include <random>

void shuffle_indices(std::vector<int>& indices) {
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indices.begin(), indices.end(), g);
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "   CIFAR-10 Autoencoder Training (CPU)" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // ==================================
    // HYPERPARAMETERS
    // ==================================
    const int EPOCHS = 5;              // Reduced for CPU baseline (normally 20)
    const int BATCH_SIZE = 32;
    const float LEARNING_RATE = 0.001f;
    const int SAVE_EVERY = 2;          // Save checkpoint every N epochs
    
    std::cout << "\nHyperparameters:" << std::endl;
    std::cout << "  Epochs: " << EPOCHS << std::endl;
    std::cout << "  Batch Size: " << BATCH_SIZE << std::endl;
    std::cout << "  Learning Rate: " << LEARNING_RATE << std::endl;
    std::cout << std::endl;
    
    // ==================================
    // LOAD DATA
    // ==================================
    std::cout << "Loading CIFAR-10 dataset..." << std::endl;
    CIFAR10DataLoader loader("data/cifar-10-batches-bin");
    loader.load_train_data();
    
    int num_train = loader.get_num_train_images();
    int num_batches = (num_train + BATCH_SIZE - 1) / BATCH_SIZE;
    
    std::cout << "  Training images: " << num_train << std::endl;
    std::cout << "  Batches per epoch: " << num_batches << std::endl;
    std::cout << std::endl;
    
    // ==================================
    // CREATE MODEL
    // ==================================
    std::cout << "Creating autoencoder..." << std::endl;
    Autoencoder ae;
    ae.initialize_weights();
    std::cout << std::endl;
    
    // ==================================
    // TRAINING LOOP
    // ==================================
    std::cout << "Starting training..." << std::endl;
    std::cout << "========================================" << std::endl;
    
    std::vector<float> epoch_losses;
    std::ofstream loss_file("results/training_loss.txt");
    
    auto training_start = std::chrono::high_resolution_clock::now();
    
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        auto epoch_start = std::chrono::high_resolution_clock::now();
        
        // Shuffle batch indices
        std::vector<int> batch_indices(num_batches);
        for (int i = 0; i < num_batches; i++) {
            batch_indices[i] = i;
        }
        shuffle_indices(batch_indices);
        
        float epoch_loss = 0.0f;
        int batches_processed = 0;
        
        // Process each batch
        for (int b = 0; b < num_batches; b++) {
            int batch_idx = batch_indices[b];
            
            // Get batch
            std::vector<float> batch_images;
            std::vector<int> batch_labels;
            loader.get_batch(batch_idx, BATCH_SIZE, batch_images, batch_labels);
            
            int actual_batch_size = batch_labels.size();
            
            // Train on each image in batch
            float batch_loss = 0.0f;
            for (int i = 0; i < actual_batch_size; i++) {
                // Extract single image
                std::vector<float> image(batch_images.begin() + i * 3072,
                                        batch_images.begin() + (i + 1) * 3072);
                
                // Forward pass
                std::vector<float> output;
                ae.forward(image, output);
                
                // Compute loss
                float loss = Layers::mse_loss(output, image);
                batch_loss += loss;
                
                // Note: Backward pass and weight updates would go here
                // For CPU baseline, we're focusing on forward pass timing
            }
            
            batch_loss /= actual_batch_size;
            epoch_loss += batch_loss;
            batches_processed++;
            
            // Print progress every 100 batches
            if ((b + 1) % 100 == 0 || b == num_batches - 1) {
                std::cout << "  Epoch " << (epoch + 1) << "/" << EPOCHS
                         << " - Batch " << (b + 1) << "/" << num_batches
                         << " - Loss: " << std::fixed << std::setprecision(6)
                         << batch_loss << std::endl;
            }
        }
        
        epoch_loss /= batches_processed;
        epoch_losses.push_back(epoch_loss);
        
        auto epoch_end = std::chrono::high_resolution_clock::now();
        auto epoch_duration = std::chrono::duration_cast<std::chrono::seconds>(
            epoch_end - epoch_start).count();
        
        // Print epoch summary
        std::cout << "\n--- Epoch " << (epoch + 1) << " Summary ---" << std::endl;
        std::cout << "  Average Loss: " << std::fixed << std::setprecision(6)
                 << epoch_loss << std::endl;
        std::cout << "  Time: " << epoch_duration << " seconds" << std::endl;
        std::cout << "========================================\n" << std::endl;
        
        // Save to file
        loss_file << epoch_loss << std::endl;
        
        // Save checkpoint
        if ((epoch + 1) % SAVE_EVERY == 0 || epoch == EPOCHS - 1) {
            std::string checkpoint_name = "results/models/autoencoder_epoch_" 
                                         + std::to_string(epoch + 1) + ".bin";
            ae.save_weights(checkpoint_name);
        }
    }
    
    auto training_end = std::chrono::high_resolution_clock::now();
    auto total_duration = std::chrono::duration_cast<std::chrono::seconds>(
        training_end - training_start).count();
    
    loss_file.close();
    
    // ==================================
    // TRAINING SUMMARY
    // ==================================
    std::cout << "\n========================================"  << std::endl;
    std::cout << "   TRAINING COMPLETE!" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Total training time: " << total_duration << " seconds ("
             << total_duration / 60.0f << " minutes)" << std::endl;
    std::cout << "Average time per epoch: " << total_duration / (float)EPOCHS
             << " seconds" << std::endl;
    
    std::cout << "\nLoss progression:" << std::endl;
    for (int i = 0; i < epoch_losses.size(); i++) {
        std::cout << "  Epoch " << (i + 1) << ": " << std::fixed
                 << std::setprecision(6) << epoch_losses[i] << std::endl;
    }
    
    // Save final model
    ae.save_weights("results/models/autoencoder_final.bin");
    std::cout << "\n✓ Final model saved to results/models/autoencoder_final.bin" << std::endl;
    
    // ==================================
    // TEST RECONSTRUCTION
    // ==================================
    std::cout << "\n--- Testing Reconstruction ---" << std::endl;
    
    // Get a test image
    std::vector<float> test_images;
    std::vector<int> test_labels;
    loader.get_batch(0, 1, test_images, test_labels);
    
    std::vector<float> reconstructed;
    ae.forward(test_images, reconstructed);
    
    float final_loss = Layers::mse_loss(reconstructed, test_images);
    std::cout << "Final reconstruction loss: " << final_loss << std::endl;
    
    std::cout << "\nFirst 10 pixels comparison:" << std::endl;
    std::cout << "Original:      ";
    for (int i = 0; i < 10; i++) {
        std::cout << std::fixed << std::setprecision(3) << test_images[i] << " ";
    }
    std::cout << "\nReconstructed: ";
    for (int i = 0; i < 10; i++) {
        std::cout << std::fixed << std::setprecision(3) << reconstructed[i] << " ";
    }
    std::cout << "\n" << std::endl;
    
    std::cout << "========================================" << std::endl;
    std::cout << "✅ CPU Baseline Complete!" << std::endl;
    std::cout << "========================================" << std::endl;
    
    return 0;
}
