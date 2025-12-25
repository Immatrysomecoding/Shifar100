import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading features from results/train_features.txt...")

def load_libsvm_sparse(filename, max_samples=None):
    features = []
    labels = []
    
    with open(filename, 'r') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
                
            parts = line.strip().split()
            label = int(parts[0])
            
            # Parse sparse features
            feature_dict = {}
            for part in parts[1:]:
                idx, val = part.split(':')
                feature_dict[int(idx)-1] = float(val)
            
            # Create dense feature vector
            feature_vec = [feature_dict.get(i, 0.0) for i in range(8192)]
            
            features.append(feature_vec)
            labels.append(label)
            
            if (i + 1) % 10000 == 0:
                print(f"  Loaded {i+1} samples...")
    
    return np.array(features), np.array(labels)

# Load all 50K features
print("Loading all features (this may take a minute)...")
X_all, y_all = load_libsvm_sparse('results/train_features.txt')

print(f"\n✓ Loaded {len(X_all)} samples")
print(f"  Feature dimension: {X_all.shape[1]}")

# Split: First 40K for training, Last 10K for testing
X_train = X_all[:40000]
y_train = y_all[:40000]
X_test = X_all[40000:50000]
y_test = y_all[40000:50000]

print(f"\nSplit:")
print(f"  Training: {len(X_train)} samples")
print(f"  Testing:  {len(X_test)} samples")

# Train SVM
print("\nTraining SVM (may take 5-10 minutes)...")
print("Using RBF kernel with C=10, gamma=scale")

svm = SVC(kernel='rbf', C=10, gamma='scale', verbose=True)
svm.fit(X_train, y_train)

print("\n✓ SVM training complete!")

# Predict on test set
print("\nEvaluating on test set...")
y_pred = svm.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*60}")
print(f"   Test Accuracy: {accuracy*100:.2f}%")
print(f"{'='*60}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
np.savetxt('results/confusion_matrix.txt', cm, fmt='%d')

# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']
plt.xticks(np.arange(10) + 0.5, class_names, rotation=45, ha='right')
plt.yticks(np.arange(10) + 0.5, class_names, rotation=0)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title(f'Confusion Matrix - Accuracy: {accuracy*100:.2f}%', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('results/figures/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Confusion matrix saved to results/figures/confusion_matrix.png")

# Per-class accuracy
print("\nPer-class accuracy:")
for i in range(10):
    if cm[i].sum() > 0:
        class_acc = cm[i,i] / cm[i].sum() * 100
        print(f"  {class_names[i]:12s}: {class_acc:5.2f}%")

# Save summary
with open('results/svm_results.txt', 'w') as f:
    f.write(f"SVM Classification Results\n")
    f.write(f"="*60 + "\n")
    f.write(f"Training samples: {len(X_train)}\n")
    f.write(f"Test samples: {len(X_test)}\n")
    f.write(f"Feature dimension: 8192\n")
    f.write(f"Kernel: RBF\n")
    f.write(f"Test Accuracy: {accuracy*100:.2f}%\n")
    f.write(f"\nPer-class accuracy:\n")
    for i in range(10):
        if cm[i].sum() > 0:
            class_acc = cm[i,i] / cm[i].sum() * 100
            f.write(f"  {class_names[i]:12s}: {class_acc:5.2f}%\n")

print("\n✓ Results saved to results/svm_results.txt")
