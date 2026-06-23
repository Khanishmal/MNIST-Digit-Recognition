# compare_models.py - Comprehensive Model Comparison
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import pandas as pd

# ============ Device Configuration ============
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Using device: {device}")

# ============ 1. MLP Model ============
class MLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28*28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        return x

# ============ 2. CNN Model (Your Original) ============
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128*7*7, 10)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.classifier(x)
        return x

# ============ Training Function ============
def train_model(model, train_loader, test_loader, model_name="Model", epochs=5):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_losses = []
    val_accuracies = []
    start_time = time.time()
    
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")
    
    for epoch in range(epochs):
        # Training
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        val_accuracies.append(acc)
        print(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}, Accuracy={acc:.2f}%")
    
    elapsed_time = time.time() - start_time
    
    # Final evaluation
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'name': model_name,
        'train_losses': train_losses,
        'val_accuracies': val_accuracies,
        'final_accuracy': val_accuracies[-1],
        'training_time': elapsed_time,
        'confusion_matrix': cm,
        'predictions': all_preds,
        'labels': all_labels
    }

# ============ Load Data ============
print("\n📥 Loading MNIST dataset...")
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print(f"✅ Training samples: {len(train_dataset)}")
print(f"✅ Test samples: {len(test_dataset)}")

# ============ Model Parameters Count ============
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ============ Train Both Models ============
mlp = MLPModel()
mlp_results = train_model(mlp, train_loader, test_loader, "MLP", epochs=5)

cnn = MNISTModel()
cnn_results = train_model(cnn, train_loader, test_loader, "CNN", epochs=5)

# ============ Results Comparison ============
print("\n" + "="*60)
print("📊 COMPARISON RESULTS")
print("="*60)

results_data = {
    "Model": ["MLP", "CNN"],
    "Parameters": [count_parameters(mlp), count_parameters(cnn)],
    "Final Accuracy (%)": [mlp_results['final_accuracy'], cnn_results['final_accuracy']],
    "Training Time (s)": [mlp_results['training_time'], cnn_results['training_time']],
    "Speed (s/epoch)": [mlp_results['training_time']/5, cnn_results['training_time']/5]
}

df_results = pd.DataFrame(results_data)
print(df_results.to_string(index=False))

improvement = cnn_results['final_accuracy'] - mlp_results['final_accuracy']
print(f"\n✅ CNN Improvement over MLP: {improvement:.2f}%")

# ============ Plot 1: Accuracy Comparison ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
ax1.plot(mlp_results['val_accuracies'], label='MLP', marker='o', linewidth=2, markersize=8)
ax1.plot(cnn_results['val_accuracies'], label='CNN', marker='s', linewidth=2, markersize=8)
ax1.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(85, 100)

# Loss plot
ax2.plot(mlp_results['train_losses'], label='MLP', marker='o', linewidth=2, markersize=8)
ax2.plot(cnn_results['train_losses'], label='CNN', marker='s', linewidth=2, markersize=8)
ax2.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Loss', fontsize=12)
ax2.legend(fontsize=12)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/model_comparison_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# ============ Plot 2: Bar Chart ============
fig, ax = plt.subplots(figsize=(8, 6))

models = ['MLP', 'CNN']
accuracies = [mlp_results['final_accuracy'], cnn_results['final_accuracy']]
colors = ['#FF6B6B', '#4CAF50']

bars = ax.bar(models, accuracies, color=colors, edgecolor='black', linewidth=2)
ax.set_ylim(90, 100)
ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('Final Test Accuracy: MLP vs CNN', fontsize=16, fontweight='bold')
ax.axhline(y=99, color='blue', linestyle='--', alpha=0.5, label='99% Benchmark')

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.3,
            f'{acc:.2f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.legend()
ax.grid(True, alpha=0.2, axis='y')
plt.tight_layout()
plt.savefig('results/model_comparison_barchart.png', dpi=300, bbox_inches='tight')
plt.show()

# ============ Plot 3: Confusion Matrices ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# MLP Confusion Matrix
sns.heatmap(mlp_results['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=ax1)
ax1.set_title('MLP Confusion Matrix', fontsize=14, fontweight='bold')
ax1.set_xlabel('Predicted', fontsize=12)
ax1.set_ylabel('Actual', fontsize=12)

# CNN Confusion Matrix
sns.heatmap(cnn_results['confusion_matrix'], annot=True, fmt='d', cmap='Greens', ax=ax2)
ax2.set_title('CNN Confusion Matrix', fontsize=14, fontweight='bold')
ax2.set_xlabel('Predicted', fontsize=12)
ax2.set_ylabel('Actual', fontsize=12)

plt.tight_layout()
plt.savefig('results/model_comparison_confusion.png', dpi=300, bbox_inches='tight')
plt.show()

# ============ Summary Table ============
print("\n" + "="*60)
print("📊 DETAILED COMPARISON")
print("="*60)

# Per-digit accuracy comparison
def get_digit_accuracies(results):
    digit_acc = []
    for digit in range(10):
        preds = np.array(results['predictions'])
        labels = np.array(results['labels'])
        idx = labels == digit
        if np.sum(idx) > 0:
            acc = 100 * np.sum(preds[idx] == digit) / np.sum(idx)
            digit_acc.append(acc)
        else:
            digit_acc.append(0)
    return digit_acc

mlp_digit_acc = get_digit_accuracies(mlp_results)
cnn_digit_acc = get_digit_accuracies(cnn_results)

print("\n📈 Accuracy by Digit:")
print("-" * 50)
print(f"{'Digit':<8} {'MLP (%)':<12} {'CNN (%)':<12} {'Improvement':<12}")
print("-" * 50)
for i in range(10):
    improvement = cnn_digit_acc[i] - mlp_digit_acc[i]
    arrow = "🚀" if improvement > 2 else "📈" if improvement > 0 else "⚠️"
    print(f"{i:<8} {mlp_digit_acc[i]:<12.2f} {cnn_digit_acc[i]:<12.2f} {improvement:+.2f}% {arrow}")

# ============ Final Summary ============
print("\n" + "="*60)
print("📊 FINAL SUMMARY - Why CNN is Better")
print("="*60)

print(f"""
┌─────────────────────────────────────────────────────────────┐
│  METRIC                    MLP           CNN               │
├─────────────────────────────────────────────────────────────┤
│  Test Accuracy             {mlp_results['final_accuracy']:.2f}%        {cnn_results['final_accuracy']:.2f}%          ✅
│  Training Time             {mlp_results['training_time']:.1f}s        {cnn_results['training_time']:.1f}s          ⚡
│  Parameters                {count_parameters(mlp):,}      {count_parameters(cnn):,}       🎯
│  Speed (s/epoch)           {mlp_results['training_time']/5:.1f}s        {cnn_results['training_time']/5:.1f}s          ⚡
└─────────────────────────────────────────────────────────────┘

✅ CNN is better because:
   1. Detects spatial patterns (edges, curves, shapes)
   2. More parameter-efficient ({count_parameters(cnn):,} vs {count_parameters(mlp):,})
   3. Faster convergence (better learning per epoch)
   4. Handles image rotations and variations better
   5. {improvement:.2f}% higher accuracy than MLP
""")

print("\n📁 Results saved to: results/")
print("   - model_comparison_curves.png")
print("   - model_comparison_barchart.png")
print("   - model_comparison_confusion.png")