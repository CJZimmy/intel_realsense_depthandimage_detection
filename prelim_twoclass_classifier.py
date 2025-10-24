import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ----------------------------
# 1. Basic settings
# ----------------------------
data_dir = "/home/ivlab/CJ_Camera/depth_and_image_detection/captures/depth"
batch_size = 16
num_epochs = 8
learning_rate = 0.001

# Where to save outputs (plots, model)
output_dir = "/home/ivlab/CJ_Camera/depth_and_image_detection"


# Check if GPU available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

# ----------------------------
# 2. Define image transformations
# ----------------------------
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),  # Resize all to same shape
        transforms.Grayscale(num_output_channels=3),  # Depth → 3-channel image
        transforms.ToTensor(),  # Convert to PyTorch tensor
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # Normalize 3 channels
    ]
)

# ----------------------------
# 3. Load dataset
# ----------------------------
if not os.path.isdir(data_dir):
    print(f"Data directory not found: {data_dir}", flush=True)
    sys.exit(1)

print("Checking data directory contents...", flush=True)
for entry in sorted(os.listdir(data_dir)):
    print("  ", entry, flush=True)

dataset = datasets.ImageFolder(root=data_dir, transform=transform)
class_names = dataset.classes  # ['can', 'not_can']
print("Classes found:", class_names, flush=True)
print("Total images found:", len(dataset), flush=True)

if len(dataset) == 0:
    print(
        "No images found in dataset. Make sure you have class subfolders with images.",
        flush=True,
    )
    sys.exit(1)

# Split into train/test sets
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
if train_size == 0:
    print(
        "Training set would be empty (not enough images). Need more data.", flush=True
    )
    sys.exit(1)

train_dataset, test_dataset = torch.utils.data.random_split(
    dataset, [train_size, test_size]
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ----------------------------
# 4. Define CNN model
# ----------------------------
print("Initializing model (may download weights)...", flush=True)
try:
    model = models.resnet18(weights="IMAGENET1K_V1")
except Exception as e:
    print(
        "Warning: failed to load pretrained weights, using random init. Error:",
        e,
        flush=True,
    )
    model = models.resnet18(weights=None)

model.fc = nn.Linear(model.fc.in_features, 2)  # 2 output classes: can / not_can
model = model.to(device)
print("Model ready.", flush=True)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ...existing code...
# ----------------------------
# 6. Training loop
# ----------------------------
train_losses = []
test_accuracies = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader, start=1):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 10 == 0 or batch_idx == len(train_loader):
            print(
                f"Epoch {epoch+1}/{num_epochs} | Batch {batch_idx}/{len(train_loader)} | Recent loss: {loss.item():.4f}",
                flush=True,
            )

    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)

    # Evaluate on test set
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total if total > 0 else 0.0
    test_accuracies.append(accuracy)

    print(
        f"Epoch [{epoch+1}/{num_epochs}] | Loss: {avg_loss:.4f} | Test Accuracy: {accuracy:.2f}%",
        flush=True,
    )

# ----------------------------
# 7. Plot training results
# ----------------------------
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Training Loss")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(test_accuracies, label="Test Accuracy")
plt.legend()
os.makedirs(output_dir, exist_ok=True)
plot_path = os.path.abspath(os.path.join(output_dir, "training_plots.png"))
plt.savefig(plot_path)
print(f"Saved training plots to {plot_path}", flush=True)

# ----------------------------
# 8. Save trained model
# ----------------------------
os.makedirs(output_dir, exist_ok=True)
save_path = os.path.abspath(
    os.path.join(output_dir, "prelim_twoclass_can_classifier.pth")
)
torch.save(model.state_dict(), save_path)
print(f"Model saved as {save_path}", flush=True)
