# %% [markdown]
# # Part 2: CNN using PyTorch with GradCAM
# 
# ## CS 437: Deep Learning — Spring 2026
# 
# ---
# 
# ### 🎯 Assignment Overview
# 
# In this part, you will:
# 
# 1. **Design** a CNN with less than 1 million parameters using PyTorch
# 2. **Train** the model on CIFAR-10
# 3. **Visualize** predictions and confusion matrices
# 4. **Use** GradCAM (provided) for visual explanations
# 5. **Implement** visualization functions to analyze attention regions at different layers
# 
# **Dataset**: CIFAR-10 (60,000 color 32×32 images, 10 classes)
# 
# ---
# 
# ### 📋 Grading Rubric
# 
# | Section | Points | Description |
# |---------|--------|-------------|
# | Part 2: CNN Architecture (<1M params) | 20 | Efficient architecture design |
# | Part 3: Training Implementation | 15 | Correct training loop and evaluation |
# | Part 4: Confusion Matrix & Predictions | 15 | Visualization of model performance |
# | Part 6: GradCAM Visualizations | 30 | Single-image and multi-layer visualizations |
# | Part 7: Analysis Questions | 20 | Written analysis and critical thinking |
# | **Total** | **100** | |
# 
# ---
# 
# ### ⚠️ Instructions
# 
# - Complete all cells marked with `# TODO`
# - Your CNN must have **less than 1 million parameters**
# - Do NOT modify the hyperparameters or random seeds
# - GradCAM class is provided — focus on using it effectively for visualizations
# - Run all cells in order
# - Submit the completed `.ipynb` file with all outputs

# %% [markdown]
# ## Part 0: Environment Setup & Imports

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tqdm.auto import tqdm
import time
import cv2

# Set seeds for reproducibility (DO NOT MODIFY)
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %%
# Configuration (DO NOT MODIFY)
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NUM_EPOCHS = 15
NUM_CLASSES = 10

# %% [markdown]
# ## Part 1: Data Loading

# %%
# Data loading (provided)
transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

train_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_train
)
test_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")
print(f"Image shape: {train_dataset[0][0].shape}")

# %%
# Visualize sample images (provided)
fig, axes = plt.subplots(2, 5, figsize=(12, 5))

viz_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())

for i, ax in enumerate(axes.flat):
    img, label = viz_dataset[i]
    ax.imshow(img.permute(1, 2, 0))
    ax.set_title(CLASS_NAMES[label])
    ax.axis('off')
plt.suptitle('CIFAR-10 Sample Images', fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Part 2: Efficient CNN Architecture (<1M Parameters) (20 points)
# 
# Design a CNN with **less than 1 million parameters** that achieves good accuracy on CIFAR-10.

# %%
class EfficientCNN(nn.Module):
    """
    An efficient CNN for CIFAR-10 with less than 1M parameters.

    Requirements:
        - Total parameters < 1,000,000
        - Must use convolutional layers
        - Must achieve reasonable accuracy (aim for >80%)
    """

    def __init__(self, num_classes=10):
        super(EfficientCNN, self).__init__()

        # TODO: Design your efficient CNN architecture
        self.convolution1=nn.Conv2d(3,32,3,padding=1)
        self.batchnorm1=nn.BatchNorm2d(32)

        self.convolution2=nn.Conv2d(32,64,3,padding=1)
        self.batchnorm2=nn.BatchNorm2d(64)

        self.pool1=nn.MaxPool2d(2)

        self.convolution3=nn.Conv2d(64,128,3,padding=1)
        self.batchnorm3=nn.BatchNorm2d(128)

        self.convolution4=nn.Conv2d(128,128,3,padding=1)
        self.batchnorm4=nn.BatchNorm2d(128)

        self.pool2=nn.MaxPool2d(2)

        self.convolution5=nn.Conv2d(128,128,3,padding=1)
        self.batchnorm5=nn.BatchNorm2d(128)

        self.convolution6=nn.Conv2d(128,128,3,padding=1)
        self.batchnorm6=nn.BatchNorm2d(128)

        self.pool3=nn.MaxPool2d(2)

        self.global_avg_pooling=nn.AdaptiveAvgPool2d((1,1))
        self.dropout=nn.Dropout(0.5)
        self.fcnn1=nn.Linear(128,num_classes)

        self.relu=nn.ReLU()


    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 3, 32, 32)

        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # TODO: Implement forward pass
        convolution1_output=self.convolution1(x)
        batchnorm1_output=self.batchnorm1(convolution1_output)
        relu1_output=self.relu(batchnorm1_output)

        convolution2_output=self.convolution2(relu1_output)
        batchnorm2_output=self.batchnorm2(convolution2_output)
        relu2_output=self.relu(batchnorm2_output)

        pool1_output=self.pool1(relu2_output)

        convolution3_output=self.convolution3(pool1_output)
        batchnorm3_output=self.batchnorm3(convolution3_output)
        relu3_output=self.relu(batchnorm3_output)

        convolution4_output=self.convolution4(relu3_output)
        batchnorm4_output=self.batchnorm4(convolution4_output)
        relu4_output=self.relu(batchnorm4_output)

        pool2_output=self.pool2(relu4_output)

        convolution5_output=self.convolution5(pool2_output)
        batchnorm5_output=self.batchnorm5(convolution5_output)
        relu5_output=self.relu(batchnorm5_output)

        convolution6_output=self.convolution6(relu5_output)
        batchnorm6_output=self.batchnorm6(convolution6_output)
        relu6_output=self.relu(batchnorm6_output)

        pool3_output=self.pool3(relu6_output)

        global_avg_pooling_output=self.global_avg_pooling(pool3_output)
        dropout_output=self.dropout(global_avg_pooling_output)
        flatten_output=dropout_output.view(dropout_output.size(0),-1)
        fcnn1_output=self.fcnn1(flatten_output)

        return fcnn1_output




# %%
def count_parameters(model):
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Verify architecture
model = EfficientCNN(num_classes=NUM_CLASSES).to(device)
print(model)

# Test forward pass
dummy_input = torch.randn(2, 3, 32, 32).to(device)
dummy_output = model(dummy_input)

# Verify constraints
num_params = count_parameters(model)
print(f"\n✓ Input shape: {dummy_input.shape}")
print(f"✓ Output shape: {dummy_output.shape}")
print(f"\nTotal parameters: {num_params:,}")

if num_params < 1_000_000:
    print("✓ Parameter constraint satisfied (<1M)")
else:
    print(f"✗ Too many parameters! Need to reduce by {num_params - 1_000_000:,}")

# %% [markdown]
# ## Part 3: Training (15 points)
# 
# Implement the training and evaluation functions.

# %%
def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train for one epoch.

    Args:
        model: The CNN model
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: cuda or cpu

    Returns:
        avg_loss: Average loss over all batches
        accuracy: Training accuracy (percentage)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(train_loader, desc='Training', leave=False):
        images, labels = images.to(device), labels.to(device)

        # TODO: Implement training step
        # 1. Zero gradients
        optimizer.zero_grad()
        # 2. Forward pass
        predictions=model(images)
        # 3. Compute loss
        loss=criterion(predictions,labels)
        # 4. Backward pass
        loss.backward()
        # 5. Update weights
        optimizer.step()
        # 6. Update running_loss, correct, total
        running_loss=running_loss+loss.item()
        predicted_labels=predictions.argmax(dim=1)
        correct=correct+(predicted_labels==labels).sum().item()
        total=total+labels.size(0)

    return running_loss / len(train_loader), 100. * correct / total


def evaluate(model, test_loader, criterion, device):
    """
    Evaluate on test set.

    Args:
        model: The CNN model
        test_loader: DataLoader for test data
        criterion: Loss function
        device: cuda or cpu

    Returns:
        avg_loss: Average test loss
        accuracy: Test accuracy (percentage)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Evaluating', leave=False):
            images, labels = images.to(device), labels.to(device)

            # TODO: Implement evaluation step
            predictions=model(images)
            loss=criterion(predictions,labels)
            running_loss=running_loss+loss.item()
            predicted_labels=predictions.argmax(dim=1)
            correct=correct+(predicted_labels==labels).sum().item()
            total=total+labels.size(0)


    return running_loss / len(test_loader), 100. * correct / total

# %%
def train_model(model, train_loader, test_loader, num_epochs, learning_rate, device):
    """Full training loop with Adam optimizer."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': []
    }

    for epoch in range(num_epochs):
        start_time = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        epoch_time = time.time() - start_time

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% | "
              f"Time: {epoch_time:.1f}s")

    return history

# %%
# Train the model
print("="*60)
print("Training Efficient CNN")
print("="*60)

model = EfficientCNN(num_classes=NUM_CLASSES).to(device)
history = train_model(
    model, train_loader, test_loader,
    num_epochs=NUM_EPOCHS, learning_rate=LEARNING_RATE, device=device
)

print(f"\nFinal Test Accuracy: {history['test_acc'][-1]:.2f}%")

# %% [markdown]
# ## Part 4: Visualizations (15 points)

# %%
# Plot training curves (provided)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

epochs = range(1, NUM_EPOCHS + 1)

axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
axes[0].plot(epochs, history['test_loss'], 'r-', label='Test', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training & Test Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs, history['train_acc'], 'b-', label='Train', linewidth=2)
axes[1].plot(epochs, history['test_acc'], 'r-', label='Test', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Training & Test Accuracy')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
def get_predictions(model, data_loader, device):
    """Get all predictions and labels from a data loader."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)

# %%
def plot_confusion_matrix(model, data_loader, device, class_names, title='Confusion Matrix'):
    """
    Plot confusion matrix for a model.
    """
    # TODO: Implement confusion matrix visualization
    # 1. Get predictions
    predictions_list=[]
    labels_list=[]

    model.eval()
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)

            predictions_list.extend(preds.cpu().numpy())
            labels_list.extend(labels.numpy())

        predictions_list=np.array(predictions_list)
        labels_list=np.array(labels_list)
    # 2. Compute confusion matrix
    conf_matrix=confusion_matrix(labels_list,predictions_list)
    # 3. Plot using seaborn heatmap
    plt.figure(figsize=(10,8))
    sns.heatmap(conf_matrix, annot=True, fmt='d',cmap='viridis',xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.show()



# %%
# Plot confusion matrix
plt.figure(figsize=(10, 8))
plot_confusion_matrix(model, test_loader, device, CLASS_NAMES)
plt.tight_layout()
plt.show()

# %%
def visualize_predictions(model, dataset, device, class_names, num_samples=10):
    """
    Visualize model predictions on sample images.
    """
    # TODO: Implement prediction visualization
    # Show images with true and predicted labels
    # Color correct predictions green, incorrect red

    model.eval()

    sample_indices=np.random.choice(len(dataset), num_samples, replace=False)

    figure,axes=plt.subplots(2,5,figsize=(15,6))
    axes=axes.flatten()

    mean=np.array([0.4914,0.4822,0.4465])
    std=np.array([0.2023,0.1994,0.2010])

    for axis_index in range(num_samples):
        plot_axis=axes[axis_index]
        sample_index=sample_indices[axis_index]

        image_tensor,true_label=dataset[sample_index]
        input_batch=image_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            logits =model(input_batch)
            predicted_label = torch.argmax(logits,dim=1).item()
        image_for_display=image_tensor.permute(1,2,0).cpu().numpy()
        image_for_display=image_for_display*std+mean
        image_for_display=np.clip(image_for_display,0.0,1.0)
        if predicted_label==true_label:
            t_color='green'
        else:
            t_color='red'
        plot_axis.imshow(image_for_display)
        plot_axis.axis("off")
        plot_axis.set_title(
            f"True:{class_names[true_label]}\nPred:{class_names[predicted_label]}",
            color=t_color
        )

    plt.suptitle("Sample Predictions", fontsize=16)
    plt.tight_layout()
    plt.show()



# %%
# Visualize predictions
visualize_predictions(model, test_dataset, device, CLASS_NAMES)

# %% [markdown]
# ## Part 5: GradCAM Implementation (30 points)
# 
# Implement **Gradient-weighted Class Activation Mapping (GradCAM)** to visualize which regions of an image the CNN focuses on when making predictions.
# 
# **GradCAM Algorithm:**
# 1. Forward pass: Get activations from target layer using a **forward hook**
# 2. Backward pass: Get gradients flowing into target layer using a **backward hook**
# 3. Compute importance weights: Global average pool the gradients
# 4. Compute weighted combination: Sum (weights × activations)
# 5. Apply ReLU: Keep only positive contributions
# 6. Upsample to input size
# 
# **Key Concepts:**
# - Forward hooks capture layer outputs during forward pass
# - Backward hooks capture gradients during backward pass
# - The heatmap shows which spatial regions contribute most to a class prediction

# %%
class GradCAM:
    """
    GradCAM implementation for CNN visualization (provided).

    Gradient-weighted Class Activation Mapping uses the gradients flowing into
    the final convolutional layer to produce a coarse localization map highlighting
    important regions in the image for prediction.

    Usage:
        gradcam = GradCAM(model, target_layer)
        cam, pred_class = gradcam.generate_cam(input_image)
        gradcam.remove_hooks()  # Clean up after use

    Args:
        model: The trained CNN model
        target_layer: The convolutional layer to compute GradCAM for
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

        # Storage for activations and gradients
        self.activations = None
        self.gradients = None

        # Register hooks
        self.forward_hook = None
        self.backward_hook = None
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        def forward_hook_fn(module, input, output):
            self.activations = output.detach()

        def backward_hook_fn(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.forward_hook = self.target_layer.register_forward_hook(forward_hook_fn)
        self.backward_hook = self.target_layer.register_full_backward_hook(backward_hook_fn)

    def remove_hooks(self):
        """Remove registered hooks."""
        if self.forward_hook is not None:
            self.forward_hook.remove()
        if self.backward_hook is not None:
            self.backward_hook.remove()

    def generate_cam(self, input_image, target_class=None):
        """
        Generate GradCAM heatmap for an input image.

        Args:
            input_image: Tensor of shape (1, C, H, W)
            target_class: Class index to compute CAM for (None = predicted class)

        Returns:
            cam: Normalized heatmap of shape (H, W) with values in [0, 1]
            pred_class: Predicted class index
        """
        self.model.eval()
        input_image.requires_grad = True

        # Forward pass (hooks capture activations)
        output = self.model(input_image)

        # Determine target class
        if target_class is None:
            pred_class = output.argmax(dim=1).item()
        else:
            pred_class = target_class

        # Backward pass to get gradients
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, pred_class] = 1.0
        output.backward(gradient=one_hot, retain_graph=False)

        # Compute importance weights (global average pooling of gradients)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)

        # Apply ReLU and normalize
        cam = F.relu(cam)
        cam = cam.squeeze()  # (H, W)

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        # Resize to input image size
        cam = cam.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        cam = F.interpolate(cam, size=input_image.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()  # (H, W)

        return cam, pred_class

# %%
# Test GradCAM implementation
print("Testing GradCAM implementation...")

# Get a test image
test_img, test_label = test_dataset[0]
test_img_batch = test_img.unsqueeze(0).to(device)

# Create GradCAM for the last conv layer (you may need to adjust based on your architecture)
# Find the last convolutional layer in your model
target_layer = None
for name, module in model.named_modules():
    if isinstance(module, nn.Conv2d):
        target_layer = module
        target_layer_name = name

print(f"Using layer: {target_layer_name}")

gradcam = GradCAM(model, target_layer)
cam, pred_class = gradcam.generate_cam(test_img_batch)

print(f"\n✓ CAM shape: {cam.shape}")
print(f"✓ Predicted class: {CLASS_NAMES[pred_class]}")
print(f"✓ True class: {CLASS_NAMES[test_label]}")

gradcam.remove_hooks()

# %% [markdown]
# ## Part 6: GradCAM Visualization (10 points)
# 
# Visualize GradCAM heatmaps overlaid on input images.

# %%
def visualize_gradcam(model, target_layer, image, label, class_names, device):
    """
    Visualize GradCAM for a single image.

    Shows three subplots side-by-side:
    1. Original image (denormalized)
    2. GradCAM heatmap
    3. Overlay of heatmap on original image

    Args:
        model: Trained model
        target_layer: Layer to compute GradCAM for
        image: Normalized input tensor (C, H, W)
        label: True label
        class_names: List of class names
        device: cuda or cpu
    """
    # TODO: Implement GradCAM visualization
    # 1. Create GradCAM object and generate CAM
    model.eval()
    input_image = image.unsqueeze(0).to(device)

    gradcam=GradCAM(model,target_layer)
    cam,predicted_class=gradcam.generate_cam(input_image)

    # 2. Denormalize the image for display
    mean=np.array([0.4914,0.4822 ,0.4465])
    std=np.array([0.2470,0.2435,0.2616])

    denormalized_image=image.permute(1,2,0).cpu().numpy()*std+mean
    denormalized_image=np.clip(denormalized_image,0.0,1.0)

    # Ensure CAM matches image size (in case CAM is lower resolution)
    image_height=denormalized_image.shape[0]
    image_width=denormalized_image.shape[1]
    cam_resized=cv2.resize(cam,(image_width,image_height))
    cam_resized=np.clip(cam_resized,0.0,1.0)

    # 3. Create figure with 3 subplots (1 row, 3 columns)
    figure,axes=plt.subplots(1,3,figsize=(15,5))

    # 4. Subplot 1: Show original image
    axes[0].imshow(denormalized_image)
    axes[0].axis("off")
    axes[0].set_title(f"Original\nTrue:{class_names[label]}")

    # 5. Subplot 2: Show heatmap using plt.imshow with 'jet' colormap
    axes[1].imshow(cam_resized, cmap="jet")
    axes[1].axis("off")
    axes[1].set_title("GradCAM Heatmap")

    # 6. Subplot 3: Show overlay
    cam_uint8=np.uint8(255 * cam_resized)
    heatmap_bgr=cv2.applyColorMap(cam_uint8,cv2.COLORMAP_JET)
    heatmap_rgb=cv2.cvtColor(heatmap_bgr,cv2.COLOR_BGR2RGB)/255.0

    overlay_image=0.5*denormalized_image+0.5*heatmap_rgb
    overlay_image=np.clip(overlay_image,0.0,1.0)

    axes[2].imshow(overlay_image)
    axes[2].axis("off")
    axes[2].set_title(f"Overlay\nPred: {class_names[predicted_class]}")

    plt.tight_layout()
    plt.show()
    # 8. Don't forget to remove hooks!
    gradcam.remove_hooks()




# %%
def visualize_gradcam_multiple_layers(model, image, label, class_names, device):
    """
    Visualize GradCAM across multiple convolutional layers.

    This helps understand what different layers focus on:
    - Early layers: Focus on edges and simple patterns
    - Middle layers: Focus on textures and parts
    - Late layers: Focus on complete objects

    Args:
        model: Trained model
        image: Normalized input tensor (C, H, W)
        label: True label
        class_names: List of class names
        device: cuda or cpu
    """
    # TODO: Implement multi-layer GradCAM visualization
    model.eval()
    # 1. Find all Conv2d layers in the model using model.named_modules()
    convolution_layers = []
    for layer_name, layer_module in model.named_modules():
        layer_type_name = layer_module.__class__.__name__
        if layer_type_name == "Conv2d":
            convolution_layers.append((layer_name, layer_module))

    # Prepare input once
    input_image = image.unsqueeze(0).to(device)

    # Denormalize once for overlay background (CIFAR-10 normalization)
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])
    image_hwc = image.permute(1, 2, 0).cpu().numpy()
    denormalized_image = image_hwc * std + mean
    denormalized_image = np.clip(denormalized_image, 0.0, 1.0)
    image_height = denormalized_image.shape[0]
    image_width = denormalized_image.shape[1]

    # 3. Create a grid of subplots showing GradCAM for each layer
    number_of_layers =len(convolution_layers)
    columns=4
    rows =int(np.ceil(number_of_layers/columns))

    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows))
    if rows == 1:
        axes = np.array(axes).reshape(1, -1)
    axes = axes.flatten()

    for axis_index in range(rows * columns):
        axes[axis_index].axis("off")

    # 2. For each conv layer, create GradCAM object and generate CAM
    predicted_class_for_title = None

    for layer_index in range(number_of_layers):
        layer_name, layer_module = convolution_layers[layer_index]
        plot_axis = axes[layer_index]

        gradcam = GradCAM(model, layer_module)
        cam, predicted_class = gradcam.generate_cam(input_image)

        if predicted_class_for_title is None:
            predicted_class_for_title = predicted_class

        # Resize CAM to match image size
        cam_resized = cv2.resize(cam, (image_width, image_height))
        cam_resized = np.clip(cam_resized, 0.0, 1.0)

        # Convert heatmap to RGB and overlay
        cam_uint8 = np.uint8(255 * cam_resized)
        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB) / 255.0

        overlay_image = 0.5 * denormalized_image + 0.5 * heatmap_rgb
        overlay_image = np.clip(overlay_image, 0.0, 1.0)

        plot_axis.imshow(overlay_image)
        plot_axis.axis("off")

        # 4. Label each subplot with the layer name
        plot_axis.set_title(layer_name, fontsize=9)

        # 5. Remember to remove hooks after each GradCAM generation!
        gradcam.remove_hooks()

    figure.suptitle(
        f"GradCAM Across Convolutional Layers\nTrue: {class_names[label]} | Pred: {class_names[predicted_class]}")
    plt.tight_layout()
    plt.show()



# %%
# Visualize GradCAM for sample images
print("GradCAM Visualizations")
print("="*50)

# Get unnormalized dataset for visualization
viz_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True,
    transform=transforms.ToTensor()
)

# Visualize for 5 random images
np.random.seed(42)
sample_indices = np.random.choice(len(test_dataset), 5, replace=False)

for idx in sample_indices:
    image, label = test_dataset[idx]
    print(f"\nImage {idx}: True label = {CLASS_NAMES[label]}")
    visualize_gradcam(model, target_layer, image, label, CLASS_NAMES, device)

# %%
# Visualize GradCAM across different layers
print("\nGradCAM Across Different Layers")
print("="*50)

image, label = test_dataset[0]
visualize_gradcam_multiple_layers(model, image, label, CLASS_NAMES, device)

# %% [markdown]
# ## Part 7: Analysis Questions (10 points)

# %%
# Summary (provided)
print("="*60)
print("MODEL SUMMARY")
print("="*60)
print(f"Total Parameters: {count_parameters(model):,}")
print(f"Final Test Accuracy: {history['test_acc'][-1]:.2f}%")
print(f"Best Test Accuracy: {max(history['test_acc']):.2f}%")

# %% [markdown]
# ### 📝 Analysis Questions
# 
# **Question 1:** Describe the architecture choices you made to keep parameters under 1M. What trade-offs did you consider?
# 
# **Question 2:** How do forward and backward hooks work in PyTorch? Why are they essential for GradCAM?
# 
# **Question 3:** Looking at the GradCAM visualizations across different layers, what patterns do you observe? How does the attention change from early to late layers?
# 
# **Question 4:** For which types of images does GradCAM produce meaningful attention maps? Are there cases where it fails?
# 
# **Your Answers:**

# %% [markdown]
# *[Double-click to edit this cell and write your answers here]*
# 
# **Answer 1:**
# In my implenmtation , i kept total number of params under 1M by limiting channel widths, reducing spatial dimensions early on, and I also avoided param heavy fully connected layers.The network increases channels gradually but the Maxpooling is used to quickly reduce the feature map size, which will allow deeper layers to operate on smaller spatial resolutions with fewer params. Instead of flattening the final feature maps and using large dense layers, i used global avg pooling, which will collapse each feature map to a single value and adds almost no params, followed by a light weight linear classification layer. A key tradeoff in this design was of the model capacity and efficiency. Like , flattening a 128x4x4 feature map and connecting it to a 512-unit fully connected layer would alone require around 128x4x4x512 = approx. 1M params, which could improve accuracy by preserving fine grained spatial info but would violate the param constraint. By replacing global avg pooling and limiting channel sizes, the model sacrifices a bit of representational power and a small amount of accuracy , but gains significantly in terms of param efficiency , fast training and inference.
# 
# 
# **Answer 2:**
# so in pytorch, forward and backward hooks are functions that can be attached to a module to autmatically capture info during the fwd and back passes without modifying the model's architecture. A forward hook runs when a layer performs its fwd and is commonly used to store the layer's output activations, while a backward hook runs during backprop and captures the gradients of loss wrt to that layer's output. Theyre essential for gradcam because the method requires both the feature maps produced by a target conv layer and the gradients of the target class score wrt to those feature maps. gradcam computes importance weights by globally avging these gradients and then combines them with the stored activations to generate a class-discriminative heatmap.without hooks, accesing intermediate activations and their gradients would require rewriting the modesl, while hooks allow gradcam to be implemented cleanly.
# 
# **Answer 3:**
# From the visualization,a very clear progression in attention can be observed from early to late conv layers. in early layers, conv1 and conv2, the activation maps are noisy and spread across the image, highkighting low-level features like edges, textures and simple color contrasts rather than any specific object part.Moving to the middle layers, conv3 and conv4, the attention becomes more structured and concentrate on meaningful regions of the object, like the outline of the cat's head and body, showing that the network is learning mid-level features like shapes. in the deeper layers, conv5 and conv6, the heatmaps are much more focused and localised strongly activating over the main body of the cat while supressing background regions, showing deeper layers capture high-lvl class discriminative info, shifting the model's attention from generic visual patters to most informative regions for the final predictions.
# 
# 
# **Answer 4:**
# gradcam produce the most meaningful attention maps for images where there's a single,dominant well-localised object with clear visualisations, like the bird,automobile,ship examples. The heatmap strongly concentrates on the main object, like the bird's body, the central part of the car , the dog's face etc, indicating that the model focuses on semantically relevant regions driving to correct predictions.the overlays show good allignment bw high-activation regions and objexts of interest , which means the network has learned discriminative features of these classes. But, gradcam can fail or become less informative on images with background clutter , or multiple objects or strong contextual bias. like the true label is dog but the model predicts horse, and the GradCAM heatmap mainly highlights the upper arc region (around the head/ears area) rather than clearly focusing on dog-specific facial details, showing that the model is relying on a shape/texture cue that is also common in horses. it can also struggles with low resolution images like cifar-10, where fine grained details are lost, leading to diffuse or ambiguous heatmaps , the attention map may show a broad region or irrelevant background instead of the precise object part revealing model's limitations
# 

# %% [markdown]
# 


