# %% [markdown]
# # Part 3: PCA Meets CNNs — Analyzing and Initializing Deep Representations
# 
# ## CS 437: Deep Learning — Spring 2026
# 
# ---
# 
# ### 🎯 Assignment Overview
# 
# In this assignment, you will explore the fascinating intersection of **Principal Component Analysis (PCA)** and **Convolutional Neural Networks (CNNs)**. You will:
# 
# 1. **Build** a CNN from scratch with hooks to extract intermediate representations
# 2. **Analyze** CNN latent spaces using PCA visualization
# 3. **Initialize** CNN filters using PCA eigenvectors ("eigenfilters")
# 4. **Ablate** the effect of PCA component budget on classification performance
# 
# **Dataset**: Fashion-MNIST (70,000 grayscale 28×28 images, 10 classes)
# 
# **Estimated Time**: ~3.5 hours
# 
# ---
# 
# ### 📋 Grading Rubric
# 
# | Section | Points | Description |
# |---------|--------|-------------|
# | Part 2: CNN Implementation | 15 | Correct architecture with activation hooks |
# | Part 3: Training Infrastructure | 10 | Correct training and evaluation functions |
# | Part 5: PCA Latent Analysis | 20 | Extract activations, apply PCA, visualize |
# | Part 6: PCA Filter Initialization | 20 | Compute PCA filters and initialize CNN |
# | Part 7: Ablation Experiment | 20 | PCA on inputs, train models, analyze results |
# | Part 8: Critical Analysis | 15 | Written analysis (see questions) |
# | **Total** | **100** | |
# 
# ---
# 
# ### ⚠️ Instructions
# 
# - Complete all cells marked with `# TODO`
# - Do NOT modify the hyperparameters or random seeds
# - Run all cells in order — some depend on previous outputs
# - Write your analysis in the designated markdown cells
# - Submit the completed `.ipynb` file with all outputs

# %% [markdown]
# ## Part 0: Environment Setup & Imports

# %%
# Core imports (provided - do not modify)
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as transforms

# Analysis and visualization
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
import time
import copy

# Set seeds for reproducibility (DO NOT MODIFY)
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# %%
# Configuration (provided - do not modify)
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Hyperparameters (fixed for fair comparison - DO NOT MODIFY)
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10
NUM_CLASSES = 10

# %% [markdown]
# ## Part 1: Data Loading & Exploration

# %%
# Data loading (provided - do not modify)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))  # Fashion-MNIST statistics
])

train_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")
print(f"Image shape: {train_dataset[0][0].shape}")

# %%
# Visualize sample images (provided - do not modify)
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    img, label = train_dataset[i]
    ax.imshow(img.squeeze(), cmap='gray')
    ax.set_title(CLASS_NAMES[label])
    ax.axis('off')
plt.suptitle('Fashion-MNIST Sample Images', fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Part 2: CNN Architecture with Feature Extraction Hooks (15 points)
# 
# Build a CNN with **forward hooks** to capture intermediate layer activations. This allows us to analyze what the network learns at each stage.
# 
# **Architecture Specification:**
# ```
# Conv1 (1->32, kernel=3, padding=1) -> ReLU -> MaxPool(2)
# Conv2 (32->64, kernel=3, padding=1) -> ReLU -> MaxPool(2)
# Conv3 (64->128, kernel=3, padding=1) -> ReLU -> MaxPool(2)
# Flatten -> FC1 (128*3*3 -> 256) -> ReLU -> FC2 (256 -> 10)
# ```
# 
# **Hints:**
# - After each MaxPool(2), the spatial dimension is halved: 28 → 14 → 7 → 3
# - Use `nn.Conv2d`, `nn.MaxPool2d`, `nn.Linear`
# - The hook function signature is `hook(module, input, output)`

# %%
class CNN(nn.Module):
    """
    A simple CNN for Fashion-MNIST classification.
    Architecture:
        Conv1 (1->32) -> ReLU -> MaxPool
        Conv2 (32->64) -> ReLU -> MaxPool
        Conv3 (64->128) -> ReLU -> MaxPool
        Flatten -> FC1 (128*3*3 -> 256) -> ReLU -> FC2 (256 -> 10)
    """

    def __init__(self, num_classes=10):
        super(CNN, self).__init__()

        # TODO: Define convolutional layers
        # self.conv1 = ...
        # self.conv2 = ...
        # self.conv3 = ...
        self.conv1=nn.Conv2d(1,32,3,padding=1)
        self.conv2=nn.Conv2d(32,64,3,padding=1)
        self.conv3=nn.Conv2d(64,128,3,padding=1)

        # TODO: Define pooling layer
        # self.pool = ...
        self.pool=nn.MaxPool2d(2,stride=2)

        # TODO: Define fully connected layers
        # Hint: After 3 pooling operations: 28 -> 14 -> 7 -> 3
        # self.fc1 = ...
        # self.fc2 = ...
        self.fc1=nn.Linear(128*3*3,256)
        self.fc2=nn.Linear(256,num_classes)

        # Storage for intermediate activations (provided)
        self.activations={}

    def forward(self, x):
        # TODO: Implement forward pass
        # Hint: Use x.view(x.size(0), -1) to flatten
        conv1_output=self.conv1(x)
        conv1_relu=F.relu(conv1_output)
        conv1_pooling=self.pool(conv1_relu)

        conv2_output=self.conv2(conv1_pooling)
        conv2_relu=F.relu(conv2_output)
        conv2_pooling=self.pool(conv2_relu)

        conv3_output=self.conv3(conv2_pooling)
        conv3_relu=F.relu(conv3_output)
        conv3_pooling=self.pool(conv3_relu)

        flattened=conv3_pooling.view(conv3_pooling.size(0),-1)

        fc1_output=self.fc1(flattened)
        fc1_relu=F.relu(fc1_output)

        fc2_output=self.fc2(fc1_relu)

        return fc2_output

    def register_activation_hooks(self):
        """
        Register forward hooks to capture activations at each layer.
        Returns list of hook handles for later removal.
        """
        hooks = []

        def get_activation(name):
            def hook(module, input, output):
                self.activations[name] = output.detach()
            return hook

        # TODO: Register hooks for conv1, conv2, conv3, fc1
        # Example: hooks.append(self.conv1.register_forward_hook(get_activation('conv1')))
        conv1_hook=self.conv1.register_forward_hook(get_activation('conv1'))
        hooks.append(conv1_hook)
        conv2_hook=self.conv2.register_forward_hook(get_activation('conv2'))
        hooks.append(conv2_hook)
        conv3_hook=self.conv3.register_forward_hook(get_activation('conv3'))
        hooks.append(conv3_hook)
        fc1_hook=self.fc1.register_forward_hook(get_activation('fc1'))
        hooks.append(fc1_hook)


        return hooks

    def clear_activations(self):
        """Clear stored activations to free memory."""
        self.activations = {}

# %%
# Verify model architecture (run after completing CNN class)
model = CNN(num_classes=NUM_CLASSES).to(device)
print(model)

# Test forward pass
dummy_input = torch.randn(2, 1, 28, 28).to(device)
dummy_output = model(dummy_input)

# Validation assertions
assert dummy_output.shape == (2, 10), f"Expected output shape (2, 10), got {dummy_output.shape}"
print(f"\n✓ Input shape: {dummy_input.shape}")
print(f"✓ Output shape: {dummy_output.shape}")
print("✓ Model architecture verified!")

# %% [markdown]
# ## Part 3: Training Infrastructure (10 points)
# 
# Implement reusable training and evaluation functions.
# 
# **Hints:**
# - Use `model.train()` and `model.eval()` to set training mode
# - Use `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()` for training
# - Use `torch.no_grad()` context for evaluation
# - Compute accuracy as: `100 * correct / total`

# %%
def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Train for one epoch.

    Args:
        model: The CNN model
        train_loader: DataLoader for training data
        criterion: Loss function (CrossEntropyLoss)
        optimizer: Optimizer (Adam)
        device: cuda or cpu

    Returns:
        avg_loss: Average loss over all batches
        accuracy: Training accuracy (percentage)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # TODO: Implement training step
        # 1. Zero gradients
        # 2. Forward pass
        # 3. Compute loss
        # 4. Backward pass
        # 5. Update weights

        # TODO: Update running_loss, correct, total
        # Hint: Use outputs.max(1) to get predictions

        optimizer.zero_grad()
        outputs=model(images)
        loss=criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        running_loss=running_loss+loss.item()
        _, predictions=outputs.max(1)
        total=total+labels.size(0)
        correct=correct+(predictions==labels).sum().item()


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
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # TODO: Implement evaluation step
            # 1. Forward pass
            # 2. Compute loss
            # 3. Update running_loss, correct, total
            outputs=model(images)
            loss=criterion(outputs,labels)
            running_loss=running_loss+loss.item()
            _, predictions=outputs.max(1)
            total=total+labels.size(0)
            correct=correct+(predictions==labels).sum().item()

    return running_loss / len(test_loader), 100. * correct / total

# %%
def train_model(model, train_loader, test_loader, num_epochs, learning_rate, device, verbose=True):
    """
    Full training loop with loss/accuracy tracking.
    Returns training history dictionary.

    (Provided - do not modify)
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': [],
        'epoch_times': []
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
        history['epoch_times'].append(epoch_time)

        if verbose:
            print(f"Epoch [{epoch+1}/{num_epochs}] "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}% | "
                  f"Time: {epoch_time:.1f}s")

    return history

# %% [markdown]
# ## Part 4: Train Baseline CNN (Gold Standard)
# 
# First, we train a baseline CNN with **random initialization** to establish our "Gold Standard" performance.

# %%
# Train baseline model (provided - do not modify)
print("="*60)
print("Training Baseline CNN (Random Initialization)")
print("="*60)

baseline_model = CNN(num_classes=NUM_CLASSES).to(device)
baseline_start = time.time()
baseline_history = train_model(
    baseline_model, train_loader, test_loader,
    num_epochs=NUM_EPOCHS, learning_rate=LEARNING_RATE, device=device
)
baseline_total_time = time.time() - baseline_start

print(f"\nTotal training time: {baseline_total_time:.1f}s")
print(f"Final Test Accuracy: {baseline_history['test_acc'][-1]:.2f}%")

# %% [markdown]
# ## Part 5: PCA Analysis of CNN Latent Spaces (20 points)
# 
# Now we analyze **what the CNN has learned** by extracting activations from each layer and applying PCA to visualize the representation structure.
# 
# **Tasks:**
# 1. Implement `extract_activations()` to get layer outputs using hooks
# 2. Implement `visualize_pca_latent_space()` to create PCA visualizations
# 
# **Hints:**
# - For conv layers with shape (B, C, H, W), use global average pooling: `act.mean(dim=(2, 3))`
# - Use `StandardScaler` before PCA
# - Plot 2D scatter colored by class labels

# %%
def extract_activations(model, data_loader, device, num_samples=2000):
    """
    Extract activations from all hooked layers for a subset of data.

    Args:
        model: Trained CNN with activation hooks
        data_loader: DataLoader to extract activations from
        device: cuda or cpu
        num_samples: Maximum number of samples to process

    Returns:
        all_activations: dict of {layer_name: numpy array of shape (num_samples, features)}
        all_labels: numpy array of labels
    """
    model.eval()
    hooks = model.register_activation_hooks()

    all_activations = {name: [] for name in ['conv1', 'conv2', 'conv3', 'fc1']}
    all_labels = []
    samples_collected = 0

    with torch.no_grad():
        for images, labels in data_loader:
            if samples_collected >= num_samples:
                break

            # TODO: Move images to device and run forward pass
            # The forward pass will trigger the hooks and populate model.activations
            images=images.to(device)
            outputs=model(images)

            for name in all_activations.keys():
                # TODO: Get activation from model.activations[name]
                # For conv layers (4D tensor), apply global average pooling
                # Hint: if len(act.shape) == 4: act = act.mean(dim=(2, 3))
                activation=model.activations[name]
                if len(activation.shape)==4:
                    pooled_activation=activation.mean(dim=(2,3))
                else:
                    pooled_activation=activation

                all_activations[name].append(pooled_activation.cpu())


            # TODO: Append labels and update samples_collected
            all_labels.append(labels.cpu())
            samples_collected=samples_collected+labels.size(0)
            model.clear_activations()

    # Remove hooks
    for hook in hooks:
        hook.remove()

    # TODO: Concatenate all batches and convert to numpy
    # Slice to exactly num_samples
    for name in all_activations.keys():
      concatenated_activations=torch.cat(all_activations[name],dim=0)
      concatenated_activations=concatenated_activations.cpu()
      concatenated_activations=concatenated_activations.numpy()
      all_activations[name]=concatenated_activations[:num_samples]

    concatenated_labels=torch.cat(all_labels,dim=0)
    concatenated_labels=concatenated_labels.cpu()
    concatenated_labels=concatenated_labels.numpy()
    all_labels=concatenated_labels[:num_samples]

    return all_activations, all_labels

# %%
# Extract activations from trained baseline model
print("Extracting activations from trained CNN...")
activations, labels = extract_activations(baseline_model, test_loader, device, num_samples=2000)

# Validation
print("\nActivation shapes per layer:")
for name, act in activations.items():
    print(f"  {name}: {act.shape}")
    assert len(act) == 2000, f"Expected 2000 samples, got {len(act)}"

print("\n✓ Activation extraction verified!")

# %%
def visualize_pca_latent_space(activations, labels, layer_name, class_names):
    """
    Apply PCA to layer activations and create 2D visualization.

    Args:
        activations: numpy array of shape (num_samples, features)
        labels: numpy array of class labels
        layer_name: Name of the layer (for plot title)
        class_names: List of class names for legend

    Returns:
        pca: Fitted PCA object
        n_components_95: Number of components for 95% variance
    """
    # TODO: Step 1 - Standardize features using StandardScaler
    scaler=StandardScaler()
    standardized_activations=scaler.fit_transform(activations)

    # TODO: Step 2 - Apply PCA with n_components = min(50, num_features)
    num_of_features=standardized_activations.shape[1]
    pca=PCA(n_components=min(50, num_of_features))
    pca_components=pca.fit_transform(standardized_activations)


    # Create visualization (provided structure)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # TODO: Left plot - 2D scatter of PC1 vs PC2, colored by labels
    # Add labels and title with explained variance percentages
    num_classes=len(class_names)
    color_values=np.linspace(0,1,num_classes)
    colors=plt.cm.tab10(color_values)

    for class_index in range(num_classes):

        class_name=class_names[class_index]
        class_color=colors[class_index]
        class_mask=(labels==class_index)

        axes[0].scatter(pca_components[class_mask,0],pca_components[class_mask,1],s=10,alpha=0.6,color=class_color,label=class_name)

    pc1_variance=pca.explained_variance_ratio_[0]*100
    pc2_variance=pca.explained_variance_ratio_[1]*100

    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].set_title(f"{layer_name}:PC1{pc1_variance:}%,PC2{pc2_variance:}%")
    axes[0].legend(fontsize=8, ncol=2)



    # TODO: Right plot - Cumulative explained variance
    # Add 95% threshold line
    cum_var=np.cumsum(pca.explained_variance_ratio_)
    axes[1].plot(range(1, len(cum_var) + 1), cum_var, 'b-')
    axes[1].axhline(0.95, color='r', linestyle='--', label='95% variance')
    axes[1].set_xlabel('Number of Components')
    axes[1].set_ylabel('Cumulative Explained Variance')
    axes[1].set_title(f"{layer_name}: Cumulative Explained Variance")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)



    # TODO: Find number of components for 95% variance
    n_components_95=0
    for index,var in enumerate(cum_var):
        if var>=0.95:
            n_components_95=index+1
            break

    plt.tight_layout()
    plt.show()

    return pca, n_components_95

# %%
# Visualize PCA for each layer
intrinsic_dims = {}

for layer_name in ['conv1', 'conv2', 'conv3', 'fc1']:
    print(f"\n{'='*50}")
    print(f"Analyzing Layer: {layer_name}")
    print(f"{'='*50}")

    pca, n_components = visualize_pca_latent_space(
        activations[layer_name], labels, layer_name, CLASS_NAMES
    )
    intrinsic_dims[layer_name] = n_components
    print(f"Components needed for 95% variance: {n_components}")

# %%
# Summary: Intrinsic dimensionality across layers (provided)
print("\n" + "="*50)
print("INTRINSIC DIMENSIONALITY SUMMARY")
print("="*50)

layers = list(intrinsic_dims.keys())
dims = list(intrinsic_dims.values())

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(layers, dims, color=['#3498db', '#2ecc71', '#e74c3c', '#9b59b6'])
ax.set_xlabel('Layer')
ax.set_ylabel('Components for 95% Variance')
ax.set_title('Intrinsic Dimensionality Across CNN Layers')

# Add value labels on bars
for bar, dim in zip(bars, dims):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            str(dim), ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.show()

# %% [markdown]
# ### 📝 Analysis Question 5.1 (5 points)
# 
# Based on the intrinsic dimensionality analysis:
# 
# 1. How does the intrinsic dimensionality change as we go deeper in the network?
# 2. What does this suggest about how the CNN processes information?
# 3. Which layer has the most class-separable representations (based on the PCA scatter plots)?
# 
# **Your Answer:** (Write 3-5 sentences)

# %% [markdown]
# *[Double-click to edit this cell and write your answer here]*
# 1. The instrinsic dimensionality increase as we move deeper into the netwokr. In early convolutional layers,conv1 requires only about 2 components and conv2 and conv3 require around 4 components to explain 95% of the variance, indicating highly redundant representations.But in the fully connected fc1 layer,the intrinsic dimensionality increases rapidly to 42 components. This shows a clear progression from low to high dim representations as depth increases
# 
# 2. The trend means that the CNN initally compresses input info into low-dimensional representations that capture basic visual patters like edges and texture.As information flows deeper,the network gradually builds more complex and distinct feature combinations.The large increase in intrinsic dim at the fully connected layer indicates an expansion of the feature space to encode abstract, class relevatn information. Overall CNN transforms simple,redundant features into richer representations which are better for classification.
# 
# 3. Based on those scatterplots,fc1 layer exhibits the most class-separable representations.In fc1, different classes form more distinct and compact clusters compared to the convolutional layers. In contrast, the conv1,conv2,conv3 layers show significant overlap bw classes , indicatiing weaker discriminative power.This confirms deeper layers specially the fully connected ones, are responsible for producing separations that best separate different classes.
# 
# 
# 
# 

# %% [markdown]
# ## Part 6: PCA-Initialized Convolutional Filters (20 points)
# 
# Now we explore whether we can use **PCA eigenvectors** to initialize the first convolutional layer. The idea is that PCA captures the principal directions of variation in image patches, which might provide a better starting point than random initialization.
# 
# **Tasks:**
# 1. Implement `extract_patches()` to extract image patches
# 2. Implement `compute_pca_filters()` to compute PCA eigenvectors as filters
# 3. Implement `create_pca_initialized_model()` to initialize CNN with PCA filters
# 
# **Key Insight:**
# - Our conv1 uses 3×3 kernels and needs 32 filters
# - But 3×3 patches only have 9 features, so we can only get 9 PCA components
# - Solution: Extract larger 7×7 patches (49 features ≥ 32), then crop to central 3×3

# %%
def extract_patches(images, patch_size=3, stride=1, max_patches=50000):
    """
    Extract patches from images for PCA analysis.

    Args:
        images: Tensor of shape (N, 1, H, W)
        patch_size: Size of square patches to extract
        stride: Stride between patches
        max_patches: Maximum number of patches to return

    Returns:
        patches: Array of shape (num_patches, patch_size * patch_size)
    """
    patches = []

    for img in images:
        img = img.squeeze().numpy()  # (H, W)
        h, w = img.shape

        # TODO: Extract patches using nested loops
        # slide patch window vertically
        top_positions=range(0,h-patch_size+1,stride)

    for top in top_positions:
        left_positions=range(0,w-patch_size+1,stride)

        for left in left_positions:
            patch_region=img[top:top+patch_size,left:left+patch_size]
            patch_vector=patch_region.reshape(-1)
            patches.append(patch_vector)
            if len(patches)>=max_patches:
                patches_array=np.array(patches)
                return patches_array

    return np.array(patches)

# %%
# Extract patches from training images (unnormalized for PCA)
print("Extracting image patches for PCA...")

# Load raw images without normalization
raw_transform = transforms.ToTensor()
raw_train_dataset = torchvision.datasets.FashionMNIST(
    root='./data', train=True, download=True, transform=raw_transform
)

# Get subset of images
num_images_for_pca = 5000
raw_images = torch.stack([raw_train_dataset[i][0] for i in range(num_images_for_pca)])

# Extract 7x7 patches to get enough features for 32+ PCA components
PATCH_SIZE_FOR_PCA = 7

patches = extract_patches(raw_images, patch_size=PATCH_SIZE_FOR_PCA, stride=3, max_patches=100000)

# Validation
assert patches.shape[1] == 49, f"Expected patch size 49 (7x7), got {patches.shape[1]}"
print(f"Extracted {len(patches)} patches of shape {patches[0].shape} ({PATCH_SIZE_FOR_PCA}x{PATCH_SIZE_FOR_PCA})")

# %%
def compute_pca_filters(patches, num_filters=32, output_kernel_size=3):
    """
    Compute PCA eigenvectors from patches to use as convolutional filters.

    Since conv1 uses 3x3 kernels but we need 32 filters, we extract larger patches
    (7x7=49 features) to get enough PCA components, then crop to the central 3x3.

    Args:
        patches: Array of shape (num_patches, patch_dim) where patch_dim >= num_filters
        num_filters: Number of eigenvectors/filters to compute
        output_kernel_size: Size of the output conv kernel (default 3 for 3x3)

    Returns:
        filters: Tensor of shape (num_filters, 1, output_kernel_size, output_kernel_size)
        pca: Fitted PCA object
    """
    patch_dim = patches.shape[1]
    max_components = min(num_filters, patch_dim, len(patches))

    # TODO: Step 1 - Center the patches (subtract mean)
    patch_mean=patches.mean(axis=0, keepdims=True)
    centered_patches=patches-patch_mean
    # TODO: Step 2 - Fit PCA with max_components
    pca=PCA(n_components=max_components)
    pca.fit(centered_patches)
    # TODO: Step 3 - Get eigenvectors (principal components)
    # extract principal component directions (eigenvectors)
    pca_components=pca.components_
    eigenvectors=pca_components
    # TODO: Step 4 - Reshape to full patch size
    patch_side=int(np.sqrt(patch_dim))
    full_size_filters=eigenvectors.reshape(max_components,patch_side,patch_side)
    # TODO: Step 5 - Crop to central output_kernel_size x output_kernel_size region
    center_offset=(patch_side-output_kernel_size)//2
    start_index=center_offset
    end_index=center_offset+output_kernel_size
    cropped_filters=full_size_filters[:,start_index:end_index,start_index:end_index]
    # TODO: Step 6 - Reshape to conv filter format: (num_filters, 1, H, W)
    selected_filters=cropped_filters[:num_filters]
    filters=selected_filters[:,np.newaxis,:,:]
    # TODO: Step 7 - Normalize filters to Kaiming scale
    fan_in=output_kernel_size*output_kernel_size
    kaiming_std=np.sqrt(2.0/fan_in)
    num_filters=filters.shape[0]
    filters_flattened=filters.reshape(num_filters,-1)
    filter_standard_deviations=filters_flattened.std(axis=1,keepdims=True)
    filter_standard_deviations=filter_standard_deviations+1e-8
    filters_scaled=(filters_flattened/filter_standard_deviations)*kaiming_std
    filters_normalized=filters_scaled.reshape(num_filters,1,output_kernel_size,output_kernel_size)
    # TODO: Step 8 - Convert to torch tensor
    filters=torch.tensor(filters_normalized,dtype=torch.float32)


    return filters, pca

# %%
# Compute PCA filters
print("Computing PCA eigenvectors as filters...")
pca_filters, patch_pca = compute_pca_filters(patches, num_filters=32)

# Validation
assert pca_filters.shape == (32, 1, 3, 3), f"Expected shape (32, 1, 3, 3), got {pca_filters.shape}"
print(f"✓ PCA filters shape: {pca_filters.shape}")
print(f"✓ Explained variance by 32 components: {patch_pca.explained_variance_ratio_.sum()*100:.1f}%")

# %%
# Visualize PCA filters vs random filters (provided)
fig, axes = plt.subplots(2, 16, figsize=(16, 2.5))

# Row 1: PCA filters (first 16)
for i, ax in enumerate(axes[0]):
    filt = pca_filters[i, 0].cpu().numpy()
    vmax = np.abs(filt).max()
    ax.imshow(filt, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax.axis('off')
    if i == 0:
        ax.set_ylabel('PCA', fontsize=10)

# Row 2: Random filters (from a fresh model)
random_model = CNN()
random_filters = random_model.conv1.weight.data
for i, ax in enumerate(axes[1]):
    filt = random_filters[i, 0].cpu().numpy()
    vmax = np.abs(filt).max()
    ax.imshow(filt, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax.axis('off')
    if i == 0:
        ax.set_ylabel('Random', fontsize=10)

axes[0, 8].set_title('PCA Filters (Top) vs Random Init (Bottom)', fontsize=12)
plt.tight_layout()
plt.show()

print("\nObservation: PCA filters often capture edge detectors and gradient patterns,")
print("while random filters are unstructured noise.")

# %%
def create_pca_initialized_model(pca_filters, num_classes=10):
    """
    Create a CNN with the first conv layer initialized using PCA filters.

    Args:
        pca_filters: Tensor of shape (32, 1, 3, 3)
        num_classes: Number of output classes

    Returns:
        model: CNN with PCA-initialized conv1
    """
    model = CNN(num_classes=num_classes)

    # TODO: Initialize conv1 with PCA filters
    # Use torch.no_grad() context and model.conv1.weight.copy_()
    # Also zero out the bias: model.conv1.bias.zero_()
    with torch.no_grad():
        model.conv1.weight.copy_(pca_filters)
        model.conv1.bias.zero_()

    return model

# %%
# Train PCA-initialized model
print("="*60)
print("Training PCA-Initialized CNN")
print("="*60)

pca_model = create_pca_initialized_model(pca_filters, num_classes=NUM_CLASSES).to(device)
pca_start = time.time()
pca_history = train_model(
    pca_model, train_loader, test_loader,
    num_epochs=NUM_EPOCHS, learning_rate=LEARNING_RATE, device=device
)
pca_total_time = time.time() - pca_start

print(f"\nTotal training time: {pca_total_time:.1f}s")
print(f"Final Test Accuracy: {pca_history['test_acc'][-1]:.2f}%")

# %%
# Compare training curves: Random Init vs PCA Init (provided)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

epochs = range(1, NUM_EPOCHS + 1)

# Loss comparison
axes[0].plot(epochs, baseline_history['train_loss'], 'b-', label='Random Init (Train)', linewidth=2)
axes[0].plot(epochs, baseline_history['test_loss'], 'b--', label='Random Init (Test)', linewidth=2)
axes[0].plot(epochs, pca_history['train_loss'], 'r-', label='PCA Init (Train)', linewidth=2)
axes[0].plot(epochs, pca_history['test_loss'], 'r--', label='PCA Init (Test)', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training & Test Loss Comparison')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Accuracy comparison
axes[1].plot(epochs, baseline_history['train_acc'], 'b-', label='Random Init (Train)', linewidth=2)
axes[1].plot(epochs, baseline_history['test_acc'], 'b--', label='Random Init (Test)', linewidth=2)
axes[1].plot(epochs, pca_history['train_acc'], 'r-', label='PCA Init (Train)', linewidth=2)
axes[1].plot(epochs, pca_history['test_acc'], 'r--', label='PCA Init (Test)', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Training & Test Accuracy Comparison')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Summary statistics
print("\n" + "="*60)
print("INITIALIZATION COMPARISON SUMMARY")
print("="*60)
print(f"{'Metric':<30} {'Random Init':<15} {'PCA Init':<15}")
print("-"*60)
print(f"{'Final Test Accuracy (%)':<30} {baseline_history['test_acc'][-1]:<15.2f} {pca_history['test_acc'][-1]:<15.2f}")
print(f"{'Epoch 1 Test Accuracy (%)':<30} {baseline_history['test_acc'][0]:<15.2f} {pca_history['test_acc'][0]:<15.2f}")
print(f"{'Total Training Time (s)':<30} {baseline_total_time:<15.1f} {pca_total_time:<15.1f}")

# %% [markdown]
# ### 📝 Analysis Question 6.1 (5 points)
# 
# Based on the PCA initialization experiment:
# 
# 1. Does PCA initialization help in the **early epochs**? By how much?
# 2. Does PCA initialization improve **final accuracy**? Why or why not?
# 3. When would PCA initialization be most valuable in practice?
# 
# **Your Answer:** (Write 3-5 sentences)

# %% [markdown]
# *[Double-click to edit this cell and write your answer here]*
# 
# 1. Yes PCA initialization provides a small but noticeable benefit in the early epochs.After the first training epoch,the PCA-initialized model achieves a test accuracy of 87.97%,compared to 87.24% for random initialization,giving an improvement of roughly 0.7%.it suggests that PCA provides a slightly better starting point by capturing dominant low-level structure in the data.But,this advantage is short-lived and diminishes within a few epochs as training progresses.
# 
# 2. PCA initialization does not improve the final test accuracy in this experiment.The randomly initialized model achieves a slightly higher final accuracy of 91.83%,while the PCA-initialized model reaches 91.64%.This happens because PCA is an unsupervised,variance-based method and does not optimize for class discrimination.With sufficient data and training time,backprop from random initialization learns more task-specific and discriminative features than PCA initialization
# 
# 3. PCA initialization is most valuable when training data is limited or when only a small number of training epochs are possible.In these cases,a better initial representation can improve early performance and stabilize training.It can also be useful when computational budgets are tight and fast convergence is more important than peak accuracy.Also,PCA initialization may help when early layers are frozen or only partially trained,preventing the network from fully adapting its weights through backpropagation.
# 
# 
# 
# 
# 

# %% [markdown]
# ## Part 7: Ablation Lab — PCA Component Budget (20 points)
# 
# The core ablation experiment: **How many PCA components are needed in the input before CNN performance saturates?**
# 
# We will:
# 1. Apply PCA to the flattened input images
# 2. Reconstruct images using k = {10, 50, 100, 200, 500, 784} components
# 3. Train a CNN on each reconstructed dataset
# 4. Analyze accuracy vs. retained variance

# %%
def apply_pca_to_images(train_images, test_images, n_components):
    """
    Apply PCA dimensionality reduction to images.

    Args:
        train_images: Array of shape (N_train, 784) - flattened images
        test_images: Array of shape (N_test, 784) - flattened images
        n_components: Number of PCA components to keep

    Returns:
        train_reconstructed: Reconstructed training images (N_train, 784)
        test_reconstructed: Reconstructed test images (N_test, 784)
        explained_var: Total explained variance ratio
    """
    # TODO: Step 1 - Create PCA object with n_components
    pca=PCA(n_components=n_components)
    # TODO: Step 2 - Fit on training data and transform both sets
    tr_reduced=pca.fit_transform(train_images)
    te_reduced=pca.transform(test_images)
    # TODO: Step 3 - Reconstruct images using inverse_transform
    tr_reconstructed=pca.inverse_transform(tr_reduced)
    te_reconstructed=pca.inverse_transform(te_reduced)
    # TODO: Step 4 - Get total explained variance
    explained_var=pca.explained_variance_ratio_.sum()

    return tr_reconstructed, te_reconstructed, explained_var



# %%
# Prepare flattened images for PCA (provided)
print("Preparing data for PCA ablation study...")

# Load raw (unnormalized) data for PCA
raw_train = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True)
raw_test = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True)

# Convert to numpy arrays and flatten
train_images_flat = raw_train.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
test_images_flat = raw_test.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
train_labels_np = raw_train.targets.numpy()
test_labels_np = raw_test.targets.numpy()

print(f"Training images shape: {train_images_flat.shape}")
print(f"Test images shape: {test_images_flat.shape}")

# %%
# Run ablation experiment (this will take ~15-20 minutes)
COMPONENT_BUDGETS = [10, 50, 100, 200, 500, 784]  # 784 = full dimensionality

ablation_results = []

for n_components in COMPONENT_BUDGETS:
    print(f"\n{'='*60}")
    print(f"Training with {n_components} PCA components")
    print(f"{'='*60}")

    # Apply PCA (or skip for full dimensionality)
    if n_components < 784:
        train_recon, test_recon, explained_var = apply_pca_to_images(
            train_images_flat, test_images_flat, n_components
        )
        print(f"Explained variance: {explained_var*100:.2f}%")
    else:
        train_recon = train_images_flat
        test_recon = test_images_flat
        explained_var = 1.0
        print("Using full dimensionality (no PCA)")

    # Reshape to image format and normalize
    train_recon_tensor = torch.tensor(train_recon.reshape(-1, 1, 28, 28), dtype=torch.float32)
    test_recon_tensor = torch.tensor(test_recon.reshape(-1, 1, 28, 28), dtype=torch.float32)

    # Normalize using Fashion-MNIST statistics
    train_recon_tensor = (train_recon_tensor - 0.2860) / 0.3530
    test_recon_tensor = (test_recon_tensor - 0.2860) / 0.3530

    # Create data loaders
    train_labels_tensor = torch.tensor(train_labels_np, dtype=torch.long)
    test_labels_tensor = torch.tensor(test_labels_np, dtype=torch.long)

    pca_train_dataset = TensorDataset(train_recon_tensor, train_labels_tensor)
    pca_test_dataset = TensorDataset(test_recon_tensor, test_labels_tensor)

    pca_train_loader = DataLoader(pca_train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    pca_test_loader = DataLoader(pca_test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Train model
    model = CNN(num_classes=NUM_CLASSES).to(device)
    start_time = time.time()
    history = train_model(
        model, pca_train_loader, pca_test_loader,
        num_epochs=NUM_EPOCHS, learning_rate=LEARNING_RATE, device=device,
        verbose=False
    )
    training_time = time.time() - start_time

    final_acc = history['test_acc'][-1]
    print(f"Final Test Accuracy: {final_acc:.2f}%")
    print(f"Training Time: {training_time:.1f}s")

    ablation_results.append({
        'n_components': n_components,
        'explained_variance': explained_var,
        'test_accuracy': final_acc,
        'training_time': training_time,
        'history': history
    })

# %%
# Visualize reconstructed images at different component levels (provided)
sample_idx = 0
sample_image = train_images_flat[sample_idx]

fig, axes = plt.subplots(2, len(COMPONENT_BUDGETS), figsize=(18, 5))

for i, n_components in enumerate(COMPONENT_BUDGETS):
    if n_components < 784:
        pca = PCA(n_components=n_components)
        pca.fit(train_images_flat[:5000])
        reduced = pca.transform(sample_image.reshape(1, -1))
        reconstructed = pca.inverse_transform(reduced).reshape(28, 28)
        var = pca.explained_variance_ratio_.sum()
    else:
        reconstructed = sample_image.reshape(28, 28)
        var = 1.0

    axes[0, i].imshow(reconstructed, cmap='gray')
    axes[0, i].set_title(f'k={n_components}\n({var*100:.1f}%)')
    axes[0, i].axis('off')

    # Show difference from original
    diff = np.abs(sample_image.reshape(28, 28) - reconstructed)
    axes[1, i].imshow(diff, cmap='hot')
    axes[1, i].set_title(f'Error')
    axes[1, i].axis('off')

axes[0, 0].set_ylabel('Reconstruction', fontsize=10)
axes[1, 0].set_ylabel('Abs. Error', fontsize=10)
plt.suptitle('PCA Reconstruction Quality vs. Number of Components', fontsize=14)
plt.tight_layout()
plt.show()

# %%
# Ablation Results Summary (provided)
print("\n" + "="*70)
print("ABLATION STUDY RESULTS: PCA COMPONENT BUDGET")
print("="*70)
print(f"{'Components':<12} {'Var Explained':<16} {'Test Acc (%)':<14} {'Time (s)':<10}")
print("-"*70)

for result in ablation_results:
    print(f"{result['n_components']:<12} {result['explained_variance']*100:<16.2f} "
          f"{result['test_accuracy']:<14.2f} {result['training_time']:<10.1f}")

# %%
# Visualization: Ablation Results (provided)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

components = [r['n_components'] for r in ablation_results]
accuracies = [r['test_accuracy'] for r in ablation_results]
variances = [r['explained_variance'] * 100 for r in ablation_results]
times = [r['training_time'] for r in ablation_results]

# Plot 1: Accuracy vs Components
axes[0].plot(components, accuracies, 'bo-', linewidth=2, markersize=8)
axes[0].axhline(y=baseline_history['test_acc'][-1], color='r', linestyle='--',
                label=f'Baseline (no PCA): {baseline_history["test_acc"][-1]:.2f}%')
axes[0].set_xlabel('Number of PCA Components')
axes[0].set_ylabel('Test Accuracy (%)')
axes[0].set_title('Accuracy vs. PCA Components')
axes[0].set_xscale('log')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Accuracy vs Explained Variance
axes[1].plot(variances, accuracies, 'go-', linewidth=2, markersize=8)
axes[1].axhline(y=baseline_history['test_acc'][-1], color='r', linestyle='--',
                label=f'Baseline: {baseline_history["test_acc"][-1]:.2f}%')
axes[1].set_xlabel('Explained Variance (%)')
axes[1].set_ylabel('Test Accuracy (%)')
axes[1].set_title('Accuracy vs. Explained Variance')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Plot 3: Training curves comparison
colors = plt.cm.viridis(np.linspace(0, 1, len(ablation_results)))
for result, color in zip(ablation_results, colors):
    axes[2].plot(range(1, NUM_EPOCHS+1), result['history']['test_acc'],
                 color=color, label=f"k={result['n_components']}", linewidth=2)
axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('Test Accuracy (%)')
axes[2].set_title('Training Curves by Component Count')
axes[2].legend(loc='lower right')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# Find the "knee" - diminishing returns analysis (provided)
accuracy_gains = np.diff(accuracies)
component_increases = np.diff(components)
efficiency = accuracy_gains / component_increases

print("\n" + "="*60)
print("DIMINISHING RETURNS ANALYSIS")
print("="*60)
print(f"{'Transition':<20} {'Acc Gain (%)':<15} {'Components Added':<18} {'Efficiency':<12}")
print("-"*60)

for i in range(len(accuracy_gains)):
    transition = f"{components[i]} → {components[i+1]}"
    print(f"{transition:<20} {accuracy_gains[i]:<15.2f} {component_increases[i]:<18} {efficiency[i]:<12.4f}")

# Find optimal point (highest efficiency)
optimal_idx = np.argmax(efficiency)
print(f"\n🎯 Recommended: Use {components[optimal_idx+1]} components")
print(f"   Achieves {accuracies[optimal_idx+1]:.2f}% accuracy with {variances[optimal_idx+1]:.1f}% variance retained")

# %% [markdown]
# ### 📝 Analysis Question 7.1 (5 points)
# 
# Based on the ablation study:
# 
# 1. What is the "sweet spot" for the number of PCA components (best accuracy vs. efficiency trade-off)?
# 2. How much accuracy is lost when using only 10 components vs. 100 components?
# 3. Why do you think CNNs are relatively robust to aggressive dimensionality reduction in the input?
# 
# **Your Answer:** (Write 3-5 sentences)

# %% [markdown]
# *[Double-click to edit this cell and write your answer here]*
# 
# 1. The sweet spot is around 50 PCA components which achieves 89.4% accuracy while retaining 86.3% of the variance.Going from 10 to 50 components yields a large accuracy gain of 5.7% with relatively few additional components,making this transition highly efficient.Beyond 50 components,accuracy gains become much smaller despite adding many more components.This shows diminishing returns after 50 components,making it the most efficient choice
# 
# 2. Using only 10 components results in noticeably lower accuracy compared to 100 components,with the table indicating a loss of roughly 1-2%.While 10 components are highly efficient,they discard too much discriminative information needed for optimal performance.Increasing to 100 components recovers most of the useful variance and improves classification accuracy.
# 
# 3. CNNs are robust because convolutional layers focus on local spatial patterns,which are often preserved even after strong dimensionality reduction.The hierarchical structure of CNNs allows deeper layers to recombine and refine compressed features into more meaningful representations.Nonlinear activations further help compensate for information loss introduced by PCA.As a result, CNNs can still perform well even when the input dimensionality is aggressively reduced.
# 

# %% [markdown]
# ## Part 8: Critical Analysis & Discussion (15 points)

# %%
# Final Summary Table (provided)
print("\n" + "="*70)
print("COMPLETE EXPERIMENT SUMMARY")
print("="*70)

print("\n📊 BASELINE vs PCA INITIALIZATION:")
print(f"  Random Init Final Accuracy: {baseline_history['test_acc'][-1]:.2f}%")
print(f"  PCA Init Final Accuracy:    {pca_history['test_acc'][-1]:.2f}%")
print(f"  Epoch 1 Advantage (PCA):    {pca_history['test_acc'][0] - baseline_history['test_acc'][0]:.2f}%")

print("\n📉 INTRINSIC DIMENSIONALITY (Components for 95% variance):")
for layer, dim in intrinsic_dims.items():
    print(f"  {layer}: {dim} components")

print("\n🔬 ABLATION: PCA COMPONENT BUDGET:")
print(f"  Best accuracy achieved: {max(accuracies):.2f}% at k={components[np.argmax(accuracies)]}")
print(f"  Accuracy with k=100:    {ablation_results[2]['test_accuracy']:.2f}% ({ablation_results[2]['explained_variance']*100:.1f}% variance)")
print(f"  Accuracy drop at k=10:  {ablation_results[0]['test_accuracy']:.2f}% ({ablation_results[0]['explained_variance']*100:.1f}% variance)")

# %% [markdown]
# ### 📝 Critical Discussion Questions
# 
# Answer the following questions in the markdown cell below. Each question is worth 5 points.
# 
# ---
# 
# **Question 8.1:** When does PCA preprocessing **help** CNN performance, and when does it **hurt**? Provide specific evidence from your experiments.
# 
# ---
# 
# **Question 8.2:** What do the latent space PCA visualizations reveal about how CNNs process information layer by layer? How does this relate to the concept of "neural collapse"?
# 
# ---
# 
# **Question 8.3:** Based on all your experiments, discuss whether classical methods (PCA) and deep learning (CNNs) are **competing** or **complementary** approaches. Provide at least two specific examples from your results to support your argument.

# %% [markdown]
# ### Your Answers for Part 8:
# 
# *[Double-click to edit this cell and write your answers here]*
# 
# **Answer 8.1:**
# PCA preprocessing helps CNN performance mainly in the early stages of training and in low-capacity or constrained settings.In the PCA initialization experiment the PCA-initialized model achieved a higher test accuracy after the first epoch '87.97%' compared to random initialization '87.24%',showing a small early-training benefit.But,PCA preprocessing does not improve final performance as the randomly initialized CNN achieved a slightly higher final test accuracy '91.83%' than the PCA-initialized model '91.64%'.PCA can also hurt performance when too many components are used,as shown in the ablation study where increasing components beyond 500 reduced accuracy,indicating that excessive variance retention introduces noise rather than useful structure.
# 
# 
# 
# **Answer 8.2:**
# The latent space PCA visualizations show that early convolutional layers have low intrinsic dimensionality and highly overlapping class representations, indicating that they primarily capture generic,low-level features such as edges and textures.As we move deeper into the network,especially to the fully connected layer fc1,the intrinsic dimensionality increases sharply up to 42 components for 95% variance, and the PCA scatter plots show much clearer class separation.This suggests that CNNs gradually transform redundant low-level features into structured,class-discriminative representations.this clustering behavior in the deeper layers is consistent with the idea of neural collapse, where representations of each class become more compact and well-separated near the classifier even though full collapse is not strictly observed at this training stage.
# 
# 
# **Answer 8.3:**
# The experiments show that PCA and CNNs are complementary rather than competing approaches.PCA is effective for analyzing and understanding representations,as seen in the intrinsic dimensionality analysis and latent space visualizations that reveal how information complexity changes across layers.PCA also improves early-epoch accuracy through PCA-based initialization.But,CNNs clearly outperform PCA as a standalone feature extractor for classification since random initialization combined with backpropagation ultimately achieves higher final accuracy.Together,PCA serves as a powerful diagnostic and initialization tool,while CNNs remain superior for learning task-specific,discriminative representations end to end.
# 
# 

# %%



