# %% [markdown]
# # Part 1: CNN and Bottleneck from Scratch
# 
# ## CS 437: Deep Learning — Spring 2026
# 
# ---
# 
# ### 🎯 Assignment Overview
# 
# In this part, you will:
# 
# 1. **Implement** a 2D Convolution layer from scratch
# 2. **Implement** Cross-Entropy loss from scratch
# 3. **Build** a standard CNN architecture
# 4. **Build** a Bottleneck CNN with 1×1 convolutions
# 5. **Compare** parameter counts between architectures
# 6. **Train** both models on CIFAR-10
# 7. **Visualize** predictions and confusion matrices
# 
# **Dataset**: CIFAR-10 (60,000 color 32×32 images, 10 classes)
# 
# ---
# 
# ### 📋 Grading Rubric
# 
# | Section | Points | Description |
# |---------|--------|-------------|
# | Conv2D Implementation | 15 | Correct forward and backward pass |
# | Cross-Entropy Loss | 10 | Correct loss computation and gradient |
# | Standard CNN | 10 | Correct architecture implementation |
# | Bottleneck CNN | 15 | Correct bottleneck block implementation |
# | Training Loop | 15 | Correct training with Adam optimizer |
# | Parameter Comparison | 10 | Analysis of parameter efficiency |
# | Visualizations | 15 | Predictions and confusion matrices |
# | Analysis Questions | 10 | Written analysis |
# | **Total** | **100** | |
# 
# ---
# 
# ### ⚠️ Instructions
# 
# - Complete all cells marked with `# TODO`
# - Do NOT modify the hyperparameters or random seeds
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
from sklearn.metrics import confusion_matrix, classification_report
from tqdm.auto import tqdm
import time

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

# Use unnormalized data for visualization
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
# ## Part 2: Implementing Conv2D from Scratch (15 points)
# 
# Implement a 2D convolutional layer using only *NumPy* operations. This will help you understand the mechanics of convolution.
# 
# **Key Concepts:**
# - Input shape: (batch_size, in_channels, height, width)
# - Kernel shape: (out_channels, in_channels, kernel_height, kernel_width)
# - Output shape depends on padding and stride

# %%
class Conv2DFromScratch:
    """
    A 2D Convolutional layer implemented from scratch.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels (number of filters)
        kernel_size: Size of the convolutional kernel
        stride: Stride of the convolution
        padding: Zero-padding added to both sides of the input
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Initialize weights using Kaiming initialization
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.bias = np.zeros(out_channels)

        # Cache for backward pass
        self.cache = None

    def forward(self, x):
        """
        Forward pass of the convolution.

        Args:
            x: Input array of shape (batch_size, in_channels, height, width)

        Returns:
            Output array of shape (batch_size, out_channels, out_height, out_width)
        """
        # TODO: Implement forward pass
         # 1. Apply padding to input if needed
        if self.padding>0:
            padded_x=np.pad(x,((0,0),(0,0),(self.padding,self.padding),(self.padding,self.padding)),mode='constant')
        else:
            padded_x=x

        padded_height=padded_x.shape[2]
        padded_width=padded_x.shape[3]

        # 2. Calculate output dimensions
        output_height=(padded_height-self.kernel_size)//self.stride+1
        output_width=(padded_width-self.kernel_size)//self.stride+1
        # 3. Perform convolution using nested loops
        batch_size=padded_x.shape[0]
        output=np.zeros((batch_size,self.out_channels,output_height,output_width))
        for batch_no in range(batch_size):
            for output_channel in range(self.out_channels):
                for output_row in range(output_height):
                    input_row_start=output_row*self.stride
                    input_row_end=input_row_start+self.kernel_size
                    for output_column in range(output_width):
                        input_column_start=output_column*self.stride
                        input_column_end=input_column_start+self.kernel_size

                        input_slice=padded_x[batch_no,:,input_row_start:input_row_end,input_column_start:input_column_end]
                        filter_weights=self.weights[output_channel]
                        output[batch_no,output_channel,output_row,output_column]=np.sum(input_slice*filter_weights)

                # 4. Add bias
                output[batch_no, output_channel]=output[batch_no,output_channel]+self.bias[output_channel]
        # 5. Cache input for backward pass
        self.cache = (padded_x, output)

        return output

        raise NotImplementedError()

    def backward(self, dout):
        """
        Backward pass of the convolution.

        Args:
            dout: Gradient of loss with respect to output

        Returns:
            dx: Gradient with respect to input
            dw: Gradient with respect to weights
            db: Gradient with respect to bias
        """
        # TODO: Implement backward pass
        padded_x,_=self.cache
        batch_size=padded_x.shape[0]
        output_height=dout.shape[2]
        output_width=dout.shape[3]
        # 1. Compute gradient w.r.t. bias (sum over batch and spatial dims)
        db=np.sum(dout,axis=(0,2,3))
        dw=np.zeros(self.weights.shape,dtype=self.weights.dtype)
        d_paddedX=np.zeros(padded_x.shape,dtype=padded_x.dtype)
        # 2. Compute gradient w.r.t. weights
        # 3. Compute gradient w.r.t. input
        for batch_no in range(batch_size):
            for output_channel in range(self.out_channels):
                for output_row in range(output_height):
                    input_row_start=output_row*self.stride
                    input_row_end=input_row_start+self.kernel_size
                    for output_column in range(output_width):
                        input_column_start=output_column*self.stride
                        input_column_end=input_column_start+self.kernel_size

                        gradient_out=dout[batch_no,output_channel,output_row,output_column]
                        input_slice=padded_x[batch_no,:,input_row_start:input_row_end,input_column_start:input_column_end]
                        dw[output_channel]=dw[output_channel]+(input_slice*gradient_out)

                        d_paddedX[batch_no,:,input_row_start:input_row_end,input_column_start:input_column_end]=d_paddedX[batch_no,:,input_row_start:input_row_end,input_column_start:input_column_end]+(self.weights[output_channel]*gradient_out)

        if self.padding>0:
            dx=d_paddedX[:,:,self.padding:-self.padding,self.padding:-self.padding]
        else:
            dx=d_paddedX



        return dx, dw, db

        raise NotImplementedError()

# %%
# Test your Conv2D implementation (Forward Pass)
print("="*60)
print("Testing Conv2DFromScratch - FORWARD PASS")
print("="*60)

# Create test input
np.random.seed(42)
test_input = np.random.randn(2, 3, 8, 8)  # batch=2, channels=3, 8x8

# Create layer
conv_scratch = Conv2DFromScratch(in_channels=3, out_channels=16, kernel_size=3, padding=1)

# Forward pass
output = conv_scratch.forward(test_input)

# Verify output shape
expected_shape = (2, 16, 8, 8)
assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
print(f"✓ Output shape: {output.shape}")

# Compare with PyTorch
conv_torch = nn.Conv2d(3, 16, 3, padding=1)
conv_torch.weight.data = torch.tensor(conv_scratch.weights, dtype=torch.float32)
conv_torch.bias.data = torch.tensor(conv_scratch.bias, dtype=torch.float32)

torch_output = conv_torch(torch.tensor(test_input, dtype=torch.float32)).detach().numpy()
diff = np.abs(output - torch_output).max()
print(f"✓ Max difference from PyTorch: {diff:.6f}")

if diff < 1e-5:
    print("✓ Conv2D FORWARD implementation verified!")
else:
    print("✗ Forward implementation has errors, please check")

# %%
# Test your Conv2D implementation (Backward Pass)
print("="*60)
print("Testing Conv2DFromScratch - BACKWARD PASS")
print("="*60)

np.random.seed(42)
test_input = np.random.randn(2, 3, 8, 8).astype(np.float32)

# Create layer with same weights
conv_scratch = Conv2DFromScratch(in_channels=3, out_channels=16, kernel_size=3, padding=1)

# Forward pass (needed to cache input)
output = conv_scratch.forward(test_input)

# Create random gradient from "next layer"
np.random.seed(123)
dout = np.random.randn(*output.shape).astype(np.float32)

# Backward pass with your implementation
dx, dw, db = conv_scratch.backward(dout)

print(f"✓ dx shape: {dx.shape} (expected: {test_input.shape})")
print(f"✓ dw shape: {dw.shape} (expected: {conv_scratch.weights.shape})")
print(f"✓ db shape: {db.shape} (expected: {conv_scratch.bias.shape})")

# Compare with PyTorch autograd
conv_torch = nn.Conv2d(3, 16, 3, padding=1)
conv_torch.weight.data = torch.tensor(conv_scratch.weights, dtype=torch.float32)
conv_torch.bias.data = torch.tensor(conv_scratch.bias, dtype=torch.float32)

x_torch = torch.tensor(test_input, dtype=torch.float32, requires_grad=True)
out_torch = conv_torch(x_torch)
out_torch.backward(torch.tensor(dout, dtype=torch.float32))

# Get PyTorch gradients
dx_torch = x_torch.grad.numpy()
dw_torch = conv_torch.weight.grad.numpy()
db_torch = conv_torch.bias.grad.numpy()

# Compare
dx_diff = np.abs(dx - dx_torch).max()
dw_diff = np.abs(dw - dw_torch).max()
db_diff = np.abs(db - db_torch).max()

print(f"\nGradient comparison with PyTorch:")
print(f"  dx max diff: {dx_diff:.6f}")
print(f"  dw max diff: {dw_diff:.6f}")
print(f"  db max diff: {db_diff:.6f}")

if dx_diff < 1e-4 and dw_diff < 1e-4 and db_diff < 1e-4:
    print("\n✓ Conv2D BACKWARD implementation verified!")
else:
    print("\n✗ Backward implementation has errors, please check")

# %% [markdown]
# ## Part 3: Implementing Cross-Entropy Loss from Scratch (10 points)
# 
# Implement the cross-entropy loss function with numerical stability.

# %%
class CrossEntropyLossFromScratch:
    """
    Cross-Entropy Loss implemented from scratch.
    Combines LogSoftmax and NLLLoss for numerical stability.
    """

    def __init__(self):
        self.cache = None

    def forward(self, logits, targets):
        """
        Compute cross-entropy loss.

        Args:
            logits: Predicted scores of shape (batch_size, num_classes)
            targets: Ground truth labels of shape (batch_size,)

        Returns:
            loss: Scalar loss value
        """
        # TODO: Implement cross-entropy loss
        # 1. Compute stable softmax: subtract max for numerical stability
        batch_size=logits.shape[0]
        highest_prob=np.max(logits,axis=1,keepdims=True)
        stable_logits=logits-highest_prob
        exp_logits=np.exp(stable_logits)
        exp_logits_sum=np.sum(exp_logits,axis=1,keepdims=True)
        softmax_probs=exp_logits/exp_logits_sum
        # 2. Compute log probabilities
        log_probs=np.log(softmax_probs+1e-12)
        # 3. Select log probabilities of correct classes
        sample_nums=np.arange(batch_size)
        correct_log_probs=log_probs[sample_nums,targets]
        # 4. Return negative mean
        loss=-np.mean(correct_log_probs)
        # 5. Cache values needed for backward pass
        self.cache=(softmax_probs,targets)

        return loss

        raise NotImplementedError()

    def backward(self):
        """
        Compute gradient of loss with respect to logits.

        Returns:
            dlogits: Gradient of shape (batch_size, num_classes)
        """
        # TODO: Implement backward pass
        softmax_probs,targets=self.cache
        batch_size=softmax_probs.shape[0]
        d_logits=softmax_probs.copy()
        sample_nums=np.arange(softmax_probs.shape[0])
        d_logits[sample_nums,targets]=d_logits[sample_nums,targets]-1
        d_logits=d_logits/batch_size

        return d_logits

        raise NotImplementedError()

# %%
# Test your Cross-Entropy implementation (Forward Pass)
print("="*60)
print("Testing CrossEntropyLossFromScratch - FORWARD PASS")
print("="*60)

np.random.seed(42)
test_logits = np.random.randn(4, 10).astype(np.float32)
test_targets = np.array([3, 7, 2, 5])

# Your implementation
ce_scratch = CrossEntropyLossFromScratch()
loss_scratch = ce_scratch.forward(test_logits, test_targets)

# PyTorch reference
ce_torch = nn.CrossEntropyLoss()
loss_torch = ce_torch(torch.tensor(test_logits, dtype=torch.float32),
                       torch.tensor(test_targets, dtype=torch.long)).item()

print(f"Your loss: {loss_scratch:.6f}")
print(f"PyTorch loss: {loss_torch:.6f}")
print(f"Difference: {abs(loss_scratch - loss_torch):.6f}")

if abs(loss_scratch - loss_torch) < 1e-5:
    print("✓ Cross-Entropy FORWARD implementation verified!")
else:
    print("✗ Forward implementation has errors, please check")

# %%
# Test your Cross-Entropy implementation (Backward Pass)
print("="*60)
print("Testing CrossEntropyLossFromScratch - BACKWARD PASS")
print("="*60)

np.random.seed(42)
test_logits = np.random.randn(4, 10).astype(np.float32)
test_targets = np.array([3, 7, 2, 5])

# Your implementation
ce_scratch = CrossEntropyLossFromScratch()
loss_scratch = ce_scratch.forward(test_logits, test_targets)
dlogits = ce_scratch.backward()

print(f"✓ dlogits shape: {dlogits.shape} (expected: {test_logits.shape})")

# PyTorch reference for gradient
logits_torch = torch.tensor(test_logits, dtype=torch.float32, requires_grad=True)
targets_torch = torch.tensor(test_targets, dtype=torch.long)
loss_torch = nn.CrossEntropyLoss()(logits_torch, targets_torch)
loss_torch.backward()
dlogits_torch = logits_torch.grad.numpy()

# Compare
grad_diff = np.abs(dlogits - dlogits_torch).max()
print(f"\nGradient comparison with PyTorch:")
print(f"  dlogits max diff: {grad_diff:.6f}")

# Also check that gradients sum to zero for each sample (property of softmax gradient)
grad_sum = np.abs(dlogits.sum(axis=1)).max()
print(f"  gradient row sums (should be ~0): {grad_sum:.6f}")

if grad_diff < 1e-5:
    print("\n✓ Cross-Entropy BACKWARD implementation verified!")
else:
    print("\n✗ Backward implementation has errors, please check")

# %% [markdown]
# ## GPU Implementation (provided - DO NOT CHANGE)

# %%
# GPU-compatible wrapper using PyTorch tensor operations with same logic as Conv2DFromScratch
class Conv2DFromScratchFunction(torch.autograd.Function):
    """
    Autograd function implementing Conv2D from scratch using PyTorch tensors.
    Uses the same algorithm as Conv2DFromScratch but with torch operations for GPU support.
    """

    @staticmethod
    def forward(ctx, input, weight, bias, stride, padding):
        batch_size, in_channels, in_height, in_width = input.shape
        out_channels, _, kernel_size, _ = weight.shape

        # Apply padding if needed
        if padding > 0:
            x_padded = F.pad(input, (padding, padding, padding, padding), mode='constant', value=0)
        else:
            x_padded = input

        # Calculate output dimensions
        out_height = (in_height + 2 * padding - kernel_size) // stride + 1
        out_width = (in_width + 2 * padding - kernel_size) // stride + 1

        # Use unfold to extract patches (im2col approach - same logic, vectorized)
        # This is equivalent to our nested loops but GPU-friendly
        patches = x_padded.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
        # patches shape: (batch, in_channels, out_height, out_width, kernel_size, kernel_size)

        # Reshape for matrix multiplication
        patches = patches.contiguous().view(batch_size, in_channels, out_height, out_width, -1)
        # patches shape: (batch, in_channels, out_height, out_width, kernel_size*kernel_size)

        weight_reshaped = weight.view(out_channels, in_channels, -1)
        # weight shape: (out_channels, in_channels, kernel_size*kernel_size)

        # Compute convolution: sum over in_channels and kernel elements
        output = torch.einsum('bchwk,ock->bohw', patches, weight_reshaped)

        # Add bias
        output = output + bias.view(1, -1, 1, 1)

        # Make output contiguous for subsequent operations like view()
        output = output.contiguous()

        # Save for backward
        ctx.save_for_backward(input, weight, bias)
        ctx.stride = stride
        ctx.padding = padding

        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        stride = ctx.stride
        padding = ctx.padding

        batch_size, in_channels, in_height, in_width = input.shape
        out_channels, _, kernel_size, _ = weight.shape
        _, _, out_height, out_width = grad_output.shape

        # Gradient w.r.t. bias: sum over batch and spatial dims
        grad_bias = grad_output.sum(dim=(0, 2, 3))

        # Pad input for gradient computation
        if padding > 0:
            x_padded = F.pad(input, (padding, padding, padding, padding), mode='constant', value=0)
        else:
            x_padded = input

        # Extract patches for weight gradient
        patches = x_padded.unfold(2, kernel_size, stride).unfold(3, kernel_size, stride)
        patches = patches.contiguous().view(batch_size, in_channels, out_height, out_width, -1)

        # Gradient w.r.t. weights
        grad_weight = torch.einsum('bchwk,bohw->ock', patches, grad_output)
        grad_weight = grad_weight.view(out_channels, in_channels, kernel_size, kernel_size)

        # Gradient w.r.t. input using transposed convolution
        grad_input = F.conv_transpose2d(grad_output, weight, stride=stride, padding=padding)

        return grad_input, grad_weight, grad_bias, None, None


class Conv2DFromScratchModule(nn.Module):
    """nn.Module wrapper for Conv2DFromScratch to use in PyTorch models (GPU compatible)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(Conv2DFromScratchModule, self).__init__()
        self.stride = stride
        self.padding = padding

        # Initialize weights using Kaiming initialization
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size) * scale)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x):
        return Conv2DFromScratchFunction.apply(x, self.weight, self.bias, self.stride, self.padding)


class CrossEntropyFromScratchLoss(nn.Module):
    """
    nn.Module implementing CrossEntropy from scratch using PyTorch tensors (GPU compatible).
    """

    def __init__(self):
        super(CrossEntropyFromScratchLoss, self).__init__()

    def forward(self, logits, targets):
        batch_size = logits.shape[0]

        # 1. Compute stable softmax: subtract max for numerical stability
        logits_shifted = logits - logits.max(dim=1, keepdim=True)[0]

        # Compute exp and softmax
        exp_logits = torch.exp(logits_shifted)
        softmax = exp_logits / exp_logits.sum(dim=1, keepdim=True)

        # 2. Compute log probabilities
        log_probs = torch.log(softmax + 1e-15)

        # 3. Select log probabilities of correct classes
        correct_log_probs = log_probs[torch.arange(batch_size, device=logits.device), targets]

        # 4. Return negative mean
        loss = -correct_log_probs.mean()

        return loss

# %% [markdown]
# ## Part 4: Standard CNN Architecture (10 points)
# 
# Build a standard CNN for CIFAR-10 classification. Use only `Conv2DFromScratchModule` and `CrossEntropyFromScratchLoss`. Other imports from torch are allowed.
# 
# **Architecture:**
# ```
# Conv1 (3->32, kernel=3, padding=1) -> BatchNorm -> ReLU -> MaxPool(2)
# Conv2 (32->64, kernel=3, padding=1) -> BatchNorm -> ReLU -> MaxPool(2)
# Conv3 (64->128, kernel=3, padding=1) -> BatchNorm -> ReLU -> MaxPool(2)
# Flatten -> FC1 (128*4*4 -> 256) -> ReLU -> Dropout(0.5) -> FC2 (256 -> 10)
# ```

# %%
class StandardCNN(nn.Module):
    """
    Standard CNN architecture for CIFAR-10.
    """

    def __init__(self, num_classes=10):
        super(StandardCNN, self).__init__()

        # TODO: Define convolutional layers with batch normalization
        self.convolution1 = Conv2DFromScratchModule(3,32,3,padding=1)
        self.batchnorm1=nn.BatchNorm2d(32)
        self.convolution2=Conv2DFromScratchModule(32,64,3,padding=1)
        self.batchnorm2=nn.BatchNorm2d(64)
        self.convolution3=Conv2DFromScratchModule(64,128,3,padding=1)
        self.batchnorm3=nn.BatchNorm2d(128)
        self.relu=nn.ReLU()
        # TODO: Define pooling layer
        self.max_pool=nn.MaxPool2d(2,2)
        # TODO: Define fully connected layers
        self.fcnn1=nn.Linear(128*4*4,256)
        self.dropout=nn.Dropout(p=0.5)
        self.fcnn2=nn.Linear(256,num_classes)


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
        maxpool1_output=self.max_pool(relu1_output)

        convolution2_output=self.convolution2(maxpool1_output)
        batchnorm2_output=self.batchnorm2(convolution2_output)
        relu2_output=self.relu(batchnorm2_output)
        maxpool2_output=self.max_pool(relu2_output)

        convolution3_output=self.convolution3(maxpool2_output)
        batchnorm3_output=self.batchnorm3(convolution3_output)
        relu3_output=self.relu(batchnorm3_output)
        maxpool3_output=self.max_pool(relu3_output)

        flattened=maxpool3_output.view(maxpool3_output.shape[0],-1)

        fcnn1_output=self.fcnn1(flattened)
        relu4_output=self.relu(fcnn1_output)
        dropout_output=self.dropout(relu4_output)
        fcnn2_output=self.fcnn2(dropout_output)

        return fcnn2_output

        raise NotImplementedError()

# %%
# Verify Standard CNN
standard_cnn = StandardCNN(num_classes=NUM_CLASSES).to(device)
print(standard_cnn)

# Test forward pass
dummy_input = torch.randn(2, 3, 32, 32).to(device)
dummy_output = standard_cnn(dummy_input)

assert dummy_output.shape == (2, 10), f"Expected (2, 10), got {dummy_output.shape}"
print(f"\n✓ Input shape: {dummy_input.shape}")
print(f"✓ Output shape: {dummy_output.shape}")

# %% [markdown]
# ## Part 5: Bottleneck CNN Architecture (15 points)
# 
# Build a CNN using **Bottleneck Blocks** with 1×1 convolutions. Bottleneck blocks reduce computational cost by:
# 1. Using a 1×1 conv to reduce channels (squeeze)
# 2. Performing the expensive 3×3 conv in reduced dimensions
# 3. Using a 1×1 conv to expand channels back (expand)
# 
# Note: You are free to use `nn.Conv2D`. However, it is recommended that you also try using the earlier provided implementations.
# 
# **Bottleneck Block Structure:**
# ```
# Input (C channels)
#   → 1×1 Conv (C -> C//4) → BatchNorm → ReLU
#   → 3×3 Conv (C//4 -> C//4) → BatchNorm → ReLU
#   → 1×1 Conv (C//4 -> C) → BatchNorm
#   → Add residual connection → ReLU
# ```

# %%
class BottleneckBlock(nn.Module):
    """
    Bottleneck block with 1x1 convolutions for channel reduction/expansion.

    Args:
        in_channels: Number of input channels
        reduction: Factor by which to reduce channels in the bottleneck
    """

    def __init__(self, in_channels, reduction=4):
        super(BottleneckBlock, self).__init__()

        bottleneck_channels = in_channels // reduction

        # TODO: Define the three convolutions
        # 1. 1×1 conv to reduce channels: in_channels -> bottleneck_channels
        self.squeeze_convolution=nn.Conv2d(in_channels,bottleneck_channels,1,1,0)
        # 2. 3×3 conv: bottleneck_channels -> bottleneck_channels (padding=1)
        self.middle_convolution=nn.Conv2d(bottleneck_channels,bottleneck_channels,3,1,1)
        # 3. 1×1 conv to expand channels: bottleneck_channels -> in_channels
        self.expland_convolution=nn.Conv2d(bottleneck_channels,in_channels,1,1,0)
        # TODO: Define batch normalization layers
        self.batchnorm_squeeze=nn.BatchNorm2d(bottleneck_channels)
        self.batchnorm_middle=nn.BatchNorm2d(bottleneck_channels)
        self.batchnorm_expand=nn.BatchNorm2d(in_channels)
        self.relu=nn.ReLU()

        # raise NotImplementedError()

    def forward(self, x):
        """
        Forward pass with residual connection.
        """
        # TODO: Implement forward pass
        # 1. Store identity for residual
        identity=x
        # 2. Apply squeeze -> 3x3 -> expand
        squeeze_output=self.squeeze_convolution(x)
        batchnorm_squeeze_output=self.batchnorm_squeeze(squeeze_output)
        relu_squeeze_output=self.relu(batchnorm_squeeze_output)

        middle_output=self.middle_convolution(relu_squeeze_output)
        batchnorm_middle_output=self.batchnorm_middle(middle_output)
        relu_middle_output=self.relu(batchnorm_middle_output)

        expand_output=self.expland_convolution(relu_middle_output)
        batchnorm_expand_output=self.batchnorm_expand(expand_output)
        # 3. Add residual and apply final ReLU
        out=batchnorm_expand_output+identity
        output=self.relu(out)

        return output

        raise NotImplementedError()

# %% [markdown]
# ### Architecture Consistency Check
# 
# **IMPORTANT:** For a fair parameter comparison, both models should have **similar depth and structure**.
# 
# **Recommended Structure:**
# 
# **StandardCNN:**
# ```
# Input (32×32×3)
#   → Conv1: 3->32 → BN → ReLU → MaxPool(2)  [16×16×32]
#   → Conv2: 32->64 → BN → ReLU → MaxPool(2) [8×8×64]
#   → Conv3: 64->128 → BN → ReLU → MaxPool(2) [4×4×128]
#   → Flatten → FC1: 2048->256 → ReLU → Dropout(0.5)
#   → FC2: 256->10
# ```
# 
# **BottleneckCNN:**
# ```
# Input (32×32×3)
#   → Conv1: 3->64 → BN → ReLU [32×32×64]
#   → BottleneckBlock(64) [32×32×64]
#   → BottleneckBlock(64) [32×32×64]
#   → Conv2: 64->128 → BN → ReLU → MaxPool(2) [16×16×128]
#   → BottleneckBlock(128) [16×16×128]
#   → BottleneckBlock(128) [16×16×128]
#   → GlobalAvgPool → FC: 128->10
# ```
# 
# **Key Points:**
# - Both models should process CIFAR-10 images (32×32×3) and output 10 classes
# - StandardCNN uses regular convolutions with 3 conv layers + 2 FC layers
# - BottleneckCNN uses bottleneck blocks with 1×1 convolutions to reduce parameters
# - The bottleneck blocks should maintain the same channel dimensions through residual connections
# - Use GlobalAvgPool in BottleneckCNN to reduce parameters in the classifier
# 
# **Your goal:** Achieve **50-80% parameter reduction** with bottleneck blocks while maintaining comparable accuracy!

# %%
class BottleneckCNN(nn.Module):
    """
    CNN using Bottleneck blocks for parameter efficiency.
    """

    def __init__(self, num_classes=10):
        super(BottleneckCNN, self).__init__()

        # Initial convolution to get to desired channel count
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # TODO: Complete implementation
        self.bottleneck_s1b1=BottleneckBlock(in_channels=64,reduction=4)
        self.bottleneck_s1b2=BottleneckBlock(in_channels=64,reduction=4)

        self.conv2=nn.Conv2d(64,128,3,padding=1)
        self.bn2=nn.BatchNorm2d(128)
        self.maxpool1=nn.MaxPool2d(2,2)

        self.bottleneck_s2b1=BottleneckBlock(in_channels=128,reduction=4)
        self.bottleneck_s2b2=BottleneckBlock(in_channels=128,reduction=4)

        self.classifier=nn.Linear(128,num_classes)
        self.relu=nn.ReLU()



    def forward(self, x):
        """
        Forward pass.
        """
        # TODO: Implement forward pass
        conv1_output=self.conv1(x)
        bn1_output=self.bn1(conv1_output)
        relu1_output=self.relu(bn1_output)

        bottleneck_s1b1_output=self.bottleneck_s1b1(relu1_output)
        bottleneck_s1b2_output=self.bottleneck_s1b2(bottleneck_s1b1_output)

        conv2_output=self.conv2(bottleneck_s1b2_output)
        bn2_output=self.bn2(conv2_output)
        relu2_output=self.relu(bn2_output)
        maxpool1_output=self.maxpool1(relu2_output)

        bottleneck_s2b1_output=self.bottleneck_s2b1(maxpool1_output)
        bottleneck_s2b2_output=self.bottleneck_s2b2(bottleneck_s2b1_output)

        # Global average pooling
        global_avg_pooling=torch.mean(bottleneck_s2b2_output,dim=(2,3))

        output=self.classifier(global_avg_pooling)
        return output

        raise NotImplementedError()

# %%
# Verify Bottleneck CNN
bottleneck_cnn = BottleneckCNN(num_classes=NUM_CLASSES).to(device)
print(bottleneck_cnn)

# Test forward pass
dummy_input = torch.randn(2, 3, 32, 32).to(device)
dummy_output = bottleneck_cnn(dummy_input)

assert dummy_output.shape == (2, 10), f"Expected (2, 10), got {dummy_output.shape}"
print(f"\n✓ Input shape: {dummy_input.shape}")
print(f"✓ Output shape: {dummy_output.shape}")

# %% [markdown]
# ## Part 6: Parameter Comparison (10 points)
# 
# Compare the number of parameters between the Standard CNN and Bottleneck CNN.

# %%
def count_parameters(model):
    """
    Count the total number of trainable parameters in a model.
    """
    # TODO: Implement parameter counting
    total_params=0
    for param in model.parameters():
        if param.requires_grad:
            count=1
            for dim in param.shape:
                count=count*dim
            total_params=total_params+count
    return total_params

    raise NotImplementedError()

# %%
# Compare parameters
standard_params = count_parameters(standard_cnn)
bottleneck_params = count_parameters(bottleneck_cnn)

print("="*50)
print("PARAMETER COMPARISON")
print("="*50)
print(f"Standard CNN:   {standard_params:,} parameters")
print(f"Bottleneck CNN: {bottleneck_params:,} parameters")
print(f"Reduction:      {(1 - bottleneck_params/standard_params)*100:.1f}%")

# %% [markdown]
# ## Part 7: Training Loop with Adam Optimizer (15 points)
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
        outputs = model(images)
        # 3. Compute loss
        loss = criterion(outputs, labels)
        # 4. Backward pass
        loss.backward()
        # 5. Update weights
        optimizer.step()
        # 6. Update running_loss, correct, total
        running_loss=running_loss+loss.item()
        predicted=torch.argmax(outputs,dim=1)
        total=total+labels.size(0)
        correct=correct+(predicted==labels).sum().item()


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
            # 1. Forward pass
            output=model(images)
            # 2. Compute loss
            loss=criterion(output,labels)
            # 3. Update running_loss, correct, total
            running_loss=running_loss+loss.item()
            predicted=torch.argmax(output,dim=1)
            total=total+labels.size(0)
            correct=correct+(predicted==labels).sum().item()

    return running_loss / len(test_loader), 100. * correct / total

# %%
def train_model(model, train_loader, test_loader, num_epochs, learning_rate, device):
    """
    Full training loop with Adam optimizer.

    Returns:
        history: Dictionary with training metrics
    """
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
# Train Standard CNN
print("="*60)
print("Training Standard CNN")
print("="*60)

standard_cnn = StandardCNN(num_classes=NUM_CLASSES).to(device)
standard_history = train_model(
    standard_cnn, train_loader, test_loader,
    num_epochs=NUM_EPOCHS, learning_rate=LEARNING_RATE, device=device
)

print(f"\nFinal Test Accuracy: {standard_history['test_acc'][-1]:.2f}%")

# %%
# Train Bottleneck CNN
print("="*60)
print("Training Bottleneck CNN")
print("="*60)

bottleneck_cnn = BottleneckCNN(num_classes=NUM_CLASSES).to(device)
bottleneck_history = train_model(
    bottleneck_cnn, train_loader, test_loader,
    num_epochs=NUM_EPOCHS, learning_rate=LEARNING_RATE, device=device
)

print(f"\nFinal Test Accuracy: {bottleneck_history['test_acc'][-1]:.2f}%")

# %% [markdown]
# ## Part 8: Visualizations (15 points)
# 
# Create visualizations for predictions, training curves, and confusion matrices.

# %%
# Plot training curves (provided)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

epochs = range(1, NUM_EPOCHS + 1)

# Loss comparison
axes[0].plot(epochs, standard_history['train_loss'], 'b-', label='Standard (Train)', linewidth=2)
axes[0].plot(epochs, standard_history['test_loss'], 'b--', label='Standard (Test)', linewidth=2)
axes[0].plot(epochs, bottleneck_history['train_loss'], 'r-', label='Bottleneck (Train)', linewidth=2)
axes[0].plot(epochs, bottleneck_history['test_loss'], 'r--', label='Bottleneck (Test)', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training & Test Loss Comparison')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Accuracy comparison
axes[1].plot(epochs, standard_history['train_acc'], 'b-', label='Standard (Train)', linewidth=2)
axes[1].plot(epochs, standard_history['test_acc'], 'b--', label='Standard (Test)', linewidth=2)
axes[1].plot(epochs, bottleneck_history['train_acc'], 'r-', label='Bottleneck (Train)', linewidth=2)
axes[1].plot(epochs, bottleneck_history['test_acc'], 'r--', label='Bottleneck (Test)', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Training & Test Accuracy Comparison')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
def get_predictions(model, data_loader, device):
    """
    Get all predictions and labels from a data loader.

    Returns:
        all_preds: numpy array of predictions
        all_labels: numpy array of true labels
    """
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
def plot_confusion_matrix(model, data_loader, device, class_names, title):
    """
    Plot confusion matrix for a model.
    """
    # TODO: Implement confusion matrix visualization
    model.eval()
    predictions_list=[]
    labels_list=[]
    with torch.no_grad():
        for images,labels in data_loader:
            images=images.to(device)
            outputs=model(images)
            _,predictions=outputs.max(1)
            predictions_list.extend(predictions.cpu().numpy())
            labels_list.extend(labels.numpy())
    conf_matrix=confusion_matrix(labels_list,predictions_list)
    plt.figure(figsize=(8,6))
    sns.heatmap(conf_matrix, annot=True,fmt='d',cmap='viridis', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.show()



# %%
# Plot confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

plt.subplot(1, 2, 1)
plot_confusion_matrix(standard_cnn, test_loader, device, CLASS_NAMES, 'Standard CNN')

plt.subplot(1, 2, 2)
plot_confusion_matrix(bottleneck_cnn, test_loader, device, CLASS_NAMES, 'Bottleneck CNN')

plt.tight_layout()
plt.show()

# %%
def visualize_predictions(model, dataset, device, class_names, num_samples=10):
    """
    Visualize model predictions on sample images.
    Shows correct predictions in green, incorrect in red.
    """
    # TODO: Implement prediction visualization
    model.eval()
    figure,axes=plt.subplots(2,5,figsize=(15,6))
    axes=axes.flatten()

    selected_indices=np.random.choice(len(dataset),size=num_samples,replace=False)

    for plot_index,sample_index in enumerate(selected_indices):
        image_tensor,true_label=dataset[sample_index]
        image=image_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            output=model(image)
            predicted_label=torch.argmax(output,dim=1).item()

        image_numpy=image_tensor.permute(1,2,0).numpy()
        image_numpy=np.clip(image_numpy,0,1)
        if predicted_label==true_label:
            t_color='green'
        else:
            t_color='red'
        axes[plot_index].imshow(image_numpy)
        axes[plot_index].set_title(f"True: {class_names[true_label]}\nPred: {class_names[predicted_label]}", color=t_color)
        axes[plot_index].axis('off')

    plt.tight_layout()
    plt.show()



# %%
# Visualize predictions for both models
print("Standard CNN Predictions:")
visualize_predictions(standard_cnn, test_dataset, device, CLASS_NAMES)

print("\nBottleneck CNN Predictions:")
visualize_predictions(bottleneck_cnn, test_dataset, device, CLASS_NAMES)

# %% [markdown]
# ## Part 9: Summary & Analysis (10 points)

# %%
# Summary statistics (provided)
print("="*60)
print("FINAL COMPARISON SUMMARY")
print("="*60)
print(f"{'Metric':<30} {'Standard CNN':<15} {'Bottleneck CNN':<15}")
print("-"*60)
print(f"{'Parameters':<30} {standard_params:,}" + " "*(15-len(f"{standard_params:,}")) + f"{bottleneck_params:,}")
print(f"{'Final Test Accuracy (%)':<30} {standard_history['test_acc'][-1]:<15.2f} {bottleneck_history['test_acc'][-1]:<15.2f}")
print(f"{'Best Test Accuracy (%)':<30} {max(standard_history['test_acc']):<15.2f} {max(bottleneck_history['test_acc']):<15.2f}")

# %% [markdown]
# ### 📝 Analysis Questions
# 
# Answer the following questions:
# 
# **Question 1:** How do 1×1 convolutions in bottleneck blocks reduce the parameter count? Show a calculation example.
# 
# **Question 2:** Compare the accuracy achieved by both models. Is the parameter reduction worth the potential accuracy trade-off?
# 
# **Question 3:** Looking at the confusion matrices, which classes are most often confused? Why might this be?
# 
# **Your Answers:**

# %% [markdown]
# *[Double-click to edit this cell and write your answers here]*
# 
# **Answer 1:**
# 1×1 convolutions in bottleneck blocks reduce parameter count by first compressing the channel dimension before applying an expensive 3×3 convolution and then expanding it back.like a direct 3×3 convolution from 128 input channels to 128 output channels requires 128x128x3x3=147456 parameters.Using a bottleneck,a 1×1 convolution reduces channels from 128 to 32 using 128x32= 4096 parameters,followed by a 3×3 convolution with 32x32x3x3=9216 parameters, and finally a 1×1 expansion back to 128 channels with 32x128=4096 parameters. This results in a total of 17408 parameters, which is over 8x fewer than the standard 3×3 convolution while preserving representational power.
# 
# 
# **Answer 2:**
# Based on both the plots,the Bottleneck CNN clearly outperforms the Standard CNN in terms of efficiency and peak performance. The Standard CNN uses 620,810 parameters and achieves a final test accuracy of 76.91%,with a best test accuracy of 76.91%.While the Bottleneck CNN uses only 122,570 parameters,yet reaches a higher best test accuracy of 78.18%, even though its final test accuracy is slightly lower at 75.24% due to some late-epoch fluctuation visible in the plots. Considering the large reduction in parameters alongside a higher peak accuracy and comparable overall performance, the bottleneck architecture is clearly worth the trade-off, as it delivers better parameter efficiency and competitive accuracy with significantly lower model complexity.
# 
# 
# 
# **Answer 3:**
# In the Standard CNN, there is substantial confusion between cat and dog (many cats predicted as dogs and vice versa),indicating difficulty in separating classes with similar shapes or textures.The Bottleneck CNN shows even stronger confusion between cat and dog and noticeable confusion between bird and dog and frog and dog showing that aggressive channel compression slightly weakens fine-grained feature discrimination for animals.but for rigid object classes such as truck, automobile, ship, and airplane, the Bottleneck CNN performs very well often matching or exceeding the Standard CNN.These confusions are expected because CIFAR-10 images are low resolution(32x32),many animal classes share similar body structures and backgrounds,and bottleneck compression prioritizes high-level semantic features over fine texture details.

# %% [markdown]
# 


