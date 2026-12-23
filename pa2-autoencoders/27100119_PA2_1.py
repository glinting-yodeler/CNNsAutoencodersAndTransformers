# %% [markdown]
# <hr>
# 
# **<h1><b> CS437/CS5317/EE414/EE513 Deep Learning | <span style="color: #9370DB;"> PA2 - Part 1</span></b></h1>**
# 
# <hr>
# 
# ## <span style="color: #abaea0;">**Submission Guidelines**</span>
# 
# - <span style="color: #9370DB;">Please rename the file to `<RollNumber>_PA2_Part1`.</span>
# - <span style="color: #9370DB;">Please also submit a **.py** file of every Notebook. You can do this by exporting your **ipynb** to a Python script.</span>
# - <span style="color: #9370DB;">Please submit a zipped folder of both your Jupyter Notebooks and Python script files.</span>
# - <span style="color: #9370DB;">Please submit a JSON file containing the outputs of all the parts.</span>

# %%
# ============ Import Libraries =============
import warnings
warnings.filterwarnings('ignore')
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from torchsummary import summary
import random
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, adjusted_rand_score, normalized_mutual_info_score
import json

# =========== Student Information ===========
Name = None
Roll_Number = None

# =========== Device Configuration ==========
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # GPU is available or not
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu') # MPS is available or not - Only for Macbook M1 and above
print(f"Device: {device}")

# =========== Visualization Function ==========
def imshow(img, dataset_name):
    img = img
    npimg = img.numpy()
    plt.figure(figsize=(10, 10))
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis('off')
    plt.title(f"Random Batch of Images from the {dataset_name} Dataset")
    plt.show()
    

# %% [markdown]
# <hr>
# 
# ## <h1><b> Part 1: Linear Autoencoders and Autoencoders Using CNN in PyTorch <span style="color: #9370DB;"> (75 Points Total)</span></b></h1>  
# 
# <hr>

# %% [markdown]
# ### <h2><b> Introduction </b></h2>  
# <p>Autoencoders are a type of <b>unsupervised neural network</b> designed to learn efficient data representations. They consist of two main components:</p>  
# <ul>  
#     <li><b>Encoder:</b> Compresses the input into a lower-dimensional latent space.</li>  
#     <li><b>Decoder:</b> Reconstructs the original input from the encoded representation.</li>  
# </ul>  
# 
# <p>This structure makes autoencoders useful for various tasks, including:</p>  
# <ul>  
#     <li>Dimensionality reduction</li>
#     <li>Noise removal (denoising autoencoders)</li>  
#     <li>Anomaly detection</li>  
#     <li>Feature extraction for downstream tasks</li>  
# </ul>
# 
# <hr>  
# 
# <h2><b> Linear and Convolutional Autoencoders </b></h2>  
# <p>In this task, we explore two types of autoencoders:</p>  
# 
# <ul>
#     <li><b>Linear Autoencoder:</b> Uses fully connected layers and learns a compressed representation of the input in a linear fashion, often simpler and less computationally intensive than convolutional variants.</li>
#     <li><b>Convolutional Autoencoder (CAE):</b> Replaces fully connected layers with <b>convolutional layers</b>, making it more effective for image processing. CAEs leverage spatial hierarchies in images, capturing key features while preserving important structures.</li>    
# </ul>
# 
# <hr>  
# 
# <h2><b> CIFAR-10 and MNIST Datasets </b></h2>  
# <p>The <b>CIFAR-10 dataset</b> is a commonly used benchmark dataset for deep learning research. It consists of <b>60,000 color images</b> (32x32 pixels), divided into <b>10 classes</b> representing different objects:</p>  
# 
# <table border="1" cellpadding="10" cellspacing="0" style="border-collapse: collapse; text-align: center;">  
#     <tr style="background-color:rgb(60, 60, 60);">  
#         <th><b>Class</b></th>  
#         <th>Airplane</th>  
#         <th>Automobile</th>  
#         <th>Bird</th>  
#         <th>Cat</th>  
#         <th>Deer</th>  
#         <th>Dog</th>  
#         <th>Frog</th>  
#         <th>Horse</th>  
#         <th>Ship</th>  
#         <th>Truck</th>  
#     </tr>  
#     <tr>  
#         <th style="background-color:rgb(60, 60, 60);"><b>Label</b></th>  
#         <td>0</td>  
#         <td>1</td>  
#         <td>2</td>  
#         <td>3</td>  
#         <td>4</td>  
#         <td>5</td>  
#         <td>6</td>  
#         <td>7</td>  
#         <td>8</td>  
#         <td>9</td>  
#     </tr>  
# </table>  
# 
# <p>The <b>MNIST dataset</b> contains <b>60,000 grayscale images</b> (28x28 pixels) of handwritten digits, divided into <b>10 classes</b> (digits 0-9), used primarily for digit classification and image reconstruction tasks.</p>  
# 
# <hr>
# 
# <h2><b> Objectives </b></h2>  
# 
# <ul>  
#     <li>Implement an <b>Autoencoder</b> using two architectures: <b>Linear Autoencoder</b> and <b>Convolutional Autoencoder (CNN)</b>.</li>  
#     <li>Design and implement <b>Encoder</b> and <b>Decoder</b> modules in PyTorch.</li>  
#     <li>Train the models on <b>CIFAR-10</b> and <b>MNIST</b> datasets, evaluating their reconstruction quality.</li>  
#     <li>Test the Autoencoders in <b>six scenarios</b>, each demonstrating a key application:</li>  
#     <ul>
#         <li>Linear Autoencoder - Reconstruction (CIFAR-10)</li>
#         <li>Convolutional Autoencoder - Reconstruction (CIFAR-10)</li>
#         <li>Linear Autoencoder - Denoising (MNIST)</li>
#         <li>Convolutional Autoencoder - Denoising (MNIST)</li>
#         <li>CNN Image Classification Analysis - CIFAR-10 Reconstruction</li>
#         <li>CNN Image Classification Analysis - MNIST Denoising</li>
#     </ul>
#     <li>Extend the applications by implementing <b>Task 7: Generating Images using Latent Space</b> for advanced understanding and performance evaluation.</li>
# </ul>  
# 
# <br>
# 
# <table border="1" cellpadding="10" cellspacing="0" width="100%">  
#     <tr>  
#         <th><b>Scenario</b></th>  
#         <th><b>Description</b></th>  
#         <th><b>Purpose</b></th>  
#     </tr>  
#     <tr>  
#         <td><b>1. Linear Autoencoder - Reconstruction (CIFAR-10)</b></td>  
#         <td>Train and test a linear autoencoder on the CIFAR-10 dataset for image reconstruction.</td>  
#         <td>Demonstrates the ability of a linear autoencoder to learn compressed representations and reconstruct images from CIFAR-10.</td>  
#     </tr>  
#     <tr>  
#         <td><b>2. Convolutional Autoencoder - Reconstruction (CIFAR-10)</b></td>  
#         <td>Train and test a convolutional autoencoder on CIFAR-10 images for image reconstruction.</td>  
#         <td>Shows how convolutional layers can capture spatial features and improve reconstruction performance on CIFAR-10.</td>  
#     </tr>  
#     <tr>  
#         <td><b>3. Linear Autoencoder - Denoising (MNIST)</b></td>  
#         <td>Train the model on noisy MNIST images and test its ability to reconstruct clean images.</td>  
#         <td>Demonstrates how a linear autoencoder can filter noise and recover the original images from noisy inputs.</td>  
#     </tr>  
#     <tr>  
#         <td><b>4. Convolutional Autoencoder - Denoising (MNIST)</b></td>  
#         <td>Train the convolutional autoencoder on noisy MNIST digits and test its denoising capabilities.</td>  
#         <td>Shows how convolutional autoencoders can better denoise images by leveraging spatial hierarchies in image data.</td>  
#     </tr>
#     <tr>  
#         <td><b>5. CNN Image Classification Analysis - CIFAR-10 Reconstruction</b></td>  
#         <td>Train a CNN on clean CIFAR-10 images and evaluate its performance on the original test data, LAERecon reconstructed test data, and CAERecon reconstructed test data.</td>  
#         <td>Assesses how well the reconstructions preserve essential features for classification.</td>  
#     </tr>  
#     <tr>  
#         <td><b>6. CNN Image Classification Analysis - MNIST Denoising</b></td>  
#         <td>Train a CNN on clean MNIST images and evaluate its performance on the original test data, LAEDenoise reconstructed test data, and CAEDenoise reconstructed test data.</td>  
#         <td>Assesses how well the denoising reconstructions preserve essential features for classification.</td>  
#     </tr>  
#     <tr>  
#         <td><b>7. Generating Images using Latent Space</b></td>  
#         <td>Sample random vectors from the latent space and pass them through the decoder to generate new images.</td>  
#         <td>Evaluate the potential of autoencoders for generating realistic images from latent space representations.</td>  
#     </tr>  
# </table>  
# 
# <br>  
# 
# <p>This task will test the ability to build and apply Autoencoders in PyTorch, explore feature learning, and analyze their performance across different real-world applications.</p>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ## <h1><b> Hyper<span style="color: #9370DB;">parameters</span></b></h1>  
# 
# <hr>

# %%
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.001

# =========== Results Dictionary (To be updated, printed at the end and added in the final JSON file) ==========

Overall_Results = {
    "Task 1" : None,
    "Task 2" : None,
    "Task 3" : None,
    "Task 4" : None,
    "Task 5" : None,
    "Task 6" : None,
}

# %% [markdown]
# <hr>
# 
# ## <h1><b> Dataset Loading |<span style="color: #9370DB;"> CIFAR-10</span></b></h1>  
# 
# <hr>

# %%
# ============== Data Preprocessing ==================
transform = transforms.Compose([
    transforms.ToTensor()
])

# ================ Data Loading ======================
CIFAR_10_trainset = torchvision.datasets.CIFAR10(root='./dataset',train=True,download=True,transform=transform)
CIFAR_10_trainloader = torch.utils.data.DataLoader(CIFAR_10_trainset,batch_size=BATCH_SIZE,shuffle=True,num_workers=2)

CIFAR_10_testset = torchvision.datasets.CIFAR10(root='./dataset',train=False,download=True,transform=transform)
CIFAR_10_testloader = torch.utils.data.DataLoader(CIFAR_10_testset,batch_size=BATCH_SIZE,shuffle=False,num_workers=2)


# %% [markdown]
# <hr>
# 
# ## <h1><b> Dataset Loading |<span style="color: #9370DB;"> MINST</span></b></h1>  
# 
# <hr>

# %%
# ============== Data Preprocessing ==================
transform = transforms.Compose([
    transforms.ToTensor()
])

transform_noisy = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x + 0.5 * torch.randn_like(x))
])

# ================ Data Loading ======================
MNIST_trainset = torchvision.datasets.MNIST(root='./dataset',train=True,download=True,transform=transform)
MNIST_trainloader = torch.utils.data.DataLoader(MNIST_trainset,batch_size=BATCH_SIZE,shuffle=True,num_workers=2)

MNIST_testset = torchvision.datasets.MNIST(root='./dataset',train=False,download=True,transform=transform)
MNIST_testloader = torch.utils.data.DataLoader(MNIST_testset,batch_size=BATCH_SIZE,shuffle=False,num_workers=2)

MNIST_trainset_noisy = torchvision.datasets.MNIST(root='./dataset',train=True,download=True,transform=transform_noisy)
MNIST_trainloader_noisy = torch.utils.data.DataLoader(MNIST_trainset_noisy,batch_size=BATCH_SIZE,shuffle=False,num_workers=2)

MNIST_testset_noisy = torchvision.datasets.MNIST(root='./dataset',train=False,download=True,transform=transform_noisy)
MNIST_testloader_noisy = torch.utils.data.DataLoader(MNIST_testset_noisy,batch_size=BATCH_SIZE,shuffle=False,num_workers=2)


# %% [markdown]
# <hr>
# 
# ## <h1><b> Data Visualisation |<span style="color: #9370DB;"> CIFAR-10</span></b></h1>  
# 
# <hr>

# %%
dataiter = iter(CIFAR_10_trainloader)
images, _ = next(dataiter)
imshow(torchvision.utils.make_grid(images[0:16]), "CIFAR-10")

# %% [markdown]
# <hr>
# 
# ## <h1><b> Data Visualisation |<span style="color: #9370DB;"> MINST</span></b></h1>  
# 
# <hr>

# %%
dataiter = iter(MNIST_trainloader)
images, _ = next(dataiter)
imshow(torchvision.utils.make_grid(images[0:16]), "MNIST")

# %% [markdown]
# <hr>
# 
# ## <h1><b> Data Visualisation |<span style="color: #9370DB;"> MINST - Noisy</span></b></h1>  
# 
# <hr>

# %%
dataiter = iter(MNIST_trainloader_noisy)
images, _ = next(dataiter)
imshow(torchvision.utils.make_grid(images[0:16]), "MNIST_NOISY")

# %% [markdown]
# <hr>
# 
# ## <h1><b> Saving Results |<span style="color: #9370DB;"> JSON File Format</span></b></h1>  
# 
# <hr>

# %%
# ✏️ ENTER ROLL NUMBER HERE
ROLL_NUMBER = "27100119"

RESULTS_FILE = f"{ROLL_NUMBER}_Overall_Results.json"

Overall_Results = {
    "Task 1": {
        "Train Loss (Last Epoch)": "",
        "Test Loss (Last Epoch)": "",
        "Train Loss (Minimum)": "",
        "Test Loss (Minimum)": ""
    },
    "Task 2": {
        "Train Loss (Last Epoch)": "",
        "Test Loss (Last Epoch)": "",
        "Train Loss (Minimum)": "",
        "Test Loss (Minimum)": ""
    },
    "Task 3": {
        "Train Loss (Last Epoch)": "",
        "Test Loss (Last Epoch)": "",
        "Train Loss (Minimum)": "",
        "Test Loss (Minimum)": ""
    },
    "Task 4": {
        "Train Loss (Last Epoch)": "",
        "Test Loss (Last Epoch)": "",
        "Train Loss (Minimum)": "",
        "Test Loss (Minimum)": ""
    },
    "Task 5": {
        "Train Loss (Last Epoch)": "",
        "Train Accuracy (Last Epoch)": "",
        "Test Loss (Original Dataset)": "",
        "Test Accuracy (Original Dataset)": "",
        "Test Precision (Original Dataset)": "",
        "Test Recall (Original Dataset)": "",
        "Test F1 Score (Original Dataset)": "",
        "Test Loss (LAERecon Dataset)": "",
        "Test Accuracy (LAERecon Dataset)": "",
        "Test Precision (LAERecon Dataset)": "",
        "Test Recall (LAERecon Dataset)": "",
        "Test F1 Score (LAERecon Dataset)": "",
        "Test Loss (CAERecon Dataset)": "",
        "Test Accuracy (CAERecon Dataset)": "",
        "Test Precision (CAERecon Dataset)": "",
        "Test Recall (CAERecon Dataset)": "",
        "Test F1 Score (CAERecon Dataset)": ""
    },
    "Task 6": {
        "Train Loss (Last Epoch)": "",
        "Train Accuracy (Last Epoch)": "",
        "Test Loss (Original Dataset)": "",
        "Test Accuracy (Original Dataset)": "",
        "Test Precision (Original Dataset)": "",
        "Test Recall (Original Dataset)": "",
        "Test F1 Score (Original Dataset)": "",
        "Test Loss (LAEDenoise Dataset)": "",
        "Test Accuracy (LAEDenoise Dataset)": "",
        "Test Precision (LAEDenoise Dataset)": "",
        "Test Recall (LAEDenoise Dataset)": "",
        "Test F1 Score (LAEDenoise Dataset)": "",
        "Test Loss (CAEDenoise Dataset)": "",
        "Test Accuracy (CAEDenoise Dataset)": "",
        "Test Precision (CAEDenoise Dataset)": "",
        "Test Recall (CAEDenoise Dataset)": "",
        "Test F1 Score (CAEDenoise Dataset)": ""
    }
}

with open(RESULTS_FILE, "w") as f:
    json.dump(Overall_Results, f, indent=4)

print("JSON created:", RESULTS_FILE)


# %% [markdown]
# <hr>
# 
# ## <h1 style="text-align: left;"><b>Task 1: Linear Autoencoder Reconstruction | <span style="color: #9370DB;">CIFAR-10</span></b></h1>
# 
# <hr>

# %% [markdown]
# ### <h2>1. In a Linear Autoencoder (LAE):</h2>
# 
# <ul>
#     <li>The <b>encoder</b> primarily uses <code>Linear</code> layers to compress the input into a lower-dimensional latent space.</li>
#     <li>The <b>decoder</b> utilizes <code>Linear</code> layers to reconstruct the original input from the latent space.</li>
# </ul>
# 
# <hr>
# 
# <h2>2. Fully Connected Layers in a Linear Autoencoder</h2>
# 
# <table border="1" cellpadding="10" cellspacing="0" width="100%">
#     <tr style="background-color:rgb(60, 60, 60);">
#         <th style="text-align: left;">Layer</th>
#         <th style="text-align: left;">Function</th>
#     </tr>
#     <tr>
#         <td><b>Linear</b></td>
#         <td>Applies a fully connected transformation to project the input into a lower-dimensional space (encoding) or reconstruct it back (decoding).</td>
#     </tr>
# </table>
# 
# <p>You can read the PyTorch documentation as well for more information!</p>
# 
# <hr>
# 
# <h2>3. Understanding Linear Layers</h2>
# 
# <h3>Linear Layer</h3>
# <p>A <b>Linear Layer</b> applies a fully connected transformation, mapping an input vector to an output vector using weights and biases.</p>
# <p><b>Syntax:</b></p>
# <pre style="background-color:rgb(60, 60, 60); padding: 10px; border-radius: 5px;">
# nn.Linear(in_features, out_features)
# </pre>
# 
# <ul>
#     <li><b>in_features:</b> Number of input features (e.g., flattened image pixels).</li>
#     <li><b>out_features:</b> Number of output features (e.g., latent space dimension).</li>
# </ul>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">Linear Autoencoder</span></h1>
# 
# <hr>

# %%
class LinearAutoencoderRecon(nn.Module):
    def __init__(self):
        super(LinearAutoencoderRecon, self).__init__()
        # ===================== YOUR CODE HERE ======================
        self.encoder=nn.Sequential(nn.Linear(3*32*32,256),nn.ReLU())
        self.decoder=nn.Linear(256,3*32*32)
        # =========================================================== 
        # raise NotImplementedError
        
    def forward(self, x):
        # ===================== YOUR CODE HERE ======================
        flattened_input=x.view(x.size(0),-1)
        latent_representation=self.encoder(flattened_input)
        reconstructed_flattened=self.decoder(latent_representation)
        reconstructed_images=reconstructed_flattened.view(-1,3,32,32)
        # =========================================================== 
        return reconstructed_images
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">LAERecon</span></h1>
# 
# <hr>

# %% [markdown]
# ### <p><strong>Overview:</strong><br>
# The <code>LAERecon</code> is a class designed to facilitate the training, evaluation, and visualization of a <strong>Linear Autoencoder (LAE)</strong> model. It manages the training loop, computes losses, performs evaluations, and visualizes reconstructions to monitor model performance. The class also includes methods for saving and loading the model.</p>
# 
# ---
# 
# <h3>Constructor (<code>__init__</code>):</h3>
# <p>The constructor initializes key components:</p>
# <ul>
#   <li><code>model (nn.Module)</code>: The Linear Autoencoder model.</li>
#   <li><code>train_loader (DataLoader)</code>: The training dataset loader.</li>
#   <li><code>test_loader (DataLoader)</code>: The test dataset loader.</li>
#   <li><code>lr (float)</code>: Learning rate for the optimizer (default <code>0.001</code>).</li>
#   <li><code>num_epochs (int)</code>: Number of training epochs (default <code>20</code>).</li>
#   <li><code>device (str or None)</code>: Device for computation (auto-detects if set to <code>None</code>).</li>
#   <li><code>imshow_func (function or None)</code>: Optional function for visualizing reconstructions.</li>
# </ul>
# 
# ---
# 
# <h3>Methods:</h3>
# 
# <h4>1. Training (<code>train</code>)</h4>
# <p><strong>Purpose:</strong> Trains the autoencoder over multiple epochs.</p>
# <p><strong>Workflow:</strong> Iterates through training batches, performs a forward pass, computes loss, and updates weights using backpropagation. After each epoch, it evaluates the model and prints the training loss.</p>
# 
# <h4>2. Evaluation (<code>evaluate</code>)</h4>
# <p><strong>Purpose:</strong> Evaluates the trained model's performance on the test dataset.</p>
# <p><strong>Workflow:</strong> The model is set to evaluation mode, and test loss is calculated by comparing reconstructed outputs to the original images.</p>
# 
# <h4>3. Model Saving (<code>save_model</code>)</h4>
# <p><strong>Purpose:</strong> Saves the trained model to a specified file path.</p>
# <p><strong>Outputs:</strong> Prints a confirmation message upon saving.</p>
# 
# <h4>4. Model Loading (<code>load_model</code>)</h4>
# <p><strong>Purpose:</strong> Loads a saved model from a specified file path.</p>
# <p><strong>Outputs:</strong> Prints a confirmation message upon loading.</p>
# 
# <h4>5. Plotting Results (<code>plot_results</code>)</h4>
# <p><strong>Purpose:</strong> Plots training and test losses over the epochs.</p>
# 
# <h4>6. Visualization of Reconstructions (<code>visualize_reconstructions</code>)</h4>
# <p><strong>Purpose:</strong> Displays original and reconstructed images for model performance assessment.</p>
# 
# ---
# 
# <h3>Example Usage:</h3>
# 
# ```python
#     # Instantiate the LAERecon class
#     trainer = LAERecon(model, train_loader, test_loader, lr=0.001, num_epochs=20, device='cuda')
# 
#     # Start training
#     trainer.train()
# 
#     # Plot training and test loss
#     trainer.plot_results()
# 
#     # Visualize reconstructions
#     trainer.visualize_reconstructions(num_images=5)
# ```
# 
# ---
# 
# <h3>Summary:</h3>
# <ul>
#   <li>Handles training, evaluation, and visualization of a Linear Autoencoder.</li>
#   <li>Supports model saving and loading.</li>
#   <li>Provides loss tracking and reconstruction visualization.</li>
# </ul>
# 
# <h3>Notes:</h3>
# <ul>
#   <li>Allows custom image visualization via <code>imshow_func</code>.</li>
#   <li>Keeps track of loss trends for analysis.</li>
# </ul>

# %%
class LAERecon:
    def __init__(self, model, train_loader, test_loader, lr=0.001, num_epochs=20, device=None, imshow_func=None):
        self.name = "Linear Autoencoder (Reconstruction)"
        # ===================== YOUR CODE HERE =====================
        self.device=torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=model.to(self.device)
        self.train_loader=train_loader
        self.test_loader=test_loader
        self.criterion=nn.MSELoss()
        self.optimizer=optim.Adam(self.model.parameters(),lr=lr)
        self.num_epochs=num_epochs
        self.train_losses=[]
        self.test_losses=[]
        self.imshow_func=imshow_func
        # ===========================================================

    def train(self):
        # ===================== YOUR CODE HERE ======================
        for epoch in range(self.num_epochs):
            self.model.train()
            running_train_loss=0.0
            for images,_ in self.train_loader:
                images=images.to(self.device)
                self.optimizer.zero_grad()
                reconstructed_images=self.model(images)
                loss=self.criterion(reconstructed_images,images)
                loss.backward()
                self.optimizer.step()
                running_train_loss+=loss.item()
            average_train_loss=running_train_loss/len(self.train_loader)
            self.train_losses.append(average_train_loss)
            average_test_loss=self.evaluate(epoch,train=False)
            print(f"Epoch [{epoch+1}/{self.num_epochs}] | Train Loss: {average_train_loss:.6f} | Test Loss: {average_test_loss:.6f}")
        # =========================================================== 
        # raise NotImplementedError

    def evaluate(self, epoch, train=True):
        # ===================== YOUR CODE HERE ======================
        dataloader=self.train_loader if train else self.test_loader
        self.model.eval()
        running_loss=0.0
        with torch.no_grad():
            for images,_ in dataloader:
                images=images.to(self.device)
                reconstructed_images=self.model(images)
                loss=self.criterion(reconstructed_images,images)
                running_loss+=loss.item()
        average_loss=running_loss/len(dataloader)
        if train:
            if len(self.train_losses)==0:
                self.train_losses.append(average_loss)
            else:
                self.train_losses[-1]=average_loss
        else:
            self.test_losses.append(average_loss)
        return average_loss
        # =========================================================== 
        # raise NotImplementedError

    def save_model(self, path="/models/LAE_RECON.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to: {path}")

    def load_model(self, path="/models/LAE_RECON.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from: {path}")

    def plot_results(self):
        # ===================== YOUR CODE HERE ======================
        plt.figure(figsize=(8,5))
        plt.plot(self.train_losses,label='Train Loss')
        plt.plot(self.test_losses,label='Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title(self.name)
        plt.legend()
        plt.grid(True)
        plt.show()
        # ===========================================================
        # raise NotImplementedError

    def visualize_reconstructions(self, num_images=5):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        original_images,_=next(iter(self.test_loader))
        original_images=original_images[:num_images].to(self.device)
        with torch.no_grad():
            reconstructed_images=self.model(original_images)
        original_images=original_images.cpu()
        reconstructed_images=reconstructed_images.cpu()
        figure,axes=plt.subplots(num_images,2,figsize=(6,3*num_images))
        for i in range(num_images):
            original_image=np.transpose(original_images[i].numpy(),(1,2,0))
            reconstructed_image=np.transpose(reconstructed_images[i].numpy(),(1,2,0))
            axes[i,0].imshow(np.clip(original_image,0,1))
            axes[i,0].set_title('Original')
            axes[i,0].axis('off')
            axes[i,1].imshow(np.clip(reconstructed_image,0,1))
            axes[i,1].set_title('Reconstructed')
            axes[i,1].axis('off')
        plt.tight_layout()
        plt.show()
        # ===========================================================
        # raise NotImplementedError
        
    def create_dataset(self):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        reconstructed_images_list=[]
        labels_list=[]
        with torch.no_grad():
            for images,labels in self.test_loader:
                images=images.to(self.device)
                reconstructed_images=self.model(images).cpu()
                reconstructed_images_list.append(reconstructed_images)
                labels_list.append(labels)
        reconstructed_images_tensor=torch.cat(reconstructed_images_list,dim=0)
        labels_tensor=torch.cat(labels_list,dim=0)
        reconstructed_dataset=torch.utils.data.TensorDataset(reconstructed_images_tensor,labels_tensor)
        reconstructed_dataloader=torch.utils.data.DataLoader(reconstructed_dataset,batch_size=self.test_loader.batch_size,shuffle=False)
        return reconstructed_dataloader
        # =========================================================== 
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Model Setup | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
LAE_RECON_Model = LinearAutoencoderRecon()
LAE_RECON_Trainer = LAERecon(LAE_RECON_Model,CIFAR_10_trainloader,CIFAR_10_testloader,lr=LEARNING_RATE,num_epochs=EPOCHS,device=device,imshow_func=imshow)


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Training | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
LAE_RECON_Trainer.train()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Plot Results | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
LAE_RECON_Trainer.plot_results()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Visualize Results | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
LAE_RECON_Trainer.visualize_reconstructions(num_images=5)
# ===========================================================
# raise NotImplementedError
# Update Overall_Results dictionary with actual values after training and evaluation
Overall_Results["Task 1"] = {
    "Train Loss (Last Epoch)": float(LAE_RECON_Trainer.train_losses[-1]),
    "Test Loss (Last Epoch)": float(LAE_RECON_Trainer.test_losses[-1]),
    "Train Loss (Minimum)": float(min(LAE_RECON_Trainer.train_losses)),
    "Test Loss (Minimum)": float(min(LAE_RECON_Trainer.test_losses)),
}


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Task 1 | <span style="color: #9370DB;">End</span></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ## <h1 style="text-align: left;"><b>Task 2: Convolutional Autoencoder Reconstruction | <span style="color: #9370DB;">CIFAR-10</span></b></h1>
# 
# <hr>

# %% [markdown]
# 
# ### <h2>1. In a Convolutional Autoencoder (CAE):</h2>
# 
# <ul>
#     <li>The <b>encoder</b> primarily uses <code>Conv2d</code> and <code>MaxPool2d</code> layers for feature extraction and dimensionality reduction.</li>
#     <li>The <b>decoder</b> utilizes <code>ConvTranspose2d</code> to upsample and reconstruct the original image.</li>
# </ul>
# 
# <hr>
# 
# <h2>2. Convolutional Layers in a Convolutional Autoencoder</h2>
# 
# <table border="1" cellpadding="10" cellspacing="0" width="100%">
#     <tr style="background-color:rgb(60, 60, 60);">
#         <th style="text-align: left;">Layer</th>
#         <th style="text-align: left;">Function</th>
#     </tr>
#     <tr>
#         <td><b>Conv2d</b></td>
#         <td>Extracts spatial features from the input image by applying filters.</td>
#     </tr>
#     <tr>
#         <td><b>MaxPool2d</b></td>
#         <td>Downsamples feature maps to reduce spatial dimensions while preserving key information.</td>
#     </tr>
#     <tr>
#         <td><b>ConvTranspose2d</b></td>
#         <td>Upsamples the compressed feature maps to reconstruct the original image.</td>
#     </tr>
# </table>
# 
# <p>You can read the PyTorch documentation aswell for more information!</p>
# 
# <hr>
# 
# <h2>3. Understanding Conv2d and ConvTranspose2d</h2>
# 
# <h3>Conv2d</h3>
# <p>A <b>2D Convolutional Layer</b> applies filters (kernels) to the input image to extract spatial patterns such as edges and textures.</p>
# <p><b>Syntax:</b></p>
# <pre style="background-color:rgb(60, 60, 60); padding: 10px; border-radius: 5px;">
# nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
# </pre>
# 
# <ul>
#     <li><b>in_channels:</b> Number of input channels (e.g., 3 for RGB images).</li>
#     <li><b>out_channels:</b> Number of filters applied to extract features.</li>
#     <li><b>kernel_size:</b> Size of the filter (e.g., 3×3).</li>
#     <li><b>stride:</b> Step size for moving the filter across the image.</li>
#     <li><b>padding:</b> Adds zero-padding to maintain spatial dimensions.</li>
# </ul>
# 
# <h3>ConvTranspose2d</h3>
# <p>The <b>ConvTranspose2d</b> layer performs the reverse operation of <b>Conv2d</b>, increasing the spatial dimensions of the feature maps.</p>
# <p><b>Syntax:</b></p>
# <pre style="background-color:rgb(60, 60, 60); padding: 10px; border-radius: 5px;">
# nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding)
# </pre>
# 
# <ul>
#     <li><b>in_channels:</b> Number of channels from the latent space.</li>
#     <li><b>out_channels:</b> Number of filters used to reconstruct the image.</li>
#     <li><b>kernel_size:</b> Size of the upsampling filter.</li>
#     <li><b>stride:</b> Determines how much the feature maps expand.</li>
#     <li><b>padding:</b> Adjusts spatial dimensions for accurate reconstruction.</li>
# </ul>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">Convolutional AutoEncoder</span></h1>
# 
# <hr>

# %%
class ConvolutionalAutoencoderRecon(nn.Module):
    def __init__(self):
        super(ConvolutionalAutoencoderRecon, self).__init__()
        # ===================== YOUR CODE HERE =====================
        self.encoder = nn.Sequential(
            nn.Conv2d(3,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32,16,2,stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(16,3,2,stride=2),
            nn.Sigmoid()
        )
        # ===========================================================
        
    def forward(self, x):
        # ===================== YOUR CODE HERE =====================
        encoded_features=self.encoder(x)
        x = self.decoder(encoded_features)
        # ===========================================================
        return x


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">CAERecon</span></h1>
# 
# <hr>

# %% [markdown]
# ### <p><strong>Overview:</strong><br>
# The <code>CAERecon</code> is a class designed to facilitate the training, evaluation, and visualization of a <strong>Convolutional Autoencoder (CAE)</strong> model. It handles the training loop, computes losses, performs model evaluations after each epoch, and enables visualization of reconstructions to monitor model progress. The class also provides methods to save and load the model at any point.</p>
# 
# ---
# 
# <h3>Constructor (<code>__init__</code>):</h3>
# <p>The constructor initializes key components for training, evaluation, and visualization:</p>
# <ul>
#   <li><code>model (nn.Module)</code>: The Autoencoder model to be trained.</li>
#   <li><code>train_loader (DataLoader)</code>: The training dataset loader.</li>
#   <li><code>test_loader (DataLoader)</code>: The test dataset loader.</li>
#   <li><code>lr (float)</code>: Learning rate for the optimizer (default is <code>0.001</code>).</li>
#   <li><code>num_epochs (int)</code>: Number of epochs for training (default is <code>20</code>).</li>
#   <li><code>device (str or None)</code>: Specifies the device for computation (e.g., 'cuda', 'mps', 'cpu'). It auto-detects if set to <code>None</code>.</li>
#   <li><code>imshow_func (function or None)</code>: An optional function for visualizing images (reconstructed outputs from the model). This allows for custom image visualization logic, if needed.</li>
# </ul>
# <p>The constructor sets up the model, loss function (<code>MSELoss</code>), optimizer (<code>Adam</code>), and prepares lists for storing training and test losses. It also prints a summary of the model.</p>
# 
# ---
# 
# <h3>Methods:</h3>
# 
# <h4>1. Training (<code>train</code>)</h4>
# <p><strong>Purpose:</strong> Trains the autoencoder model over a specified number of epochs.</p>
# <p><strong>Workflow:</strong> Iterates over training data, performing a forward pass, calculating loss, and updating model weights using backpropagation. After every epoch, the method prints the training loss and calls the <code>evaluate</code> method to assess the model on the test dataset.</p>
# <p><strong>Outputs:</strong> Prints the average training loss at the end of each epoch.</p>
# 
# <h4>2. Evaluation (<code>evaluate</code>)</h4>
# <p><strong>Purpose:</strong> Evaluates the trained model's performance on the test dataset after each epoch.</p>
# <p><strong>Workflow:</strong> The model is set to evaluation mode (<code>eval</code>), and predictions are made on the test set. The <strong>test loss</strong> is computed by comparing the model's outputs with the ground truth.</p>
# <p><strong>Outputs:</strong> Prints the test loss for the current epoch.</p>
# 
# <h4>3. Model Saving (<code>save_model</code>)</h4>
# <p><strong>Purpose:</strong> Saves the trained model to a file.</p>
# <p><strong>Path:</strong> The model is saved to the provided path (default is <code>/models/cae_model.pth</code>).</p>
# <p><strong>Outputs:</strong> Prints a message confirming the model has been saved to the specified path.</p>
# 
# <h4>4. Model Loading (<code>load_model</code>)</h4>
# <p><strong>Purpose:</strong> Loads a pre-trained model from a file.</p>
# <p><strong>Path:</strong> Loads the model from the specified path (default is <code>/models/cae_model.pth</code>).</p>
# <p><strong>Outputs:</strong> Prints a message confirming the model has been loaded from the specified path.</p>
# 
# <h4>5. Plotting Results (<code>plot_results</code>)</h4>
# <p><strong>Purpose:</strong> Plots the training and test losses over the course of training.</p>
# <p><strong>Workflow:</strong> After training, this method visualizes the losses for both training and test sets over all epochs.</p>
# <p><strong>Outputs:</strong> Displays a plot with two lines: one for <strong>training loss</strong> and one for <strong>test loss</strong>, enabling a comparison of performance.</p>
# 
# <h4>6. Visualization of Reconstructions (<code>visualize_reconstructions</code>)</h4>
# <p><strong>Purpose:</strong> Visualizes the <strong>original images</strong> alongside their <strong>reconstructed outputs</strong> from the trained model.</p>
# <p><strong>Workflow:</strong> The model is set to evaluation mode (<code>eval</code>). A batch of test images is passed through the model to obtain reconstructions. A few images (specified by <code>num_images</code>) are displayed, where the first image in each pair is the ground truth and the second is the reconstruction.</p>
# <p><strong>Outputs:</strong> Displays side-by-side visualizations of original and reconstructed images for comparison.</p>
# 
# ---
# 
# <h3>Example Usage:</h3>
# 
# ```python
# # Instantiate the CAERecon class
# trainer = CAERecon(model, train_loader, test_loader, lr=0.001, num_epochs=20, device='cuda')
# 
# # Start training
# trainer.train()
# 
# # After training, plot the training and test losses
# trainer.plot_results()
# 
# # Visualize the reconstructions from the test set
# trainer.visualize_reconstructions(num_images=5)
# ```
# 
# ---
# 
# <h3>Summary:</h3>
# <p>The <code>CAERecon</code> class provides an end-to-end solution for training a <strong>Convolutional Autoencoder (CAE)</strong> model. It includes methods for:</p>
# <ul>
#   <li>Training and loss calculation</li>
#   <li>Periodic evaluation and printing of test losses</li>
#   <li>Visualizing reconstructed images alongside ground truth</li>
#   <li>Saving and loading model weights</li>
# </ul>
# <p>This structure helps you monitor the model's progress at each epoch, assess performance, and visualize the model's reconstructions in a streamlined manner.</p>
# 
# ---
# 
# <h3>Notes:</h3>
# <ul>
#   <li>The class is designed to be flexible and can accept a custom image visualization function (<code>imshow_func</code>) for visualizing the model's reconstructions.</li>
#   <li>Loss values are tracked during training and evaluation for both training and test sets, enabling meaningful analysis of model performance over time.</li>
# </ul>

# %%
class CAERecon:
    def __init__(self, model, train_loader, test_loader, lr=0.001, num_epochs=20, device=None, imshow_func=None):
        self.name = "Convolutional Autoencoder (Reconstruction)"
        # ===================== YOUR CODE HERE =====================
        self.device=torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=model.to(self.device)
        self.train_loader=train_loader
        self.test_loader=test_loader
        self.criterion=nn.MSELoss()
        self.optimizer=optim.Adam(self.model.parameters(),lr=lr)
        self.num_epochs=num_epochs
        self.train_losses=[]
        self.test_losses=[]
        self.imshow_func=imshow_func
        # ===========================================================

    def train(self):
        # ===================== YOUR CODE HERE ======================
        for epoch in range(self.num_epochs):
            self.model.train()
            running_train_loss=0.0
            for images,_ in self.train_loader:
                images=images.to(self.device)
                self.optimizer.zero_grad()
                reconstructed_images=self.model(images)
                loss=self.criterion(reconstructed_images,images)
                loss.backward()
                self.optimizer.step()
                running_train_loss+=loss.item()
            average_train_loss=running_train_loss/len(self.train_loader)
            self.train_losses.append(average_train_loss)
            average_test_loss=self.evaluate(epoch,train=False)
            print(f"Epoch [{epoch+1}/{self.num_epochs}] | Train Loss: {average_train_loss:.6f} | Test Loss: {average_test_loss:.6f}")
        # =========================================================== 
        # raise NotImplementedError

    def evaluate(self, epoch, train=True):
        # ===================== YOUR CODE HERE ======================
        dataloader=self.train_loader if train else self.test_loader
        self.model.eval()
        running_loss=0.0
        with torch.no_grad():
            for images,_ in dataloader:
                images=images.to(self.device)
                reconstructed_images=self.model(images)
                loss=self.criterion(reconstructed_images,images)
                running_loss+=loss.item()
        average_loss=running_loss/len(dataloader)
        if train:
            if len(self.train_losses)==0:
                self.train_losses.append(average_loss)
            else:
                self.train_losses[-1]=average_loss
        else:
            self.test_losses.append(average_loss)
        return average_loss
        # =========================================================== 
        # raise NotImplementedError

    def save_model(self, path="/models/CAE_RECON.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to: {path}")

    def load_model(self, path="/models/CAE_RECON.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from: {path}")

    def plot_results(self):
        # ===================== YOUR CODE HERE ======================
        plt.figure(figsize=(8,5))
        plt.plot(self.train_losses,label='Train Loss')
        plt.plot(self.test_losses,label='Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title(self.name)
        plt.legend()
        plt.grid(True)
        plt.show()
        # ===========================================================
        # raise NotImplementedError

    def visualize_reconstructions(self, num_images=5):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        original_images,_=next(iter(self.test_loader))
        original_images=original_images[:num_images].to(self.device)
        with torch.no_grad():
            reconstructed_images=self.model(original_images)
        original_images=original_images.cpu()
        reconstructed_images=reconstructed_images.cpu()
        figure,axes=plt.subplots(num_images,2,figsize=(6,3*num_images))
        for i in range(num_images):
            original_image=np.transpose(original_images[i].numpy(),(1,2,0))
            reconstructed_image=np.transpose(reconstructed_images[i].numpy(),(1,2,0))
            axes[i,0].imshow(np.clip(original_image,0,1))
            axes[i,0].set_title('Original')
            axes[i,0].axis('off')
            axes[i,1].imshow(np.clip(reconstructed_image,0,1))
            axes[i,1].set_title('Reconstructed')
            axes[i,1].axis('off')
        plt.tight_layout()
        plt.show()
        # ===========================================================
        # raise NotImplementedError
        
    def create_dataset(self):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        reconstructed_images_list=[]
        labels_list=[]
        with torch.no_grad():
            for images,labels in self.test_loader:
                images=images.to(self.device)
                reconstructed_images=self.model(images).cpu()
                reconstructed_images_list.append(reconstructed_images)
                labels_list.append(labels)
        reconstructed_images_tensor=torch.cat(reconstructed_images_list,dim=0)
        labels_tensor=torch.cat(labels_list,dim=0)
        reconstructed_dataset=torch.utils.data.TensorDataset(reconstructed_images_tensor,labels_tensor)
        reconstructed_dataloader=torch.utils.data.DataLoader(reconstructed_dataset,batch_size=self.test_loader.batch_size,shuffle=False)
        return reconstructed_dataloader
        # =========================================================== 
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Model Setup | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
CAE_RECON_Model = ConvolutionalAutoencoderRecon()
CAE_RECON_Trainer = CAERecon(CAE_RECON_Model,CIFAR_10_trainloader,CIFAR_10_testloader,lr=LEARNING_RATE,num_epochs=EPOCHS,device=device,imshow_func=imshow)


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Training | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CAE_RECON_Trainer.train()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Plot Results | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CAE_RECON_Trainer.plot_results()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Visualize Results | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CAE_RECON_Trainer.visualize_reconstructions(num_images=5)
# ===========================================================
# raise NotImplementedError
# Update Overall_Results dictionary with actual values after training and evaluation
Overall_Results["Task 2"] = {
    "Train Loss (Last Epoch)": float(CAE_RECON_Trainer.train_losses[-1]),
    "Test Loss (Last Epoch)": float(CAE_RECON_Trainer.test_losses[-1]),
    "Train Loss (Minimum)": float(min(CAE_RECON_Trainer.train_losses)),
    "Test Loss (Minimum)": float(min(CAE_RECON_Trainer.test_losses)),
}


# %% [markdown]
# <hr>
# 
# ## <h1 style="text-align: left;"><b>Task 3: Linear Autoencoder Denoising | <span style="color: #9370DB;">MNIST</span></b></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">Linear Autoencoder</span></h1>
# 
# <hr>

# %%
class LinearAutoencoderDenoise(nn.Module):
    def __init__(self):
        super(LinearAutoencoderDenoise, self).__init__()
        # ===================== YOUR CODE HERE =====================
        self.encoder = nn.Sequential(nn.Linear(28*28,256),nn.ReLU(),nn.Linear(256,64),nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(64,256),nn.ReLU(),nn.Linear(256,28*28))
        # ===========================================================
        
    def forward(self, x):
        # ===================== YOUR CODE HERE =====================
        flattened_input=x.view(x.size(0),-1)
        latent_representation=self.encoder(flattened_input)
        reconstructed_flattened=self.decoder(latent_representation)
        x = reconstructed_flattened.view(-1,1,28,28)
        # ===========================================================
        return x


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">LAEDenoise</span></h1>
# 
# <hr>

# %%
class LAEDenoise:
    def __init__(self, model, train_loader, test_loader, lr=0.001, num_epochs=20, device=None, imshow_func=None):
        self.name = "Linear Autoencoder (Denoising)"
        # ===================== YOUR CODE HERE =====================
        self.device=torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=model.to(self.device)
        self.train_loader=train_loader
        self.test_loader=test_loader
        self.noisy_target_trainset=torchvision.datasets.MNIST(root='./dataset',train=True,download=True,transform=transform_noisy)
        self.noisy_target_testset=torchvision.datasets.MNIST(root='./dataset',train=False,download=True,transform=transform_noisy)
        self.noisy_target_train_loader=torch.utils.data.DataLoader(self.noisy_target_trainset,batch_size=train_loader.batch_size,shuffle=False,num_workers=2)
        self.noisy_target_test_loader=torch.utils.data.DataLoader(self.noisy_target_testset,batch_size=test_loader.batch_size,shuffle=False,num_workers=2)
        self.criterion=nn.MSELoss()
        self.optimizer=optim.Adam(self.model.parameters(),lr=lr)
        self.num_epochs=num_epochs
        self.train_losses=[]
        self.test_losses=[]
        self.imshow_func=imshow_func
        # ===========================================================

    def train(self):
        # ===================== YOUR CODE HERE ======================
        for epoch in range(self.num_epochs):
            self.model.train()
            running_train_loss=0.0
            for (noisy_images,_),(noisy_targets,_) in zip(self.train_loader,self.noisy_target_train_loader):
                noisy_images=noisy_images.to(self.device)
                noisy_targets=noisy_targets.to(self.device)
                self.optimizer.zero_grad()
                denoised_images=self.model(noisy_images)
                loss=self.criterion(denoised_images,noisy_targets)
                loss.backward()
                self.optimizer.step()
                running_train_loss+=loss.item()
            average_train_loss=running_train_loss/len(self.train_loader)
            self.train_losses.append(average_train_loss)
            average_test_loss=self.evaluate(epoch,train=False)
            print(f"Epoch [{epoch+1}/{self.num_epochs}] | Train Loss: {average_train_loss:.6f} | Test Loss: {average_test_loss:.6f}")
        # =========================================================== 
        # raise NotImplementedError

    def evaluate(self, epoch, train=True):
        # ===================== YOUR CODE HERE ======================
        noisy_loader=self.train_loader if train else self.test_loader
        target_loader=self.noisy_target_train_loader if train else self.noisy_target_test_loader
        self.model.eval()
        running_loss=0.0
        with torch.no_grad():
            for (noisy_images,_),(noisy_targets,_) in zip(noisy_loader,target_loader):
                noisy_images=noisy_images.to(self.device)
                noisy_targets=noisy_targets.to(self.device)
                denoised_images=self.model(noisy_images)
                loss=self.criterion(denoised_images,noisy_targets)
                running_loss+=loss.item()
        average_loss=running_loss/len(noisy_loader)
        if train:
            if len(self.train_losses)==0:
                self.train_losses.append(average_loss)
            else:
                self.train_losses[-1]=average_loss
        else:
            self.test_losses.append(average_loss)
        return average_loss
        # =========================================================== 
        # raise NotImplementedError

    def save_model(self, path="/models/LAE_DENOISE.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to: {path}")

    def load_model(self, path="/models/LAE_DENOISE.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from: {path}")

    def plot_results(self):
        # ===================== YOUR CODE HERE =====================
        plt.figure(figsize=(8,5))
        plt.plot(self.train_losses,label='Train Loss')
        plt.plot(self.test_losses,label='Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title(self.name)
        plt.legend()
        plt.grid(True)
        plt.show()
        # ===========================================================
        # raise NotImplementedError

    def visualize_denoising(self, num_images=5):
        # ===================== YOUR CODE HERE =====================
        self.model.eval()
        noisy_images,_=next(iter(self.test_loader))
        noisy_images=noisy_images[:num_images].to(self.device)
        with torch.no_grad():
            denoised_images=self.model(noisy_images)
        noisy_images=noisy_images.cpu()
        denoised_images=denoised_images.cpu()
        figure,axes=plt.subplots(num_images,2,figsize=(6,3*num_images))
        for i in range(num_images):
            axes[i,0].imshow(noisy_images[i,0],cmap='gray')
            axes[i,0].set_title('Noisy')
            axes[i,0].axis('off')
            axes[i,1].imshow(denoised_images[i,0],cmap='gray')
            axes[i,1].set_title('Denoised')
            axes[i,1].axis('off')
        plt.tight_layout()
        plt.show()
        # ===========================================================
        # raise NotImplementedError
        
    def create_dataset(self):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        denoised_images_list=[]
        labels_list=[]
        with torch.no_grad():
            for noisy_images,labels in self.test_loader:
                noisy_images=noisy_images.to(self.device)
                denoised_images=self.model(noisy_images).cpu()
                denoised_images_list.append(denoised_images)
                labels_list.append(labels)
        denoised_images_tensor=torch.cat(denoised_images_list,dim=0)
        labels_tensor=torch.cat(labels_list,dim=0)
        denoised_dataset=torch.utils.data.TensorDataset(denoised_images_tensor,labels_tensor)
        denoised_dataloader=torch.utils.data.DataLoader(denoised_dataset,batch_size=self.test_loader.batch_size,shuffle=False)
        return denoised_dataloader
        # =========================================================== 
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Model Setup | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
LAE_DENOISE_Model = LinearAutoencoderDenoise()
LAE_DENOISE_Trainer = LAEDenoise(LAE_DENOISE_Model,MNIST_trainloader_noisy,MNIST_testloader_noisy,lr=LEARNING_RATE,num_epochs=EPOCHS,device=device,imshow_func=imshow)


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Training | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
LAE_DENOISE_Trainer.train()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Plot Results | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
LAE_DENOISE_Trainer.plot_results()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Visualize Results | <span style="color: #9370DB;">LAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
LAE_DENOISE_Trainer.visualize_denoising(num_images=5)
# ===========================================================
# raise NotImplementedError
# Update Overall_Results dictionary with actual values after training and evaluation
Overall_Results["Task 3"] = {
    "Train Loss (Last Epoch)": float(LAE_DENOISE_Trainer.train_losses[-1]),
    "Test Loss (Last Epoch)": float(LAE_DENOISE_Trainer.test_losses[-1]),
    "Train Loss (Minimum)": float(min(LAE_DENOISE_Trainer.train_losses)),
    "Test Loss (Minimum)": float(min(LAE_DENOISE_Trainer.test_losses)),
}


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Task 3 | <span style="color: #9370DB;">End</span></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ## <h1 style="text-align: left;"><b>Task 4: Convolutional Autoencoder Denoising | <span style="color: #9370DB;">MNIST</span></b></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">Convolutional AutoEncoder</span></h1>
# 
# <hr>

# %%
class ConvolutionalAutoencoderDenoise(nn.Module):
    def __init__(self):
        super(ConvolutionalAutoencoderDenoise, self).__init__()
        # ===================== YOUR CODE HERE ======================
        self.encoder=nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )
        self.decoder=nn.Sequential(
            nn.ConvTranspose2d(32,16,2,stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(16,1,2,stride=2),
            nn.Sigmoid()
        )
        # =========================================================== 
        # raise NotImplementedError
        
    def forward(self, x):
        # ===================== YOUR CODE HERE ======================
        encoded_features=self.encoder(x)
        denoised_images=self.decoder(encoded_features)
        # =========================================================== 
        return denoised_images
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">CAEDenoise</span></h1>
# 
# <hr>

# %%
class CAEDenoise:
    def __init__(self, model, train_loader, test_loader, lr=0.001, num_epochs=20, device=None, imshow_func=None):
        self.name = "Convolutional Autoencoder (Denoising)"
        # ===================== YOUR CODE HERE ======================
        self.device=torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=model.to(self.device)
        self.train_loader=train_loader
        self.test_loader=test_loader
        self.noisy_target_trainset=torchvision.datasets.MNIST(root='./dataset',train=True,download=True,transform=transform_noisy)
        self.noisy_target_testset=torchvision.datasets.MNIST(root='./dataset',train=False,download=True,transform=transform_noisy)
        self.noisy_target_train_loader=torch.utils.data.DataLoader(self.noisy_target_trainset,batch_size=train_loader.batch_size,shuffle=False,num_workers=2)
        self.noisy_target_test_loader=torch.utils.data.DataLoader(self.noisy_target_testset,batch_size=test_loader.batch_size,shuffle=False,num_workers=2)
        self.criterion=nn.MSELoss()
        self.optimizer=optim.Adam(self.model.parameters(),lr=lr)
        self.num_epochs=num_epochs
        self.train_losses=[]
        self.test_losses=[]
        self.imshow_func=imshow_func
        # =========================================================== 
        # raise NotImplementedError

    def train(self):
        # ===================== YOUR CODE HERE ======================
        for epoch in range(self.num_epochs):
            self.model.train()
            running_train_loss=0.0
            for (noisy_images,_),(noisy_targets,_) in zip(self.train_loader,self.noisy_target_train_loader):
                noisy_images=noisy_images.to(self.device)
                noisy_targets=noisy_targets.to(self.device)
                self.optimizer.zero_grad()
                denoised_images=self.model(noisy_images)
                loss=self.criterion(denoised_images,noisy_targets)
                loss.backward()
                self.optimizer.step()
                running_train_loss+=loss.item()
            average_train_loss=running_train_loss/len(self.train_loader)
            self.train_losses.append(average_train_loss)
            average_test_loss=self.evaluate(epoch,train=False)
            print(f"Epoch [{epoch+1}/{self.num_epochs}] | Train Loss: {average_train_loss:.6f} | Test Loss: {average_test_loss:.6f}")
        # =========================================================== 
        # raise NotImplementedError

    def evaluate(self, epoch, train=True):
        # ===================== YOUR CODE HERE ======================
        noisy_loader=self.train_loader if train else self.test_loader
        target_loader=self.noisy_target_train_loader if train else self.noisy_target_test_loader
        self.model.eval()
        running_loss=0.0
        with torch.no_grad():
            for (noisy_images,_),(noisy_targets,_) in zip(noisy_loader,target_loader):
                noisy_images=noisy_images.to(self.device)
                noisy_targets=noisy_targets.to(self.device)
                denoised_images=self.model(noisy_images)
                loss=self.criterion(denoised_images,noisy_targets)
                running_loss+=loss.item()
        average_loss=running_loss/len(noisy_loader)
        if train:
            if len(self.train_losses)==0:
                self.train_losses.append(average_loss)
            else:
                self.train_losses[-1]=average_loss
        else:
            self.test_losses.append(average_loss)
        return average_loss
        # =========================================================== 
        # raise NotImplementedError

    def save_model(self, path="/models/CAE_DENOISE.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to: {path}")

    def load_model(self, path="/models/CAE_DENOISE.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from: {path}")

    def plot_results(self):
        # ===================== YOUR CODE HERE =====================
        plt.figure(figsize=(8,5))
        plt.plot(self.train_losses,label='Train Loss')
        plt.plot(self.test_losses,label='Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title(self.name)
        plt.legend()
        plt.grid(True)
        plt.show()
        # ===========================================================
        # raise NotImplementedError

    def visualize_denoising(self, num_images=5):
        # ===================== YOUR CODE HERE =====================
        self.model.eval()
        noisy_images,_=next(iter(self.test_loader))
        noisy_images=noisy_images[:num_images].to(self.device)
        with torch.no_grad():
            denoised_images=self.model(noisy_images)
        noisy_images=noisy_images.cpu()
        denoised_images=denoised_images.cpu()
        figure,axes=plt.subplots(num_images,2,figsize=(6,3*num_images))
        for i in range(num_images):
            axes[i,0].imshow(noisy_images[i,0],cmap='gray')
            axes[i,0].set_title('Noisy')
            axes[i,0].axis('off')
            axes[i,1].imshow(denoised_images[i,0],cmap='gray')
            axes[i,1].set_title('Denoised')
            axes[i,1].axis('off')
        plt.tight_layout()
        plt.show()
        # ===========================================================
        # raise NotImplementedError
        
    def create_dataset(self):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        denoised_images_list=[]
        labels_list=[]
        with torch.no_grad():
            for noisy_images,labels in self.test_loader:
                noisy_images=noisy_images.to(self.device)
                denoised_images=self.model(noisy_images).cpu()
                denoised_images_list.append(denoised_images)
                labels_list.append(labels)
        denoised_images_tensor=torch.cat(denoised_images_list,dim=0)
        labels_tensor=torch.cat(labels_list,dim=0)
        denoised_dataset=torch.utils.data.TensorDataset(denoised_images_tensor,labels_tensor)
        denoised_dataloader=torch.utils.data.DataLoader(denoised_dataset,batch_size=self.test_loader.batch_size,shuffle=False)
        return denoised_dataloader
        # =========================================================== 
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Model Setup | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
CAE_DENOISE_Model = ConvolutionalAutoencoderDenoise()
CAE_DENOISE_Trainer = CAEDenoise(CAE_DENOISE_Model,MNIST_trainloader_noisy,MNIST_testloader_noisy,lr=LEARNING_RATE,num_epochs=EPOCHS,device=device,imshow_func=imshow)


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Training | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CAE_DENOISE_Trainer.train()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Plot Results | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CAE_DENOISE_Trainer.plot_results()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Visualize Results | <span style="color: #9370DB;">CAE</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CAE_DENOISE_Trainer.visualize_denoising(num_images=5)
# ===========================================================
# raise NotImplementedError
# Update Overall_Results dictionary with actual values after training and evaluation
Overall_Results["Task 4"] = {
    "Train Loss (Last Epoch)": float(CAE_DENOISE_Trainer.train_losses[-1]),
    "Test Loss (Last Epoch)": float(CAE_DENOISE_Trainer.test_losses[-1]),
    "Train Loss (Minimum)": float(min(CAE_DENOISE_Trainer.train_losses)),
    "Test Loss (Minimum)": float(min(CAE_DENOISE_Trainer.test_losses)),
}


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Task 4 | <span style="color: #9370DB;">End</span></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ## <h1 style="text-align: left;"><b>Task 5: Image Classification (Reconstruction) | <span style="color: #9370DB;">CIFAR</span></b></h1>
# 
# <hr>

# %% [markdown]
# ### <h2>1. CIFAR-10 Data Preparation:</h2>
# 
# <ul>
#     <li><b>Original Data:</b> Use the original CIFAR-10 dataset.</li>
#     <li><b>LAE Recon Data:</b> Feed the CIFAR-10 images through the LAE model to obtain the reconstructed images.</li>
#     <li><b>CAE Recon Data:</b> Feed the CIFAR-10 images through the CAE model to obtain the reconstructed images.</li>
# </ul>
# 
# <hr>
# 
# <h2>2. Classification Model:</h2>
# 
# <p>The task requires training a classifier on the following datasets:</p>
# <ul>
#     <li><b>Original CIFAR-10:</b> Directly train a classifier on the original CIFAR-10 dataset.</li>
# </ul>
# 
# <hr>
# 
# <h2>3. Evaluation Metrics:</h2>
# 
# <p>The following metrics should be used to evaluate and compare the performance of the classifier on each test dataset:</p>
# 
# <ul>
#     <li><b>Accuracy:</b> Percentage of correct classifications.</li>
#     <li><b>Precision:</b> The proportion of positive identifications that were actually correct.</li>
#     <li><b>Recall:</b> The proportion of actual positives that were correctly identified.</li>
#     <li><b>F1-Score:</b> The harmonic mean of precision and recall, providing a balance between them.</li>
# </ul>
# 
# <hr>
# 
# <h2>4. Comparison:</h2>
# 
# <p>For comparison:</p>
# 
# <ul>
#     <li><b>Accuracy Comparison:</b> Compare the classification accuracy for the original data, LAE recon, and CAE recon.</li>
#     <li><b>Confusion Matrices:</b> Plot confusion matrices for each classifier to visualize how the model performs across the different classes.</li>
# </ul>
# 
# <hr>
# 
# <h2>5. Analysis:</h2>
# 
# <ul>
#     <li><b>Feature Retention:</b> Analyze how well the LAE and CAE models preserve features of the original data during reconstruction.</li>
#     <li><b>Impact of Reconstruction:</b> Determine the impact of reconstruction on classification accuracy and model performance.</li>
#     <li><b>Best Reconstruction Model:</b> Conclude which reconstruction model (LAE or CAE) preserves the original data's classification features better.</li>
# </ul>
# 
# <hr>
# 
# <h2>6. Visualization:</h2>
# 
# <ul>
#     <li><b>Plot Metrics:</b> Plot the evaluation metrics (accuracy, precision, recall, F1-score) for each dataset to visualize performance differences.</li>
# </ul>

# %%
# ================== Create Datasets ==================
LAERecon_dataloader = LAE_RECON_Trainer.create_dataset()
CAERecon_dataloader = CAE_RECON_Trainer.create_dataset()


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;"> Class | <span style="color: #9370DB;">Convolutional Neural Network Recon</span></h1>
# 
# <hr>

# %%


class CNNRecon(nn.Module):
    def __init__(self):
        super(CNNRecon, self).__init__()
        # ===================== UPDATED ARCHITECTURE ======================

        self.convolution1=nn.Conv2d(3,32,3,padding=1)
        self.batchnorm1=nn.BatchNorm2d(32)
        self.convolution1b=nn.Conv2d(32,32,3,padding=1)
        self.batchnorm1b = nn.BatchNorm2d(32)
        self.convolution2=nn.Conv2d(32,64,3,padding=1)
        self.batchnorm2=nn.BatchNorm2d(64)
        self.convolution2b=nn.Conv2d(64,64,3,padding=1)
        self.batchnorm2b=nn.BatchNorm2d(64)
        self.max_pool=nn.MaxPool2d(2,2)
        self.dropout=nn.Dropout(0.3)
        self.fcnn1=nn.Linear(64*8*8,256)
        self.fcnn2=nn.Linear(256,10)
        self.relu=nn.ReLU(inplace=True)

        # ================================================================

    def forward(self, x):
        # ===================== FORWARD PASS ======================

        x=self.relu(self.batchnorm1(self.convolution1(x)))
        x=self.relu(self.batchnorm1b(self.convolution1b(x)))
        x=self.max_pool(x)
        x=self.relu(self.batchnorm2(self.convolution2(x)))
        x=self.relu(self.batchnorm2b(self.convolution2b(x)))
        x=self.max_pool(x)
        x=x.view(x.size(0), -1)
        x=self.relu(self.fcnn1(x))
        x=self.dropout(x)
        logits=self.fcnn2(x)

        # =========================================================
        return logits

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;"> Class | <span style="color: #9370DB;">CNN Classifier Recon</span></h1>
# 
# <hr>

# %%
class CNNClassifierRecon:
    def __init__(self, model, train_loader, test_loader, LAERecon_loader, CAERecon_loader, lr=0.001, num_epochs=20, device=None):
        self.name = "CNN Classifier Reconstruction"
        # ===================== YOUR CODE HERE ======================
        self.device=torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=model.to(self.device)
        self.train_loader=train_loader
        self.test_loader=test_loader
        self.LAERecon_loader=LAERecon_loader
        self.CAERecon_loader=CAERecon_loader
        self.criterion=nn.CrossEntropyLoss()
        self.optimizer=optim.Adam(self.model.parameters(),lr=lr)
        self.num_epochs=num_epochs
        self.train_losses=[]
        self.train_accuracies=[]
        self.test_losses=[]
        self.test_accuracies=[]
        # =========================================================== 
        # raise NotImplementedError
    
    def train(self):
        # ===================== YOUR CODE HERE ======================
        for epoch in range(self.num_epochs):
            self.model.train()
            running_train_loss=0.0
            total_correct_predictions=0
            total_samples=0
            for images,labels in self.train_loader:
                images=images.to(self.device)
                labels=labels.to(self.device)
                self.optimizer.zero_grad()
                logits=self.model(images)
                loss=self.criterion(logits,labels)
                loss.backward()
                self.optimizer.step()
                running_train_loss+=loss.item()
                predicted_labels=torch.argmax(logits,dim=1)
                total_correct_predictions+=(predicted_labels==labels).sum().item()
                total_samples+=labels.size(0)
            average_train_loss=running_train_loss/len(self.train_loader)
            train_accuracy=100.0*total_correct_predictions/total_samples
            self.train_losses.append(average_train_loss)
            self.train_accuracies.append(train_accuracy)
            original_test_metrics=self.evaluate(self.test_loader,print_results=False,epoch=epoch)
            self.test_losses.append(original_test_metrics['loss'])
            self.test_accuracies.append(original_test_metrics['accuracy'])
            print(f"Epoch [{epoch+1}/{self.num_epochs}] | Train Loss: {average_train_loss:.6f} | Train Acc: {train_accuracy:.2f}% | Test Loss: {original_test_metrics['loss']:.6f} | Test Acc: {original_test_metrics['accuracy']:.2f}%")
        # =========================================================== 
        # raise NotImplementedError

    def evaluate(self, dataloader, print_results=True, epoch=None):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        running_loss=0.0
        all_predictions=[]
        all_labels=[]
        with torch.no_grad():
            for images,labels in dataloader:
                images=images.to(self.device)
                labels=labels.to(self.device)
                logits=self.model(images)
                loss=self.criterion(logits,labels)
                running_loss+=loss.item()
                predicted_labels=torch.argmax(logits,dim=1)
                all_predictions.extend(predicted_labels.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        average_loss=running_loss/len(dataloader)
        all_predictions=np.array(all_predictions)
        all_labels=np.array(all_labels)
        accuracy=100.0*np.mean(all_predictions==all_labels)
        confusion_mat=confusion_matrix(all_labels,all_predictions,labels=list(range(10)))
        epsilon=1e-12
        true_positive=np.diag(confusion_mat)
        false_positive=np.sum(confusion_mat,axis=0)-true_positive
        false_negative=np.sum(confusion_mat,axis=1)-true_positive
        class_precision=true_positive/(true_positive+false_positive+epsilon)
        class_recall=true_positive/(true_positive+false_negative+epsilon)
        class_f1=(2*class_precision*class_recall)/(class_precision+class_recall+epsilon)
        precision=float(np.mean(class_precision))
        recall=float(np.mean(class_recall))
        f1_score=float(np.mean(class_f1))
        metrics={'loss':float(average_loss),'accuracy':float(accuracy),'precision':precision,'recall':recall,'f1_score':f1_score,'confusion_matrix':confusion_mat}
        if print_results:
            print(f"Loss: {average_loss:.6f}")
            print(f"Accuracy: {accuracy:.2f}%")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1_score:.4f}")
            plt.figure(figsize=(8,6))
            sns.heatmap(confusion_mat,annot=True,fmt='d',cmap='Blues')
            plt.title('Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.show()
        return metrics
        # =========================================================== 
        # raise NotImplementedError
    
    def save_model(self, path="CNN_RECON.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path="CNN_RECON.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from {path}")


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Model Setup | <span style="color: #9370DB;">CNN Classifier Recon</span></h1>
# 
# <hr>

# %%
CNN_RECON_Model = CNNRecon()
CNN_CLASSIFIER_RECON_Trainer = CNNClassifierRecon(CNN_RECON_Model,CIFAR_10_trainloader,CIFAR_10_testloader,LAERecon_dataloader,CAERecon_dataloader,lr=LEARNING_RATE,num_epochs=EPOCHS,device=device)


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Training | <span style="color: #9370DB;">CNN Classifier Recon</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CNN_CLASSIFIER_RECON_Trainer.train()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Results | <span style="color: #9370DB;">CNN Classifier Recon</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
metrics_original=CNN_CLASSIFIER_RECON_Trainer.evaluate(CIFAR_10_testloader,print_results=True)
metrics_lae_recon=CNN_CLASSIFIER_RECON_Trainer.evaluate(LAERecon_dataloader,print_results=True)
metrics_cae_recon=CNN_CLASSIFIER_RECON_Trainer.evaluate(CAERecon_dataloader,print_results=True)
# ===========================================================
# raise NotImplementedError
# Update Overall_Results dictionary with actual values after training and evaluation
Overall_Results["Task 5"] = {
    "Train Loss (Last Epoch)": float(CNN_CLASSIFIER_RECON_Trainer.train_losses[-1]),
    "Train Accuracy (Last Epoch)": float(CNN_CLASSIFIER_RECON_Trainer.train_accuracies[-1]),
    "Test Loss (Original Dataset)": float(metrics_original['loss']),
    "Test Accuracy (Original Dataset)": float(metrics_original['accuracy']),
    "Test Precision (Original Dataset)": float(metrics_original['precision']),
    "Test Recall (Original Dataset)": float(metrics_original['recall']),
    "Test F1 Score (Original Dataset)": float(metrics_original['f1_score']),
    "Test Loss (LAERecon Dataset)": float(metrics_lae_recon['loss']),
    "Test Accuracy (LAERecon Dataset)": float(metrics_lae_recon['accuracy']),
    "Test Precision (LAERecon Dataset)": float(metrics_lae_recon['precision']),
    "Test Recall (LAERecon Dataset)": float(metrics_lae_recon['recall']),
    "Test F1 Score (LAERecon Dataset)": float(metrics_lae_recon['f1_score']),
    "Test Loss (CAERecon Dataset)": float(metrics_cae_recon['loss']),
    "Test Accuracy (CAERecon Dataset)": float(metrics_cae_recon['accuracy']),
    "Test Precision (CAERecon Dataset)": float(metrics_cae_recon['precision']),
    "Test Recall (CAERecon Dataset)": float(metrics_cae_recon['recall']),
    "Test F1 Score (CAERecon Dataset)": float(metrics_cae_recon['f1_score'])
}


# %% [markdown]
# 1st confusion matrix is the origional dataset
# 2nd confusion matrix is the LAE recon
# 3rd confusion matrix is the CAE recon
# 

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Analysis | <span style="color: #9370DB;">CNN Classifier Recon</span></h1>
# 
# <hr>
# 
# **Answer here:**
# From the results, it’s clear that reconstruction has a strong impact on classification performance as the classifier trained on the original CIFAR-10 images performs the best achieving about 78% accuracy with balanced precision,recall,andF1-score,and its confusion matrix shows a strong diagonal pattern,meaning most classes are being correctly identified. Once the images are reconstructed,however,performance drops noticeably. The LAE reconstruction performs the worst, with accuracy falling to around 24%, and the confusion matrix shows widespread misclassification across nearly all classes suggesting that the linear autoencoder fails to preserve important spatial structure and fine-grained details likely because fully connected layers do not maintain the spatial relationships that are crucial for image understanding. The CAE reconstruction performs significantly better than LAE reaching about 47% accuracy. Its confusion matrix still shows some diagonal dominance, indicating that it retains a meaningful portion of class-specific features, even though performance is still far below the original dataset. This difference makes sense since convolutional layers are designed to capture local patterns like edges and textures, which are essential for distinguishing between object classes. Overall, both reconstruction methods degrade classification performance compared to the original images, but the CAE clearly preserves more discriminative information than the LAE and is therefore the stronger reconstruction model in this experiment.
# <hr> 

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Task 5 | <span style="color: #9370DB;">End</span></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ## <h1 style="text-align: left;"><b>Task 6: Image Classification (Denoising) | <span style="color: #9370DB;">MNIST</span></b></h1>
# 
# <hr>

# %% [markdown]
# ### <h2>1. MNIST Data Preparation:</h2>
# 
# <ul>
#     <li><b>Original Data:</b> Use the original MNIST dataset.</li>
#     <li><b>LAE Denoised Data:</b> Pass the noisy MNIST images through the LAE model to obtain the denoised images.</li>
#     <li><b>CAE Denoised Data:</b> Pass the noisy MNIST images through the CAE model to obtain the denoised images.</li>
# </ul>
# 
# <hr>
# 
# <h2>2. Classification Model:</h2>
# 
# <p>The task requires training a classifier on the following datasets:</p>
# <ul>
#     <li><b>Original MNIST:</b> Train a classifier on the original MNIST dataset.</li>
# </ul>
# 
# <hr>
# 
# <h2>3. Evaluation Metrics:</h2>
# 
# <p>The following metrics should be used to evaluate and compare the performance of the classifier on each test dataset:</p>
# 
# <ul>
#     <li><b>Accuracy:</b> Percentage of correct classifications.</li>
#     <li><b>Precision:</b> The proportion of positive identifications that were actually correct.</li>
#     <li><b>Recall:</b> The proportion of actual positives that were correctly identified.</li>
#     <li><b>F1-Score:</b> The harmonic mean of precision and recall, providing a balance between them.</li>
# </ul>
# 
# <hr>
# 
# <h2>4. Comparison:</h2>
# 
# <p>For comparison:</p>
# 
# <ul>
#     <li><b>Accuracy Comparison:</b> Compare the classification accuracy for the original data, LAE denoised, and CAE denoised images.</li>
#     <li><b>Confusion Matrices:</b> Plot confusion matrices for each classifier to visualize how the model performs across different classes.</li>
# </ul>
# 
# <hr>
# 
# <h2>5. Analysis:</h2>
# 
# <ul>
#     <li><b>Noise Reduction Effectiveness:</b> Analyze how well the LAE and CAE models remove noise while retaining key features.</li>
#     <li><b>Impact of Denoising:</b> Determine the impact of denoising on classification accuracy and model performance.</li>
#     <li><b>Best Denoising Model:</b> Conclude which denoising model (LAE or CAE) preserves the original data's classification features better.</li>
# </ul>
# 
# <hr>
# 
# <h2>6. Visualization:</h2>
# 
# <ul>
#     <li><b>Plot Metrics:</b> Plot the evaluation metrics (accuracy, precision, recall, F1-score) for each dataset to visualize performance differences.</li>
# </ul>
# 

# %%
# ================== Create Datasets ==================
LAEDenoise_dataloader = LAE_DENOISE_Trainer.create_dataset()
CAEDenoise_dataloader = CAE_DENOISE_Trainer.create_dataset()


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;"> Class | <span style="color: #9370DB;">Convolutional Neural Network Denoising</span></h1>
# 
# <hr>

# %%
class CNNDenoise(nn.Module):
    def __init__(self):
        super(CNNDenoise, self).__init__()
        # ===================== YOUR CODE HERE ======================
        self.convolution1=nn.Conv2d(1,32,3,padding=1)
        self.batchnorm1=nn.BatchNorm2d(32)
        self.convolution2=nn.Conv2d(32,64,3,padding=1)
        self.batchnorm2=nn.BatchNorm2d(64)
        self.max_pool=nn.MaxPool2d(2,2)
        self.dropout=nn.Dropout(0.5)
        self.fcnn1=nn.Linear(64*7*7,128)
        self.fcnn2=nn.Linear(128,10)
        self.relu=nn.ReLU()
        # =========================================================== 
        # raise NotImplementedError
        
    def forward(self, x):
        # ===================== YOUR CODE HERE ======================
        convolution1_output=self.convolution1(x)
        batchnorm1_output=self.batchnorm1(convolution1_output)
        relu1_output=self.relu(batchnorm1_output)
        maxpool1_output=self.max_pool(relu1_output)

        convolution2_output=self.convolution2(maxpool1_output)
        batchnorm2_output=self.batchnorm2(convolution2_output)
        relu2_output=self.relu(batchnorm2_output)
        maxpool2_output=self.max_pool(relu2_output)

        flattened_output=maxpool2_output.view(maxpool2_output.size(0),-1)
        fcnn1_output=self.fcnn1(flattened_output)
        relu3_output=self.relu(fcnn1_output)
        dropout_output=self.dropout(relu3_output)
        logits=self.fcnn2(dropout_output)
        # =========================================================== 
        return logits
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">CNN Classifier Denoising</span></h1>
# 
# <hr>

# %%
class CNNClassifierDenoise:
    def __init__(self, model, train_loader, test_loader, LAEDenoise_loader, CAEDenoise_loader, lr=0.001, num_epochs=20, device=None):
        self.name = "CNN Classifier Denoising"
        # ===================== YOUR CODE HERE ======================
        self.device=torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=model.to(self.device)
        self.train_loader=train_loader
        self.test_loader=test_loader
        self.LAEDenoise_loader=LAEDenoise_loader
        self.CAEDenoise_loader=CAEDenoise_loader
        self.criterion=nn.CrossEntropyLoss()
        self.optimizer=optim.Adam(self.model.parameters(),lr=lr)
        self.num_epochs=num_epochs
        self.train_losses=[]
        self.train_accuracies=[]
        self.test_losses=[]
        self.test_accuracies=[]
        # =========================================================== 
        # raise NotImplementedError
    
    def train(self):
        # ===================== YOUR CODE HERE ======================
        for epoch in range(self.num_epochs):
            self.model.train()
            running_train_loss=0.0
            total_correct_predictions=0
            total_samples=0
            for images,labels in self.train_loader:
                images=images.to(self.device)
                labels=labels.to(self.device)
                self.optimizer.zero_grad()
                logits=self.model(images)
                loss=self.criterion(logits,labels)
                loss.backward()
                self.optimizer.step()
                running_train_loss+=loss.item()
                predicted_labels=torch.argmax(logits,dim=1)
                total_correct_predictions+=(predicted_labels==labels).sum().item()
                total_samples+=labels.size(0)
            average_train_loss=running_train_loss/len(self.train_loader)
            train_accuracy=100.0*total_correct_predictions/total_samples
            self.train_losses.append(average_train_loss)
            self.train_accuracies.append(train_accuracy)
            original_test_metrics=self.evaluate(self.test_loader,print_results=False,epoch=epoch)
            self.test_losses.append(original_test_metrics['loss'])
            self.test_accuracies.append(original_test_metrics['accuracy'])
            print(f"Epoch [{epoch+1}/{self.num_epochs}] | Train Loss: {average_train_loss:.6f} | Train Acc: {train_accuracy:.2f}% | Test Loss: {original_test_metrics['loss']:.6f} | Test Acc: {original_test_metrics['accuracy']:.2f}%")
        # =========================================================== 
        # raise NotImplementedError
    
    def evaluate(self, dataloader, print_results=True, epoch=None):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        running_loss=0.0
        all_predictions=[]
        all_labels=[]
        with torch.no_grad():
            for images,labels in dataloader:
                images=images.to(self.device)
                labels=labels.to(self.device)
                logits=self.model(images)
                loss=self.criterion(logits,labels)
                running_loss+=loss.item()
                predicted_labels=torch.argmax(logits,dim=1)
                all_predictions.extend(predicted_labels.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        average_loss=running_loss/len(dataloader)
        all_predictions=np.array(all_predictions)
        all_labels=np.array(all_labels)
        accuracy=100.0*np.mean(all_predictions==all_labels)
        confusion_mat=confusion_matrix(all_labels,all_predictions,labels=list(range(10)))
        epsilon=1e-12
        true_positive=np.diag(confusion_mat)
        false_positive=np.sum(confusion_mat,axis=0)-true_positive
        false_negative=np.sum(confusion_mat,axis=1)-true_positive
        class_precision=true_positive/(true_positive+false_positive+epsilon)
        class_recall=true_positive/(true_positive+false_negative+epsilon)
        class_f1=(2*class_precision*class_recall)/(class_precision+class_recall+epsilon)
        precision=float(np.mean(class_precision))
        recall=float(np.mean(class_recall))
        f1_score=float(np.mean(class_f1))
        metrics={'loss':float(average_loss),'accuracy':float(accuracy),'precision':precision,'recall':recall,'f1_score':f1_score,'confusion_matrix':confusion_mat}
        if print_results:
            print(f"Loss: {average_loss:.6f}")
            print(f"Accuracy: {accuracy:.2f}%")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1_score:.4f}")
            plt.figure(figsize=(8,6))
            sns.heatmap(confusion_mat,annot=True,fmt='d',cmap='Blues')
            plt.title('Confusion Matrix')
            plt.xlabel('Predicted')
            plt.ylabel('True')
            plt.show()
        return metrics
        # =========================================================== 
        # raise NotImplementedError
    
    def save_model(self, path="CNN_Denoise.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path="CNN_Denoise.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from {path}")


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Model Setup | <span style="color: #9370DB;">CNN Classifier Denoising</span></h1>
# 
# <hr>

# %%
CNN_DENOISE_Model = CNNDenoise()
CNN_CLASSIFIER_DENOISE_Trainer = CNNClassifierDenoise(CNN_DENOISE_Model,MNIST_trainloader,MNIST_testloader,LAEDenoise_dataloader,CAEDenoise_dataloader,lr=LEARNING_RATE,num_epochs=EPOCHS,device=device)


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Training | <span style="color: #9370DB;">CNN Classifier Denoising</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CNN_CLASSIFIER_DENOISE_Trainer.train()
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Results | <span style="color: #9370DB;">CNN Classifier Denoising</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
metrics_original=CNN_CLASSIFIER_DENOISE_Trainer.evaluate(MNIST_testloader,print_results=True)
metrics_lae_denoise=CNN_CLASSIFIER_DENOISE_Trainer.evaluate(LAEDenoise_dataloader,print_results=True)
metrics_cae_denoise=CNN_CLASSIFIER_DENOISE_Trainer.evaluate(CAEDenoise_dataloader,print_results=True)
# ===========================================================
# raise NotImplementedError
# Update Overall_Results dictionary with actual values after training and evaluation
Overall_Results["Task 6"] = {
    "Train Loss (Last Epoch)": float(CNN_CLASSIFIER_DENOISE_Trainer.train_losses[-1]),
    "Train Accuracy (Last Epoch)": float(CNN_CLASSIFIER_DENOISE_Trainer.train_accuracies[-1]),
    "Test Loss (Original Dataset)": float(metrics_original['loss']),
    "Test Accuracy (Original Dataset)": float(metrics_original['accuracy']),
    "Test Precision (Original Dataset)": float(metrics_original['precision']),
    "Test Recall (Original Dataset)": float(metrics_original['recall']),
    "Test F1 Score (Original Dataset)": float(metrics_original['f1_score']),
    "Test Loss (LAEDenoise Dataset)": float(metrics_lae_denoise['loss']),
    "Test Accuracy (LAEDenoise Dataset)": float(metrics_lae_denoise['accuracy']),
    "Test Precision (LAEDenoise Dataset)": float(metrics_lae_denoise['precision']),
    "Test Recall (LAEDenoise Dataset)": float(metrics_lae_denoise['recall']),
    "Test F1 Score (LAEDenoise Dataset)": float(metrics_lae_denoise['f1_score']),
    "Test Loss (CAEDenoise Dataset)": float(metrics_cae_denoise['loss']),
    "Test Accuracy (CAEDenoise Dataset)": float(metrics_cae_denoise['accuracy']),
    "Test Precision (CAEDenoise Dataset)": float(metrics_cae_denoise['precision']),
    "Test Recall (CAEDenoise Dataset)": float(metrics_cae_denoise['recall']),
    "Test F1 Score (CAEDenoise Dataset)": float(metrics_cae_denoise['f1_score'])
}


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Analysis | <span style="color: #9370DB;">CNN Classifier Denoising</span></h1>
# 
# <hr>
# 
# **Answer here:**
# From the denoising experiment the classifier performs best on the clean original test set,reaching about 99.09% accuracy with precision,recall, and F1 all close to 0.99,and the confusion matrix is almost perfectly diagonal with very few mistakes.When we evaluate on the denoised outputs, performance decreases,but not equally for both models.The LAE-denoised images achieve about 89.86% accuracy(F1=0.897),and its confusion matrix shows noticeably more off-diagonal entries meaning that although noise is reduced,some important visual information needed for correct classification is also lost.The CAE-denoised images perform better,reaching about 95.27% accuracy(F1=0.952),and its confusion matrix maintains a much stronger diagonal pattern indicating that most digits are still being correctly recognized. Overall,while denoising slightly reduces performance compared to the original clean images,the CAE preserves the overall structure of the digits more effectively than the LAE, making it the better denoising model in terms of retaining classification-relevant information
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Task 6 | <span style="color: #9370DB;">End</span></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ## <h1 style="text-align: left;"><b>Task 7: Classification using Latent Space | <span style="color: #9370DB;">CIFAR-10</span></b></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">Convolutional AutoEncoder</span></h1>
# 
# <hr>

# %%
class ConvolutionalAutoencoderLatentSpace(nn.Module):
    def __init__(self):
        super(ConvolutionalAutoencoderLatentSpace, self).__init__()
        # ===================== YOUR CODE HERE ======================
        self.encoder=nn.Sequential(
            nn.Conv2d(3,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )
        self.decoder=nn.Sequential(
            nn.ConvTranspose2d(32,16,2,stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(16,3,2,stride=2),
            nn.Sigmoid()
        )
        # ===========================================================
        # raise NotImplementedError

    def forward(self, x):
        # ===================== YOUR CODE HERE ======================
        latent_representation=self.encoder(x)
        reconstructed_images=self.decoder(latent_representation)
        # ===========================================================
        return reconstructed_images
        # raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Class | <span style="color: #9370DB;">Trainer + Interpolation</span></h1>
# 
# <hr>

# %% [markdown]
# ### <h2>Interpolation in Latent Space</h2>
# 
# <p>Interpolation in an autoencoder's latent space involves generating intermediate representations between two encoded data points. 
# In the <code>AutoencoderTrainer</code> class, this is implemented through two methods:</p>
# 
# <ul>
#     <li><b><code>interpolate_same_class</code></b>: Performs interpolation between two samples of the same class.</li>
#     <li><b><code>interpolate_different_classes</code></b>: Interpolates between two samples belonging to different classes.</li>
# </ul>
# 
# <hr>
# 
# <h2>Why Do We Perform Interpolation?</h2>
# 
# <ul>
#     <li>
#         <b>Understanding the Learned Latent Space</b>
#         <ul>
#             <li>By interpolating between encoded representations, we can analyze how the model organizes and encodes data.</li>
#             <li>A well-trained autoencoder should produce smooth transitions between interpolated samples.</li>
#         </ul>
#     </li>
#     <li>
#         <b>Semantic Meaning of Latent Representations</b>
#         <ul>
#             <li>If interpolation results in meaningful intermediate samples, it suggests that the latent space is structured logically.</li>
#             <li>For same-class interpolation, a gradual shift should preserve key features of the class.</li>
#             <li>For different-class interpolation, the transition should indicate how the model bridges the gap between distinct classes.</li>
#         </ul>
#     </li>
#     <li>
#         <b>Evaluating the Decoder</b>
#         <ul>
#             <li>The reconstructed interpolated samples help determine whether the decoder can generalize well beyond just memorizing training samples.</li>
#         </ul>
#     </li>
# </ul>
# 
# <hr>
# 
# <h2>How the <code>AutoencoderTrainer</code> Class Implements Interpolation</h2>
# 
# <p>In the provided implementation:</p>
# 
# <ul>
#     <li>The <b>encoder</b> compresses input images into a latent representation.</li>
#     <li>Two latent vectors are selected based on class labels.</li>
#     <li>Intermediate points are computed using weighted combinations of the two latent vectors.</li>
#     <li>The <b>decoder</b> reconstructs images from the interpolated latent representations.</li>
#     <li>The function <code>visualize_interpolation</code> helps in analyzing how interpolation affects the generated samples.</li>
# </ul>
# 
# <p>By running these interpolation methods, one can visually inspect whether the autoencoder has learned a meaningful latent space.</p>

# %%
class AutoencoderTrainer:
    """
    A class to train an autoencoder model and perform latent space interpolations.
    """
    
    def __init__(self, model, device="cuda" if torch.cuda.is_available() else "cpu"):
        # ===================== YOUR CODE HERE ======================
        self.device=torch.device(device)
        self.model=model.to(self.device)
        self.criterion=nn.MSELoss()
        self.optimizer=optim.Adam(self.model.parameters(),lr=0.001)
        self.train_losses=[]
        # ===========================================================
        # raise NotImplementedError
    
    def train(self, train_loader, epochs=10):
        # ===================== YOUR CODE HERE ======================
        for epoch in range(epochs):
            self.model.train()
            running_train_loss=0.0
            for images,_ in train_loader:
                images=images.to(self.device)
                self.optimizer.zero_grad()
                reconstructed_images=self.model(images)
                loss=self.criterion(reconstructed_images,images)
                loss.backward()
                self.optimizer.step()
                running_train_loss+=loss.item()
            average_train_loss=running_train_loss/len(train_loader)
            self.train_losses.append(average_train_loss)
            print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {average_train_loss:.6f}")
        # ===========================================================
        # raise NotImplementedError
    
    def interpolate_same_class(self, dataloader, steps=10):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        image1=None
        image2=None
        for images,labels in dataloader:
            unique_labels=torch.unique(labels)
            for current_label in unique_labels:
                same_class_indices=(labels==current_label).nonzero(as_tuple=True)[0]
                if len(same_class_indices)>=2:
                    image1=images[same_class_indices[0]].unsqueeze(0).to(self.device)
                    image2=images[same_class_indices[1]].unsqueeze(0).to(self.device)
                    break
            if image1 is not None:
                break
        if image1 is None or image2 is None:
            return None
        with torch.no_grad():
            latent1=self.model.encoder(image1)
            latent2=self.model.encoder(image2)
            interpolation_alphas=torch.linspace(0,1,steps,device=self.device)
            interpolated_images=[]
            for alpha in interpolation_alphas:
                mixed_latent=(1-alpha)*latent1+alpha*latent2
                decoded_image=self.model.decoder(mixed_latent)
                interpolated_images.append(decoded_image.cpu())
        interpolation_tensor=torch.cat(interpolated_images,dim=0)
        return image1.cpu(),image2.cpu(),interpolation_tensor
        # ===========================================================
        # raise NotImplementedError

    def interpolate_different_classes(self, dataloader, steps=10):
        # ===================== YOUR CODE HERE ======================
        self.model.eval()
        image1=None
        image2=None
        for images,labels in dataloader:
            first_label=labels[0]
            different_indices=(labels!=first_label).nonzero(as_tuple=True)[0]
            if len(different_indices)>0:
                image1=images[0].unsqueeze(0).to(self.device)
                image2=images[different_indices[0]].unsqueeze(0).to(self.device)
                break
        if image1 is None or image2 is None:
            return None
        with torch.no_grad():
            latent1=self.model.encoder(image1)
            latent2=self.model.encoder(image2)
            interpolation_alphas=torch.linspace(0,1,steps,device=self.device)
            interpolated_images=[]
            for alpha in interpolation_alphas:
                mixed_latent=(1-alpha)*latent1+alpha*latent2
                decoded_image=self.model.decoder(mixed_latent)
                interpolated_images.append(decoded_image.cpu())
        interpolation_tensor=torch.cat(interpolated_images,dim=0)
        return image1.cpu(),image2.cpu(),interpolation_tensor
        # ===========================================================
        # raise NotImplementedError

    def visualize_interpolation(self, img1, img2, interpolated_images, title):
        # ===================== YOUR CODE HERE ======================
        total_plots=interpolated_images.size(0)+2
        figure,axes=plt.subplots(1,total_plots,figsize=(2*total_plots,3))
        axes[0].imshow(np.transpose(img1.squeeze(0).numpy(),(1,2,0)))
        axes[0].set_title('Start')
        axes[0].axis('off')
        for i in range(interpolated_images.size(0)):
            current_image=np.transpose(interpolated_images[i].numpy(),(1,2,0))
            axes[i+1].imshow(np.clip(current_image,0,1))
            axes[i+1].set_title(f"{i+1}")
            axes[i+1].axis('off')
        axes[-1].imshow(np.transpose(img2.squeeze(0).numpy(),(1,2,0)))
        axes[-1].set_title('End')
        axes[-1].axis('off')
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
        # ===========================================================
        # raise NotImplementedError
        
    def save_model(self, path="/models/CAE_LATENT_SPACE.pth"):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")

    def load_model(self, path="/models/CAE_LATENT_SPACE.pth"):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"Model loaded from {path}")


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Model Setup | <span style="color: #9370DB;">CAE Latent Space</span></h1>
# 
# <hr>

# %%
CAE_LATENT_SPACE_Model = ConvolutionalAutoencoderLatentSpace()
CAE_LATENT_SPACE_Trainer = AutoencoderTrainer(CAE_LATENT_SPACE_Model,device=str(device))


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Training | <span style="color: #9370DB;">CAE Latent Space</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
CAE_LATENT_SPACE_Trainer.train(CIFAR_10_trainloader,epochs=EPOCHS)
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Interpolation | <span style="color: #9370DB;">CAE Latent Space</span></h1>
# 
# <hr>

# %%
# ===================== YOUR CODE HERE ======================
same_class_result=CAE_LATENT_SPACE_Trainer.interpolate_same_class(CIFAR_10_testloader,steps=8)
if same_class_result is not None:
    image1,image2,interpolated_images=same_class_result
    CAE_LATENT_SPACE_Trainer.visualize_interpolation(image1,image2,interpolated_images,'Latent Interpolation (Same Class)')

different_class_result=CAE_LATENT_SPACE_Trainer.interpolate_different_classes(CIFAR_10_testloader,steps=8)
if different_class_result is not None:
    image1,image2,interpolated_images=different_class_result
    CAE_LATENT_SPACE_Trainer.visualize_interpolation(image1,image2,interpolated_images,'Latent Interpolation (Different Classes)')
# ===========================================================
# raise NotImplementedError


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;">Task 7 | <span style="color: #9370DB;">End</span></h1>
# 
# <hr>

# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: left;"> Save Results | <span style="color: #9370DB;">Update JSON</span></h1>
# 
# <hr>

# %%
import json

print(json.dumps(Overall_Results, indent=4))

# overwrite same file with final results
with open(RESULTS_FILE, 'w') as f:
    json.dump(Overall_Results, f, indent=4)

print("Final JSON saved:", RESULTS_FILE)


# %% [markdown]
# <hr>
# 
# ### <h1 style="text-align: center;">THE END</h1>
# 
# <hr>


