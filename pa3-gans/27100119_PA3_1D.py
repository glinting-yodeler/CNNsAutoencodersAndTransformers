# %% [markdown]
# <hr>
# 
# # **<span style="color: #87CEEB;"> CS437 / CS5317 / EE414 / EE513 Deep Learning Programming Assignment 3 Part-1D</span>**
# 
# <hr>
# 
# # <span style="color: #9370DB;">**Submission Guidelines**</span>
# 
# - <span style="color: #9370DB;">Please rename the file to `<RollNumber>_PA3_1D`.</span>
# - <span style="color: #9370DB;">Please also submit a **.py** file of every Notebook. You can do this by exporting your **ipynb** to a Python script.</span>
# - <span style="color: #9370DB;">Please submit a zipped folder of both your Jupyter Notebooks and Python script files.</span>
# 
# <hr>
# 

# %% [markdown]
# ### Name: Muhammad Ibrahim
# ### Roll Number: 27100119

# %% [markdown]
# 
# ## Task Overview
# 
# In this notebook you will compare two GAN architectures:
# 
# **1. DCGAN (Deep Convolutional GAN)**  
# **2. WGAN‑GP (Wasserstein GAN with Gradient Penalty)**
# 
# Goal:
# 
# - Train GANs on **Fashion‑MNIST** and **CIFAR‑10**
# - Observe **mode collapse**
# - Compare **training stability**
# - Analyze **results**
# 

# %% [markdown]
# 
# ## Assignment Tasks
# 
# ### Stage 1 : Dataset Setup
# Fashion‑MNIST and CIFAR‑10 datasets are loaded automatically. You may use a subset or apply preprocessing to the datasets to shorten training times.
# 
# ### Stage 2 : Implement DCGAN
# Students implement:
# 
# - Generator
# - Discriminator
# - Training loop
# 
# ### Stage 3 : Implement WGAN‑GP
# 
# Students implement:
# 
# - Critic
# - Gradient Penalty
# - WGAN training loop
# 
# ### Stage 4 : Visualization
# 
# Students should visualize:
# 
# - Generated image grids
# - All possible training loss curves
# 
# ### Stage 5 : Analysis
# 
# Discuss:
# 
# - Mode collapse behaviour
# - Training stability
# - Differences between DCGAN and WGAN‑GP
# 

# %% [markdown]
# # <span style="color:#9370DB;">Mode Collapse (What problem are we solving?)</span>
# 
# A common failure mode in GAN training is **mode collapse**: the generator learns to produce only a **small set of outputs** (or even one output) that consistently fools the discriminator/critic.
# 
# ### What it looks like
# - Many generated samples in a grid look **nearly identical**
# - Diversity is low (same shapes, colors, poses repeating)
# - Training may look “stable” for a while, but the generator stops improving
# 
# ### Why it happens (intuition)
# The generator is rewarded for producing samples that fool the discriminator. If it finds an “easy trick” (one mode) that works, it may keep repeating it rather than covering the full data distribution.
# 
# ### Learning outcome in this notebook
# You will **train DCGAN and WGAN-GP**, then **diagnose mode collapse** using:
# - **Side-by-side sample grids**
# - **Loss curves**
# 
# Finally, you will argue **how WGAN-GP and DCGAN handle mode collapse**
# 

# %% [markdown]
# # <span style="color:#9370DB;">Learning Outcomes</span>
# 
# By the end of this notebook you should be able to:
# 
# - Implement **DCGAN** and **WGAN-GP** training pipelines
# - Explain **why mode collapse occurs** and how it appears in results
# - Use **visualizations + metrics** to compare GAN behavior
# - Demonstrate a practical mitigation strategy (**WGAN-GP**) for improving diversity and stability
# 

# %%

# Imports

import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as T
from torchvision.utils import make_grid, save_image

import matplotlib.pyplot as plt
from tqdm.auto import tqdm


# %% [markdown]
# # <span style="color:#9370DB;"> Visualizations</span>
# 
# To make the comparison clearer (and grading easier), we include utilities for:
# 
# - **Side-by-side grid comparison**: DCGAN vs WGAN-GP using the *same* latent noise

# %%
# ===============================
# Extra Visualizations
# ===============================

@torch.no_grad()
def generate_grid(G, fixed_noise, nrow=8):
    G.eval()
    fake = G(fixed_noise).detach().cpu()
    fake = (fake * 0.5 + 0.5).clamp(0, 1)  # [-1,1] -> [0,1]
    grid = make_grid(fake, nrow=nrow, normalize=False)
    G.train()
    return grid

@torch.no_grad()
def compare_side_by_side(G1, G2, fixed_noise, title_left="Model 1", title_right="Model 2", nrow=8):
    """Side-by-side visualization using the SAME fixed noise."""
    grid1 = generate_grid(G1, fixed_noise, nrow=nrow)
    grid2 = generate_grid(G2, fixed_noise, nrow=nrow)

    plt.figure(figsize=(12,6))
    plt.subplot(1,2,1)
    plt.imshow(grid1.permute(1,2,0))
    plt.axis("off")
    plt.title(title_left)

    plt.subplot(1,2,2)
    plt.imshow(grid2.permute(1,2,0))
    plt.axis("off")
    plt.title(title_right)
    plt.show()


# %%

# Configuration

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

Z_DIM = 100
IMG_SIZE = 64
BATCH_SIZE = 128

OUT_DIR = "pa3_1d_outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# %% [markdown]
# ## Dataset Loading (Fashion‑MNIST and CIFAR‑10)
# 
# #### You can use a subset of the datasets to shorten training times

# %%

def get_loader(dataset_name):

    if dataset_name == "fashion":

        transform = T.Compose([
            T.Resize(64),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))
        ])

        dataset = torchvision.datasets.FashionMNIST(
            root="./data",
            train=True,
            download=True,
            transform=transform
        )

        channels = 1

    elif dataset_name == "cifar":

        transform = T.Compose([
            T.Resize(64),
            T.ToTensor(),
            T.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
        ])

        dataset = torchvision.datasets.CIFAR10(
            root="./data",
            train=True,
            download=True,
            transform=transform
        )

        channels = 3

    loader = DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=True)

    return loader, channels


fashion_loader, FASHION_C = get_loader("fashion")
cifar_loader, CIFAR_C = get_loader("cifar")

print("Fashion batches:",len(fashion_loader))
print("CIFAR batches:",len(cifar_loader))


# %% [markdown]
# ## Preview Dataset

# %%

def show_samples(loader,title):

    imgs,_ = next(iter(loader))
    imgs = imgs[:64]

    imgs = (imgs*0.5+0.5).clamp(0,1)

    grid = make_grid(imgs,nrow=8)

    plt.figure(figsize=(6,6))
    plt.imshow(grid.permute(1,2,0))
    plt.axis("off")
    plt.title(title)
    plt.show()


show_samples(fashion_loader,"Fashion MNIST Samples")
show_samples(cifar_loader,"CIFAR10 Samples")


# %% [markdown]
# # <span style="color:#9370DB;">Section A — DCGAN Implementation</span>
# 
# In this section you will implement a **Deep Convolutional Generative Adversarial Network (DCGAN)** and train it on the provided dataset.
# 
# DCGAN improves the stability of traditional GANs by replacing fully connected layers with **deep convolutional architectures**.
# 
# Students must implement the following components:
# 
# ### 1. Generator
# The **Generator** takes a random noise vector \(z\) sampled from a latent distribution and transforms it into a synthetic image.
# 
# You should implement:
# - Latent noise input \(z\)
# - Series of **ConvTranspose2D (deconvolution) layers**
# - **Batch Normalization if required**
# - **activation layers**
# - Final **Tanh output layer** to produce images in the range \([-1,1]\)
# 
# ---
# 
# ### 2. Discriminator
# The **Discriminator** acts as a binary classifier that distinguishes between **real images** from the dataset and **fake images** generated by the generator.
# 
# You should implement:
# - **Convolutional layers** for feature extraction
# - **activations**
# - **Batch Normalization if required**
# - Final **Sigmoid output layer** that outputs the probability of the image being real.
# 
# ---
# 
# ### 3. Training Loop
# You will implement the GAN training process where:
# 
# 1. The **Discriminator** learns to distinguish real images from fake images.
# 2. The **Generator** learns to generate images that fool the discriminator.
# 
# Each iteration should include:
# 
# - Sampling **real images** from the dataset
# - Generating **fake images** using random noise
# - Updating the **Discriminator loss**
# - Updating the **Generator loss**
# - Logging the losses for visualization
# 
# ---
# 
# After training, visualize:
# 
# - Generated image samples
# - Training loss curves
# - Signs of **mode collapse** in the generated outputs.

# %%
class DCGAN_Generator(nn.Module):

    def __init__(self,z_dim=100,img_channels=1):
        super().__init__()

        self.deconv1=nn.ConvTranspose2d(z_dim,512,4,1,0,bias=False)
        self.batchnorm1=nn.BatchNorm2d(512)
        self.relu1=nn.ReLU(True)

        self.deconv2=nn.ConvTranspose2d(512,256,4,2,1,bias=False)
        self.batchnorm2=nn.BatchNorm2d(256)
        self.relu2=nn.ReLU(True)

        self.deconv3=nn.ConvTranspose2d(256,128,4,2,1,bias=False)
        self.batchnorm3=nn.BatchNorm2d(128)
        self.relu3=nn.ReLU(True)

        self.deconv4=nn.ConvTranspose2d(128,64,4,2,1,bias=False)
        self.batchnorm4=nn.BatchNorm2d(64)
        self.relu4=nn.ReLU(True)

        self.deconv5=nn.ConvTranspose2d(64,img_channels,4,2,1,bias=False)
        self.tanh=nn.Tanh()

    def forward(self,x):
        deconv1_output=self.deconv1(x)
        batchnorm1_output=self.batchnorm1(deconv1_output)
        relu1_output=self.relu1(batchnorm1_output)

        deconv2_output=self.deconv2(relu1_output)
        batchnorm2_output=self.batchnorm2(deconv2_output)
        relu2_output=self.relu2(batchnorm2_output)

        deconv3_output=self.deconv3(relu2_output)
        batchnorm3_output=self.batchnorm3(deconv3_output)
        relu3_output=self.relu3(batchnorm3_output)

        deconv4_output=self.deconv4(relu3_output)
        batchnorm4_output=self.batchnorm4(deconv4_output)
        relu4_output=self.relu4(batchnorm4_output)

        deconv5_output=self.deconv5(relu4_output)
        tanh_output=self.tanh(deconv5_output)

        return tanh_output


# %%
class DCGAN_Discriminator(nn.Module):

    def __init__(self,img_channels=1):
        super().__init__()

        self.conv1=nn.Conv2d(img_channels,64,4,2,1,bias=False)
        self.leakyrelu1=nn.LeakyReLU(0.2,True)

        self.conv2=nn.Conv2d(64,128,4,2,1,bias=False)
        self.batchnorm2=nn.BatchNorm2d(128)
        self.leakyrelu2=nn.LeakyReLU(0.2,True)

        self.conv3=nn.Conv2d(128,256,4,2,1,bias=False)
        self.batchnorm3=nn.BatchNorm2d(256)
        self.leakyrelu3=nn.LeakyReLU(0.2,True)

        self.conv4=nn.Conv2d(256,512,4,2,1,bias=False)
        self.batchnorm4=nn.BatchNorm2d(512)
        self.leakyrelu4=nn.LeakyReLU(0.2,True)

        self.conv5=nn.Conv2d(512,1,4,1,0,bias=False)
        self.sigmoid=nn.Sigmoid()

    def forward(self,x):
        conv1_output=self.conv1(x)
        leakyrelu1_output=self.leakyrelu1(conv1_output)

        conv2_output=self.conv2(leakyrelu1_output)
        batchnorm2_output=self.batchnorm2(conv2_output)
        leakyrelu2_output=self.leakyrelu2(batchnorm2_output)

        conv3_output=self.conv3(leakyrelu2_output)
        batchnorm3_output=self.batchnorm3(conv3_output)
        leakyrelu3_output=self.leakyrelu3(batchnorm3_output)

        conv4_output=self.conv4(leakyrelu3_output)
        batchnorm4_output=self.batchnorm4(conv4_output)
        leakyrelu4_output=self.leakyrelu4(batchnorm4_output)

        conv5_output=self.conv5(leakyrelu4_output)
        sigmoid_output=self.sigmoid(conv5_output)

        final_output=sigmoid_output.view(sigmoid_output.shape[0],1)

        return final_output


# %%
def train_dcgan(loader,channels):

    generator=DCGAN_Generator(Z_DIM,channels).to(device)
    discriminator=DCGAN_Discriminator(channels).to(device)

    criterion=nn.BCELoss()

    generator_optimizer=optim.Adam(generator.parameters(),lr=0.0002,betas=(0.5,0.999))
    discriminator_optimizer=optim.Adam(discriminator.parameters(),lr=0.0002,betas=(0.5,0.999))

    num_epochs=10
    fixed_noise=torch.randn(64,Z_DIM,1,1,device=device)

    loss_dict={
        "generator_loss":[],
        "discriminator_loss":[]
    }

    generator.train()
    discriminator.train()

    for epoch_no in range(num_epochs):

        for real_images,_ in tqdm(loader,desc=f"DCGAN Epoch {epoch_no+1}/{num_epochs}"):

            real_images=real_images.to(device)
            batch_size=real_images.shape[0]

            real_labels=torch.ones(batch_size,1,device=device)
            fake_labels=torch.zeros(batch_size,1,device=device)

            discriminator_optimizer.zero_grad()

            real_output=discriminator(real_images)
            real_loss=criterion(real_output,real_labels)

            noise=torch.randn(batch_size,Z_DIM,1,1,device=device)
            fake_images=generator(noise)

            fake_output=discriminator(fake_images.detach())
            fake_loss=criterion(fake_output,fake_labels)

            discriminator_loss=real_loss+fake_loss
            discriminator_loss.backward()
            discriminator_optimizer.step()

            generator_optimizer.zero_grad()

            noise=torch.randn(batch_size,Z_DIM,1,1,device=device)
            fake_images=generator(noise)
            fake_output=discriminator(fake_images)

            generator_loss=criterion(fake_output,real_labels)
            generator_loss.backward()
            generator_optimizer.step()

            loss_dict["generator_loss"].append(generator_loss.item())
            loss_dict["discriminator_loss"].append(discriminator_loss.item())

        generated_grid=generate_grid(generator,fixed_noise,nrow=8)
        save_image(generated_grid,os.path.join(OUT_DIR,f"dcgan_epoch_{epoch_no+1}.png"))

    return generator,discriminator,loss_dict


# %% [markdown]
# # <span style="color:#9370DB;">Section B — WGAN-GP Implementation</span>
# 
# In this section you will implement a **Wasserstein Generative Adversarial Network with Gradient Penalty (WGAN-GP)**.
# 
# Traditional GANs (including DCGAN) often suffer from **training instability and mode collapse**.  
# WGAN addresses this issue by replacing the standard GAN loss with the **Wasserstein distance**, which provides a smoother and more stable training signal.
# 
# Instead of a discriminator, WGAN uses a **critic**, which estimates how real or fake a sample is without using a probability output.
# 
# Students must implement the following components:
# 
# ---
# 
# ### 1. Critic
# 
# The **Critic** replaces the discriminator in WGAN.
# 
# Unlike a discriminator, the critic:
# 
# - Outputs a **real-valued score** instead of a probability
# - Does **not use a sigmoid activation**
# - Is trained to assign **higher scores to real images** and **lower scores to generated images**
# 
# You should implement:
# 
# - Convolutional layers for feature extraction
# - **Activations**
# - No final sigmoid layer
# - Output representing the **critic score**
# 
# ---
# 
# ### 2. Gradient Penalty
# 
# WGAN-GP enforces a **Lipschitz constraint** using a **gradient penalty** instead of weight clipping.
# 
# The gradient penalty ensures that the gradient norm of the critic with respect to the input remains close to **1**.
# 
# The penalty term is defined as:
# 
# The penalty term is defined as:
# 
# $$
# \mathcal{L}_{GP}
# =
# \lambda \,
# \mathbb{E}_{\hat{x}}
# \left[
# \left(\|\nabla_{\hat{x}} D(\hat{x})\|_2 - 1\right)^2
# \right]
# $$
# 
# where \( \hat{x} \) is sampled along the line between real and generated images.
# 
# Students must implement:
# 
# - Interpolation between **real and fake samples**
# - Gradient computation using **autograd**
# - The **gradient penalty loss term**
# 
# ---
# 
# ### 3. Training Loop
# 
# The WGAN training process differs from DCGAN.
# 
# Key differences include:
# 
# - The **critic is trained multiple times per generator update** (commonly \(n_{critic}=5\))
# - The critic minimizes the **Wasserstein loss**
# - The generator maximizes the critic's score on generated images
# - The **gradient penalty** is added to the critic loss
# 
# During training you should:
# 
# - Update the **critic multiple times**
# - Compute the **gradient penalty**
# - Update the **generator**
# - Record losses for visualization and comparison with DCGAN
# 
# ---
# 
# After training, compare results with DCGAN by visualizing:
# 
# - Generated image samples
# - Training loss curves
# - Signs of **mode collapse** and differences in sample diversity

# %%
class WGAN_Critic(nn.Module):

    def __init__(self,img_channels):
        super().__init__()

        self.conv1=nn.Conv2d(img_channels,64,4,2,1,bias=False)
        self.leakyrelu1=nn.LeakyReLU(0.2,True)

        self.conv2=nn.Conv2d(64,128,4,2,1,bias=False)
        self.leakyrelu2=nn.LeakyReLU(0.2,True)

        self.conv3=nn.Conv2d(128,256,4,2,1,bias=False)
        self.leakyrelu3=nn.LeakyReLU(0.2,True)

        self.conv4=nn.Conv2d(256,512,4,2,1,bias=False)
        self.leakyrelu4=nn.LeakyReLU(0.2,True)

        self.conv5=nn.Conv2d(512,1,4,1,0,bias=False)

    def forward(self,x):
        conv1_output=self.conv1(x)
        leakyrelu1_output=self.leakyrelu1(conv1_output)

        conv2_output=self.conv2(leakyrelu1_output)
        leakyrelu2_output=self.leakyrelu2(conv2_output)

        conv3_output=self.conv3(leakyrelu2_output)
        leakyrelu3_output=self.leakyrelu3(conv3_output)

        conv4_output=self.conv4(leakyrelu3_output)
        leakyrelu4_output=self.leakyrelu4(conv4_output)

        conv5_output=self.conv5(leakyrelu4_output)
        final_output=conv5_output.view(conv5_output.shape[0],1)

        return final_output


# %%
def gradient_penalty(critic,real,fake):

    batch_size=real.shape[0]

    epsilon=torch.rand(batch_size,1,1,1,device=device)
    interpolated_images=epsilon*real+(1-epsilon)*fake
    interpolated_images.requires_grad_(True)

    critic_output=critic(interpolated_images)

    gradient_outputs=torch.ones_like(critic_output,device=device)

    gradients=torch.autograd.grad(
        outputs=critic_output,
        inputs=interpolated_images,
        grad_outputs=gradient_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients=gradients.view(batch_size,-1)
    gradients_norm=torch.sqrt(torch.sum(gradients*gradients,dim=1)+1e-12)

    gradient_penalty_loss=torch.mean((gradients_norm-1)**2)

    return gradient_penalty_loss


# %%
def train_wgan(loader,channels):

    generator=DCGAN_Generator(Z_DIM,channels).to(device)
    critic=WGAN_Critic(channels).to(device)

    generator_optimizer=optim.Adam(generator.parameters(),lr=0.0001,betas=(0.0,0.9))
    critic_optimizer=optim.Adam(critic.parameters(),lr=0.0001,betas=(0.0,0.9))

    num_epochs=10
    lambda_gp=10
    n_critic=5

    fixed_noise=torch.randn(64,Z_DIM,1,1,device=device)

    loss_dict={
        "generator_loss":[],
        "critic_loss":[],
        "gradient_penalty":[]
    }

    generator.train()
    critic.train()

    for epoch_no in range(num_epochs):

        for real_images,_ in tqdm(loader,desc=f"WGAN Epoch {epoch_no+1}/{num_epochs}"):

            real_images=real_images.to(device)
            batch_size=real_images.shape[0]

            for critic_step_no in range(n_critic):

                critic_optimizer.zero_grad()

                noise=torch.randn(batch_size,Z_DIM,1,1,device=device)
                fake_images=generator(noise).detach()

                critic_real_output=critic(real_images)
                critic_fake_output=critic(fake_images)

                gp_loss=gradient_penalty(critic,real_images,fake_images)

                critic_real_mean=torch.mean(critic_real_output)
                critic_fake_mean=torch.mean(critic_fake_output)

                critic_loss=-(critic_real_mean-critic_fake_mean)+lambda_gp*gp_loss

                critic_loss.backward()
                critic_optimizer.step()

            generator_optimizer.zero_grad()

            noise=torch.randn(batch_size,Z_DIM,1,1,device=device)
            fake_images=generator(noise)
            critic_fake_output=critic(fake_images)

            generator_loss=-torch.mean(critic_fake_output)

            generator_loss.backward()
            generator_optimizer.step()

            loss_dict["generator_loss"].append(generator_loss.item())
            loss_dict["critic_loss"].append(critic_loss.item())
            loss_dict["gradient_penalty"].append(gp_loss.item())

        generated_grid=generate_grid(generator,fixed_noise,nrow=8)
        save_image(generated_grid,os.path.join(OUT_DIR,f"wgan_epoch_{epoch_no+1}.png"))

    return generator,critic,loss_dict


# %% [markdown]
# 
# # Visualization
# 
# Students should visualize:
# 
# - Generator samples
# - Loss curves
# 

# %%

def plot_losses(loss_dict):

    for k,v in loss_dict.items():
        plt.plot(v,label=k)

    plt.legend()
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.show()


# %%
shared_fixed_noise=torch.randn(64,Z_DIM,1,1,device=device)


# %%
fashion_dcgan_generator,fashion_dcgan_discriminator,fashion_dcgan_losses=train_dcgan(fashion_loader,FASHION_C)
fashion_wgan_generator,fashion_wgan_critic,fashion_wgan_losses=train_wgan(fashion_loader,FASHION_C)


plot_losses(fashion_dcgan_losses)
plot_losses(fashion_wgan_losses)

compare_side_by_side(
    fashion_dcgan_generator,
    fashion_wgan_generator,
    shared_fixed_noise,
    title_left="Fashion DCGAN",
    title_right="Fashion WGAN-GP"
)


# %%
cifar_dcgan_generator,cifar_dcgan_discriminator,cifar_dcgan_losses=train_dcgan(cifar_loader,CIFAR_C)
cifar_wgan_generator,cifar_wgan_critic,cifar_wgan_losses=train_wgan(cifar_loader,CIFAR_C)

plot_losses(cifar_dcgan_losses)
plot_losses(cifar_wgan_losses)

compare_side_by_side(
    cifar_dcgan_generator,
    cifar_wgan_generator,
    shared_fixed_noise,
    title_left="CIFAR DCGAN",
    title_right="CIFAR WGAN-GP"
)


# %% [markdown]
# # <span style="color:#9370DB;"> Analysis (Mode Collapse)</span>
# 
# Use **evidence** from:
# 
# 1) **Side-by-side sample grids** (DCGAN vs WGAN-GP using the same noise)  
# 2) **Loss curves** (stability / oscillation / divergence)  
# 
# Write a short analysis (8–10 lines):
# 
# - Where did you observe mode collapse more clearly (Fashion vs CIFAR)?  
# - Which model had better diversity and why?  
# - How do WGAN-GP changes (critic, Wasserstein loss, gradient penalty, n_critic) help?  
# - What do the loss curves suggest about training stability?
# 

# %% [markdown]
# 
# mode collapse was more clearly seen in CIFAR-10 specially with DCGAN wehre many generated images looked very similar,they were very noisy and did not form clear objects.In side by side grids,DCGAN outputs often repeated same patterns and they lacked diversity while the WGAN-GP showed more varied colors and structures.for fashion-mnist,DCGAN performed better as it recognized items such as shoes and shirts but still showed some repetition in shapes which shows partial collapse.WGAN-GP had better diversity for both datsets as its samples look more varied and less repetitive on the grid,this happens because WGAN-GP use a critic instead of a discriminator which gives more meaningful gradient signals.The wasserstein loss avoids saturation and gives smoother updates as compared to binary cross-entropy loss.The gradient penalaty stabilizies training by enforicng the lipschitz constraint and preventing extreme updates.Plus n_critic allows the critic to learn more before updating G which gives better feedback.the loss curves clearly show this where DCGAN losses fluctuate a lot and do not follow a stable trend which shows unstable training, whereas WGAN-GP curves are smoother and more consisten showing the model is learning in a stable way.This stability in loss directly reflects in better image diversity and less collapse

# %%



