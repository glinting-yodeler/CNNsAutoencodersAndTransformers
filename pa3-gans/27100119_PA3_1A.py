# %% [markdown]
# # **<span style="color: #87CEEB;"> CS437/CS5317/EE414/EE513 Deep Learning Programming Assignment 3 Part-1A</span>**
# 
# # <span style="color: #9370DB;">**Submission Guidelines**</span>
# 
# - <span style="color: #9370DB;">Please rename the file to `<RollNumber>_PA3_1A
# `.</span>
# - <span style="color: #9370DB;">Please also submit a **.py** file of every Notebook. You can do this by exporting your **ipynb** to a Python script.</span>
# - <span style="color: #9370DB;">Please submit a zipped folder of both your Jupyter Notebooks and Python script files.</span>
# 
# 
# 

# %% [markdown]
# ---

# %% [markdown]
# ### Name: Muhammad Ibrahim
# ### Roll Number: 27100119

# %% [markdown]
# <div style="width: 100%; text-align: center;">
# 
# <h1 style="color:rgb(244, 244, 245); font-size: 40px; font-weight: bold;">
#     <span style="text-decoration-color: white;">THE LAST OF US: 
#     <span style="color:rgb(130, 89, 214);">DEEP LEARNING EDITION</span></span> 🎮
# </h1>
# 
# <hr style="height: 10px; width: 100%; background-color: white; border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 
# 
# 
# <img src="TLOU2.jpg" alt="The Last of Us" style="width: 100%; max-height: 500px; object-fit: cover;">
# 
# 
# ---
# 
# <p style="font-size: 18px;"> In the world of <b>The Last of Us</b>, society has collapsed due to the <b>Cordyceps Brain Infection (CBI)</b>, a fungal outbreak that transforms humans into aggressive, zombie-like creatures known as the <b>Infected</b>. Amidst this chaos, survivors navigate a perilous existence, facing threats from both the Infected and other human factions. </p> <p style="font-size: 18px;"> Our protagonist, <b>Ellie</b>, has endured unimaginable loss and hardship. After tragedy strikes her closest companions, she embarks on a relentless quest for justice. Her journey takes her across the desolate landscapes of a post-apocalyptic America, where she must confront both the horrors of the Infected and the ruthless factions vying for power. </p> <p style="font-size: 18px;"> Ellie's pursuit leads her to the ruins of <b>Hollywood</b>, a city once synonymous with glamour and fame, now a haunting wasteland overrun by the Infected. Intelligence suggests that members of the <b>Washington Liberation Front (WLF)</b> have infiltrated this area, disguising themselves among the hordes to evade detection. To achieve her goal, Ellie must distinguish friend from foe amidst the chaos. </p> <p style="font-size: 18px;"> In this dire scenario, Ellie turns to advanced technology for assistance. She discovers that, much like the Infected emit a distinct scent, humans possess unique facial features that can be analyzed to identify individuals. To leverage this, Ellie employs a <b>Variational Autoencoder (VAE)</b>, a deep learning model capable of learning and disentangling the underlying factors of facial images. By training the VAE on a dataset of celebrity faces, Ellie aims to develop a tool that can differentiate between the Infected, innocent survivors, and hidden WLF operatives. </p> <p style="font-size: 18px;"> This mission is not just about vengeance; it’s about survival, resilience, and the pursuit of justice in a world where morality is no longer black and white. With the VAE as her ally, Ellie embarks on a path fraught with danger, hope, and the unyielding human spirit's fight for redemption. </p>
# 
# 
# <div style="width: 100%; text-align: center;">
# <h1 style="color:rgb(244, 244, 245); font-size: 40px; font-weight: bold;">
#     <span style="text-decoration-color: white;">Let's Start the: 
#     <span style="color:rgb(130, 89, 214);">Hunt</span></span> 🐾
# </h1>
# <hr style="height: 10px; width: 100%; background-color: white; border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 

# %% [markdown]
# # Here is Some Music to help you settle in for the Journey Ahead !

# %%
from IPython.display import Audio

# Replace 'your_audio_file.mp3' with your actual file name
audio_file = "03. The Last of Us.mp3"

# Display an audio player in the notebook
Audio(audio_file)


# %% [markdown]
# ---

# %% [markdown]
# # <u>**Understanding Variational Autoencoders (VAEs)**</u>
# 
# ## 📌 What is a Variational Autoencoder?
# A **Variational Autoencoder (VAE)** is a **generative model** that learns to encode input data into a **latent space representation** and then reconstruct it back. Unlike traditional **Autoencoders**, VAEs introduce **probabilistic sampling** in the latent space, making them effective for generating new data and disentangling representations.
# 
# ### 🔹 **Key Idea**
# Instead of mapping an input $x$ to a fixed latent vector $z$, VAEs model the latent space as a **distribution**:
# 
# - **Encoder**: Learns a **mean** $\mu$ and **variance** $\sigma^2$ for each latent dimension.
# - **Latent Space**: Instead of a fixed vector, we **sample** $z$ from a Gaussian distribution:
#   
#   $$
#   z = \mu + \sigma \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0,1)
#   $$
# 
# - **Decoder**: Takes the sampled $z$ and reconstructs the input image $\hat{x}$.
# 
# This allows for **smooth interpolations** and **better disentangled features** in the latent space.
# 
# ---
# 
# ## 📌 What is the **β-Hyperparameter**? 🛠️
# The **β-VAE** (Beta Variational Autoencoder) introduces a **hyperparameter** $\beta$ in the loss function to **control the trade-off** between:
# 
# - **Reconstruction Quality** (How well the image is reconstructed).
# - **Disentanglement** (How independent the latent factors are).
# 
# The modified **VAE loss function** becomes:
# 
# $$
# \mathcal{L} = \mathbb{E}_{q(z|x)} [\log p(x|z)] - \beta D_{KL}(q(z|x) || p(z))
# $$
# 
# Where:
# - $\mathbb{E}_{q(z|x)} [\log p(x|z)]$ = **Reconstruction Loss** (Measures how well the output matches the input).
# - $D_{KL}(q(z|x) || p(z))$ = **KL Divergence** (Forces latent space to follow a standard Gaussian distribution).
# - $\beta$ = A scaling factor that controls the balance between reconstruction and disentanglement.
# 
# ---
# 
# ## 📌 **Why is KL Divergence Important?**
# **Kullback-Leibler (KL) Divergence** measures how much one probability distribution **differs** from another. In VAEs, we use it to **regularize the latent space**, ensuring it follows a normal distribution.
# 
# ### **🔹 General Formula for KL Divergence**
# For any two probability distributions \( P(x) \) and \( Q(x) \), the KL Divergence is defined as:
# 
# $$
# D_{KL}(P \parallel Q) = \sum_{x \in \mathcal{X}} P(x) \log \frac{P(x)}{Q(x)}
# $$
# 
# This equation measures how much **information is lost** when \( Q(x) \) is used to approximate \( P(x) \). In simpler terms, it **penalizes deviations** from the target distribution.
# 
# ### **🔹 KL Divergence in VAEs**
# In **VAEs**, our encoder learns a latent representation \( q(z|x) \), which we want to keep **close to** a standard Gaussian prior \( p(z) \). Since both distributions are assumed to be **Gaussian**, we can derive a closed-form solution for KL Divergence:
# 
# $$
# D_{KL}(q(z|x) \parallel p(z)) = \frac{1}{2} \sum_{i=1}^{d} \left( 1 + \log(\sigma_i^2) - \mu_i^2 - \sigma_i^2 \right)
# $$
# 
# ### **What do these terms represent?**
# - **$\mu_i$**: The mean of the latent variable $z_i$.
# - **$\sigma_i^2$**: The variance of the latent variable $z_i$.
# - **$d$**: The dimensionality of the latent space.
# - **$D_{KL}(q(z|x) || p(z))$**: Measures how much the learned latent space deviates from the assumed standard normal distribution.
# 
# ### **Why do we need KL regularization?**
# ✅ It prevents **overfitting**.  
# ✅ It ensures **smooth latent representations**.  
# ✅ It allows for **better interpolation and sampling**.  
# 
# ---
# 

# %% [markdown]
# <!-- INSPIRATION PAPER HEADER -->
# <div style="text-align: center;">
#     <h2 style="color:rgb(248, 248, 244); font-size: 40px; font-weight: bold;">
#         📜 <b>Inspiration for This Assignment</b>  
#     </h2>
# </div>
# 
# <!-- INSPIRATION PAPER BLOCK -->
# <div style="padding: 25px; text-align: center; font-size: 22px; font-weight: bold; color:rgb(242, 244, 245);
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; width: 70%; margin: auto;
#             box-shadow: 0px 0px 30px rgba(213, 223, 16, 0.99);">
#     
# For this assignment, we will be taking **inspiration** from the following paper:  
# 📖 **[[Disentangled Representation Learning](https://arxiv.org/abs/2211.11695)]**  
# 
# Feel free to **read this for insights** and use it as a guide.  
# 
# </div>
# 
# <hr style="height: 10px; width: 80%; background: linear-gradient(to right, white, #FFD700, white); border: none; margin-top: 15px; margin-bottom: 15px;">
# 
# <!-- CHAPTER 1 HEADER -->
# <div style="text-align: center;">
#     <h1 style="color: #FF8C00; font-size: 55px; font-weight: bold;">
#         🍁 <span style="color: white;">Chapter 1</span> -  
#         <span style="color: #FFD700;">Fall</span> 🍂
#         <span style="color: white;">[30 Points]</span>
#     </h1>
#     <hr style="height: 10px; width: 80%; background: linear-gradient(to right, white, #FF8C00, white); border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 
# <!-- INTRODUCTION -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white;
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px;
#             width: 80%; margin: auto;
#             box-shadow: 0px 0px 30px rgba(255, 140, 0, 0.6);">
#     
# <b>The journey begins, not with a model, but with data.</b>  
# This time, **you won’t be given a pre-processed dataset**—  
# Instead, **you must take control.**  
# 
# In this part of the assignment, your task is to **load the raw CelebA dataset and preprocess it yourself.**  
# This is an **essential skill** for anyone in this field:  
# 
# ✅ **Identify, clean, and prepare data**  
# ✅ **Decide on preprocessing techniques**  
# ✅ **Gain full creative freedom** based on task requirements  
# 
# Your **dataset, your rules.**  
# Your **pipeline, your approach.**  
# **Let's begin.**  
# 
# </div>
# 
# <!-- WHAT IS CELEBA? -->
# <div style="padding: 10px; text-align: center;">
#     <h2 style="color: #FFD700; font-size: 35px; font-weight: bold;">
#         🏷️ <b>What is the CelebA Dataset?</b>
#     </h2>
# </div>
# 
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white;
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px;
#             width: 80%; margin: auto;
#             box-shadow: 0px 0px 30px rgba(255, 140, 0, 0.6);">
# 
# CelebA (**Large-scale CelebFaces Attributes Dataset**) is one of the **most widely used datasets** in **computer vision & deep learning research**.  
# It contains **202,599 images of celebrities** with **40 attribute labels** per image.  
# 
# 💡 **Why is CelebA Important?**  
# - It enables **facial attribute prediction** (e.g., age, gender, hair color, eyeglasses, etc.).  
# - It allows experimentation with **variational autoencoders (VAEs)** for **feature disentanglement**.  
# - It is **diverse**, containing **faces of different expressions, poses, and occlusions**.  
# 
# 💾 **Dataset Structure:**  
# 📂 **img_align_celeba/** → The actual images (cropped & aligned)  
# 📄 **list_attr_celeba.txt** → Binary labels (1 or -1) for each image  
# 📄 **list_eval_partition.txt** → Specifies train/test/val splits  
# 
# **For this task, you will decide which files are needed based on your preprocessing choices.**  
# 
# </div>
# 
# <!-- TASK OVERVIEW HEADER -->
# <div style="text-align: center;">
#     <h2 style="color: #FFD700; font-size: 35px; font-weight: bold;">
#         🎯 <b>Task Overview: Loading & Preprocessing CelebA</b>
#     </h2>
# </div>
# 
# <!-- TASK DETAILS -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white;
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px;
#             width: 80%; margin: auto;
#             box-shadow: 0px 0px 30px rgba(255, 140, 0, 0.6);">
# 
# 📌 **Download the dataset** from this Link: ([CelebA Official Repository](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)).  
# 💡 **Recommendation:** Use the **Aligned & Cropped Zip Folder**, but the choice is **yours**.  
# 📖 **Read the ReadMe File available in the dataset directory** to understand **what’s available**.  
# 
# ### **🛠️ What You Need to Do:**
# 🔍 **Step 1:** Identify **which files** are necessary for your task. (Hint: You will need the Attributes, The Partitions and The Images themselves)
# 📥 **Step 2:** Download the required files from the link.  
# 📂 **Step 3:** Load the dataset into your notebook **(You are free to use ChatGPT, a custom loader, or any other method—Full Creative Freedom).**  
# 🖼️ **Step 4:** Display **5 random samples** from the **train** split & **5 random samples** from the **test** split.  
# 📑 **Step 5:** **Examples of what your visualizations should look like are in the FAQs document.**  
# 
# ⚠️ **IMPORTANT:** The CelebA dataset is **too large** to be used in its entirety.  
# 🚀 **We strongly recommend reducing it to a subset of 50,000 images** (80-20 split for Train/Eval).  
# - **This will significantly reduce training time.**  
# - **With 50,000 images, training will take ~40 minutes (CPU) on all β-values.**  
# - **Ignoring this will slow down your progress!**  
# 
# </div>
# 
# <!-- FINAL GRADING WARNING -->
# <div style="padding: 30px; text-align: center; font-size: 22px; font-weight: bold; color: red;
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; width: 80%; margin: auto;
#             box-shadow: 0px 0px 30px rgba(255, 0, 0, 0.6);">
# 
# ⚠️ **Your marks for this task depend entirely on your success in loading and visualizing the dataset.**  
# If done incorrectly, you **might not be able to complete the rest of the tasks.**  
# 
# </div>
# 

# %%
# Code Here

import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

root_dir = Path(".")
img_dir = root_dir / "img_align_celeba"
attr_path = root_dir / "list_attr_celeba.txt"
partition_path = root_dir / "list_eval_partition.txt"

all_image_files = sorted([p.name for p in img_dir.glob("*.jpg")])

print(f"Image folder found: {img_dir}")
print(f"Attributes file found: {attr_path}")
print(f"Partition file found: {partition_path}")
print(f"Number of JPG images available locally: {len(all_image_files)}")
print(f"First 5 image files: {all_image_files[:5]}")


# %%
# Code Here

with open(attr_path, "r", encoding="utf-8") as f:
    total_attr_images = int(f.readline().strip())
    attribute_names = f.readline().strip().split()

attr_df = pd.read_csv(
    attr_path,
    sep=r"\s+",
    skiprows=2,
    header=None,
    names=["image_id"] + attribute_names
)

partition_df = pd.read_csv(
    partition_path,
    sep=r"\s+",
    header=None,
    names=["image_id", "partition"]
)

available_images = set(all_image_files)
attr_df = attr_df[attr_df["image_id"].isin(available_images)].copy()
partition_df = partition_df[partition_df["image_id"].isin(available_images)].copy()

metadata_df = partition_df.merge(attr_df, on="image_id", how="inner")

metadata_df[attribute_names] = ((metadata_df[attribute_names] + 1) // 2).astype(np.int8)

print(f"Images listed in attributes file: {total_attr_images}")
print(f"Metadata rows after matching local files: {len(metadata_df)}")
print("\nOfficial split counts:")
print(metadata_df["partition"].value_counts().sort_index().rename(index={0: "train", 1: "val", 2: "test"}))

TOTAL_SUBSET = 50_000
TRAIN_SUBSET = 40_000
TEST_SUBSET = 10_000

official_train_df = metadata_df[metadata_df["partition"] == 0].sample(
    n=TRAIN_SUBSET, random_state=SEED
).reset_index(drop=True)

official_test_df = metadata_df[metadata_df["partition"] == 2].sample(
    n=TEST_SUBSET, random_state=SEED
).reset_index(drop=True)

print("\nChosen working subset:")
print(f"Train subset size: {len(official_train_df)}")
print(f"Test subset size:  {len(official_test_df)}")
print(f"Total subset size: {len(official_train_df) + len(official_test_df)}")
print(f"Split ratio: {len(official_train_df)/(len(official_train_df)+len(official_test_df)):.2f} / "
      f"{len(official_test_df)/(len(official_train_df)+len(official_test_df)):.2f}")


# %%
# Code Here
image_transform = transforms.Compose([
    transforms.CenterCrop(178),
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

class CelebAFacesDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True).copy()
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.attr_cols = [col for col in self.df.columns if col not in ["image_id", "partition"]]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["image_id"]

        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        attrs = torch.tensor(row[self.attr_cols].values.astype(np.float32))
        return image, attrs

train_dataset = CelebAFacesDataset(official_train_df, img_dir, transform=image_transform)
test_dataset = CelebAFacesDataset(official_test_df, img_dir, transform=image_transform)

batch_size = 64

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

sample_images, sample_attrs = next(iter(train_loader))
print(f"Train dataset size: {len(train_dataset)}")
print(f"Test dataset size: {len(test_dataset)}")
print(f"One batch of images: {sample_images.shape}")
print(f"One batch of attributes: {sample_attrs.shape}")
print(f"Image value range: [{sample_images.min().item():.3f}, {sample_images.max().item():.3f}]")


# %%
# Code Here

def show_random_samples(train_df, test_df, image_dir, n=5):
    chosen_attrs = ["Smiling", "Male", "Young"]

    fig, axes = plt.subplots(2, n, figsize=(3 * n, 7))

    split_info = [("Train", train_df.sample(n=n, random_state=SEED)),
                  ("Test", test_df.sample(n=n, random_state=SEED + 1))]

    for row_idx, (split_name, split_df) in enumerate(split_info):
        split_df = split_df.reset_index(drop=True)

        for col_idx in range(n):
            row = split_df.iloc[col_idx]
            img = Image.open(Path(image_dir) / row["image_id"]).convert("RGB")
            img = transforms.CenterCrop(178)(img)
            img = transforms.Resize((64, 64))(img)

            attr_text = []
            for attr in chosen_attrs:
                if attr == "Male":
                    attr_text.append("Male" if row[attr] == 1 else "Female")
                else:
                    attr_text.append(attr if row[attr] == 1 else f"Not {attr}")

            axes[row_idx, col_idx].imshow(img)
            axes[row_idx, col_idx].set_title(
                f"{split_name}: {row['image_id']}\n" + " | ".join(attr_text),
                fontsize=9
            )
            axes[row_idx, col_idx].axis("off")

    plt.suptitle("CelebA Samples After Loading and Preprocessing", fontsize=16)
    plt.tight_layout()
    plt.show()

show_random_samples(official_train_df, official_test_df, img_dir, n=5)


# %% [markdown]
# <div style="text-align: center;">
#     <h1 style="color: rgb(255, 183, 76); font-size: 50px; font-weight: bold;">
#         ☀️ <span style="color: white;">Chapter 2</span> -  
#         <span style="color: rgb(255, 183, 76);">Summer</span> ☀️
#         <span style="color: white;">[30 Points]</span>
#     </h1>
#     <hr style="height: 8px; width: 80%; background: linear-gradient(to right, white, rgb(255, 183, 76), white); border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 

# %% [markdown]
# <!-- MISSION HEADER -->
# <div style="text-align: center;">
#     <h1 style="color: #FFA500; font-size: 55px; font-weight: bold;">
#         💻 <span style="color: white;">TIME TO START CODING!</span> 💻
#     </h1>
# </div>
# 
# <!-- CINEMATIC INTRO -->
# <div style="padding: 25px; text-align: center; font-size: 24px; font-style: italic; color: white;
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; width: 70%; margin: auto;
#             box-shadow: 0px 0px 30px rgba(255, 165, 0, 0.6);">
#     
# "This is where the real challenge begins..."  
# Ellie’s journey led her here. **Your journey begins now.**
# 
# </div>
# 
# <hr style="height: 8px; width: 80%; background: linear-gradient(to right, white, #FFA500, white); border: none; margin-top: 15px; margin-bottom: 15px;">
# 
# <!-- MISSION OBJECTIVE TITLE -->
# <div style="text-align: center;">
#     <h2 style="color: rgb(255, 183, 76); font-size: 35px; font-weight: bold;">
#         🎯 <b>Mission Objective:</b> Train a <b>β-VAE</b> to Disentangle Features and Uncover the WLF Operatives
#     </h2>
# </div>
# 
# <!-- STORY-THEMED CODING CHALLENGE -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white;
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px;
#             width: 80%; margin: auto;
#             box-shadow: 0px 0px 30px rgba(255, 165, 0, 0.6);">
# 
# The **data is ready**, the **tools are set**, and now it’s time to **dive into the unknown**.  
# Just like **Ellie**, you must **navigate through uncertainty**,  
# experiment with different **β-values**, and **uncover the hidden representations** within faces.
# 
# </div>
# 
# <!-- FINAL CALL TO ACTION -->
# <div style="padding: 20px; text-align: center; font-size: 22px; font-weight: bold; color: rgb(255, 183, 76);">
#     You are on your own from this point onwards.  
#     <br> <b>Good luck, survivor.</b> 🏹🔥
# </div>
# 

# %% [markdown]
# ## **🔹 Your Task: Complete the β-VAE Implementation**
# 
# ### **📌 Key Components to Consider**
# 1. **Encoder (`encode` function)**
#    - Takes an input image .
#    - Passes it thorugh **Convolution Layers**
#    - Outputs two vectors:
#      - **Mean (μ):** The predicted mean of the latent distribution.
#      - **Log variance (logσ²):** The predicted variance (log-scale) of the latent distribution.
# 
# 1. **Reparameterization Trick (`reparameterize` function)**
#    - Uses the **mean (μ) and log variance (logσ²)** to create a latent vector **z**.
#    - Adds **random noise** to make the model **stochastic**.
# 
# 2. **Decoder (`decode` function)**
#    - Takes a latent vector **z**.
#    - Passes it through **transposed convolution layers** to reconstruct the image.
# 
# 3. **Forward Pass (`forward` function)**
#    - Takes an input image.
#    - **Encodes → Reparameterizes → Decodes** it.
#    - Returns **the reconstructed image, mean, and log variance**.
# 
# `Note:`: You do not neccseccarily need to follow the structure above , you are free to make whatever functions you require , change constructors values, Adjust Hyperparameters, GO CRAZY (Clicker Symptoms Starting to show xD).Please also look into how different 'latent_dim' values effect your results and why? Currently a default value of 10 is set
# 
# 

# %% [markdown]
# # B-VAE Architecture

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

class BetaVAE(nn.Module):
    def __init__(self, latent_dim=10, beta=1.0):
        """
        Beta-VAE Model

        Args:
            latent_dim (int): Dimension of latent space
            beta (float): Weight for KL divergence
        """
        super(BetaVAE, self).__init__()
        self.latent_dim = latent_dim
        self.beta = beta  # Hyperparameter for disentanglement

        # 🚀 Define the encoder, decoder, and other layers here
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # 32 x 32 x 32
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 64 x 16 x 16
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 128 x 8 x 8
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), # 256 x 4 x 4
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.feature_dim = 256 * 4 * 4
        self.fc_mu = nn.Linear(self.feature_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.feature_dim, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, self.feature_dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # 128 x 8 x 8
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 64 x 16 x 16
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 32 x 32 x 32
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # 3 x 64 x 64
            nn.Sigmoid()
        )

    def encode(self, x):
        """
        Encode input image to latent parameters mu and logvar.
        """
        h = self.encoder(x)
        h = torch.flatten(h, start_dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Sample z using the reparameterization trick.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        """
        Decode latent vector z back to image space.
        """
        h = self.fc_decode(z)
        h = h.view(-1, 256, 4, 4)
        recon_x = self.decoder(h)
        return recon_x

    def forward(self, x):
        """
        Full forward pass: Encode -> Reparameterize -> Decode
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


# %% [markdown]
# # B-VAE Loss

# %%
def beta_vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    Beta-VAE Loss Function
    
    Args:
        recon_x: Reconstructed image
        x: Original image
        mu: Mean of latent distribution
        logvar: Log variance of latent distribution
        beta: KL divergence weighting factor

    Returns:
        Total loss
    """
    batch_size = x.size(0)

    # 🚀 Compute Reconstruction Loss (Mean Squared Error)
    recon_loss = F.mse_loss(recon_x, x, reduction="sum") / batch_size

    # 🚀 Compute KL Divergence Loss
    kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size

    # 🚀 Compute Total Loss
    total_loss = recon_loss + beta * kld_loss

    return total_loss, recon_loss, kld_loss



# %% [markdown]
# # 📌 Training Instructions
# Now that you have implemented the Beta-VAE, it's time to train it on the CelebA dataset.
# ### 🎯 Your Tasks
# - ✅ Train the Beta-VAE with at least 4 different β values (1, 5, 10, 50).
# - ✅ Train for a minimum of 3 epochs (you can train for more).
# - ✅ Log and analyze how different β values affect:
# - Pleas use `tqdm` library to track progress as it can take up to `45 mins of training` on a CPU

# %%
# Training 

# 🚀 1. Define Hyperparameters
# 🚀 2. Initialize Model & Optimizer
# 🚀 3. Define Training Function
# 🚀 4. Define Validation Function
# 🚀 5. Train Model for Each β Value
# 🚀 6. Save the Trained Model


from tqdm.auto import tqdm
import copy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

fixed_beta = 5
latent_dims_to_try = [10, 25, 40]

num_epochs = 3
learning_rate = 1e-3

def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_running = 0.0
    recon_running = 0.0
    kld_running = 0.0
    num_samples = 0

    progress_bar = tqdm(loader, leave=False)

    for images, _ in progress_bar:
        images = images.to(device)
        batch_size = images.size(0)

        optimizer.zero_grad()

        recon_images, mu, logvar = model(images)
        total_loss, recon_loss, kld_loss = beta_vae_loss(
            recon_images, images, mu, logvar, beta=model.beta
        )

        total_loss.backward()
        optimizer.step()

        total_running += total_loss.item() * batch_size
        recon_running += recon_loss.item() * batch_size
        kld_running += kld_loss.item() * batch_size
        num_samples += batch_size

        progress_bar.set_postfix({
            "total": f"{total_loss.item():.3f}",
            "recon": f"{recon_loss.item():.3f}",
            "kld": f"{kld_loss.item():.3f}"
        })

    return {
        "total_loss": total_running / num_samples,
        "recon_loss": recon_running / num_samples,
        "kld_loss": kld_running / num_samples
    }

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_running = 0.0
    recon_running = 0.0
    kld_running = 0.0
    num_samples = 0

    for images, _ in loader:
        images = images.to(device)
        batch_size = images.size(0)

        recon_images, mu, logvar = model(images)
        total_loss, recon_loss, kld_loss = beta_vae_loss(
            recon_images, images, mu, logvar, beta=model.beta
        )

        total_running += total_loss.item() * batch_size
        recon_running += recon_loss.item() * batch_size
        kld_running += kld_loss.item() * batch_size
        num_samples += batch_size

    return {
        "total_loss": total_running / num_samples,
        "recon_loss": recon_running / num_samples,
        "kld_loss": kld_running / num_samples
    }

chapter2_history = {}
chapter2_results = []
chapter2_model_paths = {}

best_latent_dim = None
best_val_total = float("inf")

for latent_dim in latent_dims_to_try:
    print(f"\n{'='*70}")
    print(f"Training Chapter 2 model | beta={fixed_beta} | latent_dim={latent_dim}")
    print(f"{'='*70}")

    model = BetaVAE(latent_dim=latent_dim, beta=fixed_beta).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        "train_total": [],
        "train_recon": [],
        "train_kld": [],
        "val_total": [],
        "val_recon": [],
        "val_kld": []
    }

    best_state_for_this_model = None
    best_metrics_for_this_model = None
    best_val_for_this_model = float("inf")

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, test_loader, device)

        history["train_total"].append(train_metrics["total_loss"])
        history["train_recon"].append(train_metrics["recon_loss"])
        history["train_kld"].append(train_metrics["kld_loss"])

        history["val_total"].append(val_metrics["total_loss"])
        history["val_recon"].append(val_metrics["recon_loss"])
        history["val_kld"].append(val_metrics["kld_loss"])

        print(
            f"Train -> Total: {train_metrics['total_loss']:.4f}, "
            f"Recon: {train_metrics['recon_loss']:.4f}, "
            f"KLD: {train_metrics['kld_loss']:.4f}"
        )
        print(
            f"Test  -> Total: {val_metrics['total_loss']:.4f}, "
            f"Recon: {val_metrics['recon_loss']:.4f}, "
            f"KLD: {val_metrics['kld_loss']:.4f}"
        )

        if val_metrics["total_loss"] < best_val_for_this_model:
            best_val_for_this_model = val_metrics["total_loss"]
            best_metrics_for_this_model = copy.deepcopy(val_metrics)
            best_state_for_this_model = copy.deepcopy(model.state_dict())

    save_path = f"beta{fixed_beta}_latent{latent_dim}.pth"
    torch.save(
        {
            "model_state_dict": best_state_for_this_model,
            "beta": fixed_beta,
            "latent_dim": latent_dim,
            "image_size": (3, 64, 64)
        },
        save_path
    )

    chapter2_model_paths[latent_dim] = save_path
    chapter2_history[latent_dim] = history

    chapter2_results.append({
        "Beta Value": fixed_beta,
        "Latent Dim": latent_dim,
        "Total Loss": best_metrics_for_this_model["total_loss"],
        "KL Divergence": best_metrics_for_this_model["kld_loss"],
        "Reconstruction Loss": best_metrics_for_this_model["recon_loss"]
    })

    if best_metrics_for_this_model["total_loss"] < best_val_total:
        best_val_total = best_metrics_for_this_model["total_loss"]
        best_latent_dim = latent_dim

print("\nChapter 2 training complete.")
print(f"Best latent dimension based on lowest test total loss: {best_latent_dim}")
print("Saved model files:", chapter2_model_paths)


# %% [markdown]
# ## 📊 **Logging Your Results**
# 
# Once you have trained your **β-VAE** model with different β values, log your results in a table format like the one below.
# 
# |   **Beta Value** |   **Total Loss** |   **KL Divergence** |   **Reconstruction Loss** |
# |:--------------:|:-------------:|:----------------:|:----------------------:|
# | 1  | 1189.31 | 32.7504 | 1156.56 |
# | 5  | 1261.73 | 22.6921 | 1148.27 |
# | 10 | 1330.06 | 18.7226 | 1142.84 |
# | 50 | 1837.18 | 10.5795 | 1308.21 |
# 
# ### 📌 **How to Interpret Your Table**
# - **Total Loss**: The overall loss for the VAE combining both **reconstruction loss** and **KL divergence**.
# - **KL Divergence**: How much the learned latent space deviates from a normal Gaussian distribution.
# - **Reconstruction Loss**: Measures how well the model reconstructs the input images.
# 
# 📢 **Your task is to analyze how the KL Divergence and Reconstruction Loss change as β increases!**
# 

# %%
## log Your Own results in the same way as shown above


chapter2_results_df = pd.DataFrame(chapter2_results)
chapter2_results_df = chapter2_results_df.sort_values(by="Latent Dim").reset_index(drop=True)

for col in ["Total Loss", "KL Divergence", "Reconstruction Loss"]:
    chapter2_results_df[col] = chapter2_results_df[col].round(4)

print("Chapter 2 Results Table")
chapter2_results_df





# %% [markdown]
# ### 🧩 **Visualizing Disentangled Latent Factors**  
# 
# Now that you have trained your **β-VAE**, it's time to **explore the latent space** and visualize how different latent factors influence image generation!  
# 
# ### 🔍 **What You Need to Do:**  
# 1️⃣ **Select a Base Latent Vector**:  
#    - Start with a vector **initialized to zeros** (or another meaningful initialization).  
#    - This represents the "average" or neutral latent space representation.  
# 
# 2️⃣ **Vary One Latent Dimension at a Time**:  
#    - Change the value of **one latent dimension** while keeping all others fixed.  
#    - Observe how this affects the generated images.  
# 
# 3️⃣ **Generate Multiple Samples**:  
#    - Choose a **suitable range** for variation (e.g., **between -3 and 3**).  
#    - Sample **at least 10 variations** across this range.  
# 
# 4️⃣ **Plot the Results in a Grid**:  
#    - Each **row** should represent a different latent dimension.  
#    - Each **column** should represent a different sampled value within the chosen range.  
#    - Label the axes appropriately for interpretation.  
# 
# ### 🎯 **Goal:**  
# Your goal is to **interpret how different latent dimensions affect image generation**.  
# - Do some dimensions **control specific attributes** (e.g., smiling, hair color, face shape)?  
# - Are some dimensions **more interpretable** than others?  
# - Does increasing β make disentanglement clearer?  
# 
# 📝 **Experiment with different variation ranges and observe how your β-VAE captures meaningful factors of variation!**  
# 
# 🔥 **Time to unlock the secrets of the latent space!** 🚀
# 

# %%
def visualize_disentangled_latent_factors(model, latent_dim, num_samples=10, variation_range=(-3, 3)):
    """
    Visualize disentangled latent factors by varying one latent dimension.

    Parameters:
    - model: Trained β-VAE model.
    - latent_dim: Number of latent dimensions in the model.
    - num_samples: Number of samples to generate per latent dimension.
    - variation_range: Range of values to vary for each latent dimension.
    """
    model.eval()

    #--------------------------------------------------------------------------------------------------------
    # CODE HERE

    traversal_values = torch.linspace(
        variation_range[0], variation_range[1], steps=num_samples, device=device
    )

    base_z = torch.zeros(1, latent_dim, device=device)

    fig, axes = plt.subplots(
        latent_dim, num_samples,
        figsize=(1.5 * num_samples, 1.5 * latent_dim)
    )

    if latent_dim == 1:
        axes = np.expand_dims(axes, axis=0)
    if num_samples == 1:
        axes = np.expand_dims(axes, axis=1)

    with torch.no_grad():
        for dim in range(latent_dim):
            for j, value in enumerate(traversal_values):
                z = base_z.clone()
                z[0, dim] = value

                generated = model.decode(z)[0].detach().cpu().permute(1, 2, 0).numpy()
                generated = np.clip(generated, 0, 1)

                axes[dim, j].imshow(generated)
                axes[dim, j].axis("off")

                if dim == 0:
                    axes[dim, j].set_title(f"{value.item():.2f}", fontsize=8)

            axes[dim, 0].set_ylabel(f"z{dim+1}", fontsize=8, rotation=0, labelpad=20)

    plt.tight_layout()
    plt.show()


def load_trained_beta_vae(model_path, latent_dim, beta):
    checkpoint = torch.load(model_path, map_location=device)

    model = BetaVAE(latent_dim=latent_dim, beta=beta).to(device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model

#--------------------------------------------------------------------------------------------------------


chapter2_traversal_configs = [
    {"latent_dim": 10, "variation_range": (-4, 4), "num_samples": 9},
    {"latent_dim": 10, "variation_range": (-2, 2), "num_samples": 11},
    {"latent_dim": 10, "variation_range": (-6, 6), "num_samples": 7},

    {"latent_dim": 25, "variation_range": (-4, 4), "num_samples": 9},
    {"latent_dim": 25, "variation_range": (-2, 2), "num_samples": 11},
    {"latent_dim": 25, "variation_range": (-6, 6), "num_samples": 7},

    {"latent_dim": 40, "variation_range": (-4, 4), "num_samples": 9},
    {"latent_dim": 40, "variation_range": (-2, 2), "num_samples": 11},
    {"latent_dim": 40, "variation_range": (-6, 6), "num_samples": 7},
]

for cfg in chapter2_traversal_configs:
    latent_dim = cfg["latent_dim"]
    num_samples = cfg["num_samples"]
    variation_range = cfg["variation_range"]

    print(
        f"Traversal Grid | beta={fixed_beta} | latent_dim={latent_dim} | "
        f"range={variation_range} | samples={num_samples}"
    )

    model = load_trained_beta_vae(
        model_path=chapter2_model_paths[latent_dim],
        latent_dim=latent_dim,
        beta=fixed_beta
    )

    visualize_disentangled_latent_factors(
        model,
        latent_dim=latent_dim,
        num_samples=num_samples,
        variation_range=variation_range
    )


# %% [markdown]
# <div style="text-align: center;">
#     <h1 style="color: rgb(173, 216, 230); font-size: 50px; font-weight: bold;">
#         ❄️ <span style="color: white;">Chapter 3</span> - 
#         <span style="color: rgb(173, 216, 230);">Winter</span> ❄️
#         <span style="color: white;">[30 Points]</span>
#     </h1>
#     <hr style="height: 8px; width: 80%; background: linear-gradient(to right, white, rgb(173, 216, 230), white); border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 

# %% [markdown]
# <!-- SPORE WARNING HEADER -->
# <div style="width: 100%; text-align: center;">
#     <h1 style="color: rgb(248, 247, 249); font-size: 50px; font-weight: bold;">
#         ☣️ <b>WATCH OUT!</b>  
#         <span style="color: rgb(130, 89, 214);">
#             🦠 SPORES AHEAD!  
#         </span>  
#         <span style="color: rgb(255, 255, 255);">
#             If You Breathe…....... <b>You’re Done!</b> 💀  
#         </span>
#     </h1>
#     <hr style="height: 8px; width: 100%; background: linear-gradient(to right, white, rgb(130, 89, 214), white); border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 
# <!-- SPORE-INFESTED IMAGES -->
# <div style="text-align: center;">
#     <img src="TLOU8.jpg" style="width: 48%; height: 1100px; filter: brightness(80%) contrast(110%) saturate(120%); margin-right: 10px; border: 5px solid rgb(130, 89, 214);">
#     <img src="TLOU7.jpg" style="width: 48%; height: 1100px; filter: brightness(80%) contrast(110%) saturate(120%); border: 5px solid rgb(130, 89, 214);">
# </div>
# 
# <!-- SPORE LORE WITH DRAMATIC BACKGROUND -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white; 
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; 
#             width: 80%; margin: auto; 
#             box-shadow: 0px 0px 30px rgba(130, 89, 214, 0.6);">
#     
# <b>Ellie moves cautiously through the ruins of Hollywood.</b>  
# A dead city, swallowed by time. Silent. Abandoned.  
# 
# Until she sees it—  
# 
# A <b>thick, swirling mist</b> floating in the dim light.  
# Particles drift in the air like specks of **death itself**.  
# 
# 🦠 **SPORES.** Thick. Dense. **Lethal.**  
# 
# She tightens her mask.  
# Her breath slows. **She has to move forward.**  
# 
# Every inch of the air is <b>infected</b>,  
# the last whispers of a world long gone.  
# 
# </div>
# 
# <!-- SUBHEADING: WHAT ARE SPORES? -->
# <div style="padding: 10px; text-align: center;">
#     <h2 style="color: white; font-size: 30px; font-weight: bold;">
#         🦠 <b>What Are Spores?</b>  
#     </h2>
# </div>
# 
# <!-- SPORE LORE WITH DRAMATIC BACKGROUND -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white; 
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; 
#             width: 80%; margin: auto; 
#             box-shadow: 0px 0px 30px rgba(130, 89, 214, 0.6);">
#     
# <b>According to <span style="color: rgb(130, 89, 214);">The Last of Us lore</span></b>, Spores are  
# <b>airborne fungal particles</b> carrying the Cordyceps infection.  
# They <b>linger in enclosed spaces</b>, unseen, yet deadly.  
# 
# <br>  
# 
# 💀 <b>Without protection, exposure to Spores is a death sentence.</b> 💀  
# 
# <br>
# 
# Ellie, immune yet suffocating in the thick air, moves cautiously.  
# 
# <br>
# 
# <b>The air tastes wrong. The silence is suffocating.</b>  
# 
# <br>
# 
# Then—  
# 
# <br>
# 
# 🚨 <b>This is where everything changes.</b> 🚨  
# 
# </div>
# 
# 
# <!-- SUBHEADING: NO MORE SKELETON CODE -->
# <div style="padding: 10px; text-align: center;">
#     <h2 style="color: white; font-size: 30px; font-weight: bold;">
#         💀 <b>NO MORE SKELETON CODE!</b> 💀
#     </h2>
# </div>
# 
# <!-- CINEMATIC BLOCK -->
# <div style="padding: 30px; font-size: 22px; color: white; 
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; 
#             width: 80%; margin: auto; 
#             box-shadow: 0px 0px 30px rgba(130, 89, 214, 0.6);">
#     <b>With limited visibility, no outside help, and nowhere to run…</b>  
#     Ellie must rely on her instincts.  
#     <b>And so must YOU.</b>  
# </div>
# 
# <!-- FINAL MESSAGE -->
# <div style="padding: 30px; font-size: 22px; color: white; 
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; 
#             width: 80%; margin: auto; 
#             box-shadow: 0px 0px 30px rgba(130, 89, 214, 0.6);">
#     She <b>must</b> find the WLF. She <b>must</b> finish what she started.  
#     <b>You have unfinished business too.</b>  
# </div>
# 

# %% [markdown]
# <div style="width: 100%; text-align: center;">
# <h1 style="color:rgb(244, 244, 245); font-size: 40px; font-weight: bold;">
#     <span style="text-decoration-color: white;">Let's Continue the: 
#     <span style="color:rgb(130, 89, 214);">Hunt</span></span> 🐾
# </h1>
# <hr style="height: 10px; width: 100%; background-color: white; border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>

# %% [markdown]
# ## 🛠️ **Your Task: Analyzing Disentangled Representations Across β Values**  
# 
# Ellie has learned to distinguish the **Infected from the WLF** using deep learning, but now she must **fine-tune her approach**. Different **β-values** result in different **levels of disentanglement**—your job is to analyze and visualize them.
# 
# ---
# 
# ## **🎯 What You Need to Do:**
# 1️⃣ **Train a β-VAE model** for at least **4 different β values** (1, 5, 10, 50). --> No need to do this again if you already did it above then just use those models.
# 2️⃣ **Run the training process** for **at least 3 epochs** (you can train for longer).  --> Same procedure as above , i am just repeating the steps incase you do not want to scroll above.
# 3️⃣ **Save each trained model** separately. --> Ideally you should have done this before but not my fault if you did not , please train again then. No Way around this. 
# 4️⃣ **Visualize the effect of β** on the learned latent space:  
#    - Pick a **suitable variation range** (e.g., -3 to 3).  
#    - Generate and plot **disentangled latent factors** for **each β value**.  
# 5️⃣ **Compare the results**—observe **how β affects disentanglement** and reconstruction quality.
# 
# ---
# 
# ## **📊 Visualizing the Disentangled Latent Factors**  
# 
# For each trained model, you must **vary each latent dimension** and generate corresponding images. The goal is to see **how different features change** when we tweak the latent variables.
# 
# 🚀 **Your final visualization should include:**
# - **Separate plots for each β value**.
# - **Variations across latent dimensions**.
# - **A comparison of how different β values affect feature disentanglement**.
# 
# ---
# 
# 💀 **Ellie's revenge isn't over yet**—and neither is your task!  
# 🔥 **Push forward, complete the visualizations, and see the true power of β-VAE!**  
# 
# ---

# %%
# Code

chosen_latent_dim = best_latent_dim
chapter3_beta_values = [1, 5, 10, 50]

print(f"Best latent dimension selected from Chapter 2: {chosen_latent_dim}")

chapter3_history = {}
chapter3_results = []
chapter3_model_paths = {}

for beta in chapter3_beta_values:
    if beta == fixed_beta and chosen_latent_dim in chapter2_model_paths:
        save_path = chapter2_model_paths[chosen_latent_dim]
        chapter3_model_paths[beta] = save_path

        reused_row = None
        for row in chapter2_results:
            if row["Beta Value"] == fixed_beta and row["Latent Dim"] == chosen_latent_dim:
                reused_row = row
                break


        chapter3_results.append({
            "Beta Value": beta,
            "Latent Dim": chosen_latent_dim,
            "Total Loss": reused_row["Total Loss"],
            "KL Divergence": reused_row["KL Divergence"],
            "Reconstruction Loss": reused_row["Reconstruction Loss"]
        })

        if chosen_latent_dim in chapter2_history:
            chapter3_history[beta] = chapter2_history[chosen_latent_dim]

        print(f"Reused existing model: {save_path}")
        continue

    print(f"\n{'='*70}")
    print(f"Training Chapter 3 model | beta={beta} | latent_dim={chosen_latent_dim}")
    print(f"{'='*70}")

    model = BetaVAE(latent_dim=chosen_latent_dim, beta=beta).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        "train_total": [],
        "train_recon": [],
        "train_kld": [],
        "val_total": [],
        "val_recon": [],
        "val_kld": []
    }

    best_state_for_this_model = None
    best_metrics_for_this_model = None
    best_val_for_this_model = float("inf")

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, test_loader, device)

        history["train_total"].append(train_metrics["total_loss"])
        history["train_recon"].append(train_metrics["recon_loss"])
        history["train_kld"].append(train_metrics["kld_loss"])

        history["val_total"].append(val_metrics["total_loss"])
        history["val_recon"].append(val_metrics["recon_loss"])
        history["val_kld"].append(val_metrics["kld_loss"])

        print(
            f"Train -> Total: {train_metrics['total_loss']:.4f}, "
            f"Recon: {train_metrics['recon_loss']:.4f}, "
            f"KLD: {train_metrics['kld_loss']:.4f}"
        )
        print(
            f"Test  -> Total: {val_metrics['total_loss']:.4f}, "
            f"Recon: {val_metrics['recon_loss']:.4f}, "
            f"KLD: {val_metrics['kld_loss']:.4f}"
        )

        if val_metrics["total_loss"] < best_val_for_this_model:
            best_val_for_this_model = val_metrics["total_loss"]
            best_metrics_for_this_model = copy.deepcopy(val_metrics)
            best_state_for_this_model = copy.deepcopy(model.state_dict())

    save_path = f"beta{beta}_latent{chosen_latent_dim}.pth"
    torch.save(
        {
            "model_state_dict": best_state_for_this_model,
            "beta": beta,
            "latent_dim": chosen_latent_dim,
            "image_size": (3, 64, 64)
        },
        save_path
    )

    chapter3_model_paths[beta] = save_path
    chapter3_history[beta] = history

    chapter3_results.append({
        "Beta Value": beta,
        "Latent Dim": chosen_latent_dim,
        "Total Loss": best_metrics_for_this_model["total_loss"],
        "KL Divergence": best_metrics_for_this_model["kld_loss"],
        "Reconstruction Loss": best_metrics_for_this_model["recon_loss"]
    })

chapter3_results_df = pd.DataFrame(chapter3_results).sort_values(by="Beta Value").reset_index(drop=True)

for col in ["Total Loss", "KL Divergence", "Reconstruction Loss"]:
    chapter3_results_df[col] = chapter3_results_df[col].round(4)

print("\nChapter 3 Results Table")
chapter3_results_df
















# %%
# Code 

chapter3_variation_range = (-3.5, 3.5)
chapter3_num_samples = 11

print(f"Traversal settings for Chapter 3 -> latent_dim={chosen_latent_dim}, "
      f"range={chapter3_variation_range}, samples={chapter3_num_samples}")

for beta in chapter3_beta_values:
    print(f"\nTraversal Grid: β={beta}, latent_dim={chosen_latent_dim}")

    model = load_trained_beta_vae(
        model_path=chapter3_model_paths[beta],
        latent_dim=chosen_latent_dim,
        beta=beta
    )

    visualize_disentangled_latent_factors(
        model=model,
        latent_dim=chosen_latent_dim,
        num_samples=chapter3_num_samples,
        variation_range=chapter3_variation_range
    )

















# %%
# Code  

@torch.no_grad()
def compare_reconstructions_across_betas(model_paths, beta_values, latent_dim, loader, num_images=5):
    images, _ = next(iter(loader))
    images = images[:num_images].to(device)

    fig, axes = plt.subplots(len(beta_values) + 1, num_images, figsize=(3 * num_images, 3 * (len(beta_values) + 1)))

    for j in range(num_images):
        img = images[j].detach().cpu().permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        axes[0, j].imshow(img)
        axes[0, j].axis("off")
        if j == 0:
            axes[0, j].set_ylabel("Original", fontsize=12)

    for i, beta in enumerate(beta_values, start=1):
        model = load_trained_beta_vae(
            model_path=model_paths[beta],
            latent_dim=latent_dim,
            beta=beta
        )
        recon_images, _, _ = model(images)

        for j in range(num_images):
            recon = recon_images[j].detach().cpu().permute(1, 2, 0).numpy()
            recon = np.clip(recon, 0, 1)
            axes[i, j].imshow(recon)
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_ylabel(f"β={beta}", fontsize=12)

    plt.suptitle(f"Reconstruction Comparison Across β Values | latent_dim={latent_dim}", fontsize=16)
    plt.tight_layout()
    plt.show()


compare_reconstructions_across_betas(
    model_paths=chapter3_model_paths,
    beta_values=chapter3_beta_values,
    latent_dim=chosen_latent_dim,
    loader=test_loader,
    num_images=5
)

print("\nSaved model files for Part 1A:")
for beta in sorted(chapter3_model_paths.keys()):
    print(chapter3_model_paths[beta])














# %% [markdown]
# the last plot is in increasing order B=1 to B=50

# %% [markdown]
# <!-- EXPLANATION REQUEST HEADER -->
# <div style="width: 100%; text-align: center;">
#     <h2 style="color: white; font-size: 30px; font-weight: bold;">
#         📝 <b>Please Explain Your Results in Full Detail in the Markdown Below</b> 📝
#     </h2>
# </div>
# 
# <!-- INSTRUCTION BLOCK -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white; 
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; 
#             width: 80%; margin: auto; 
#             box-shadow: 0px 0px 30px rgba(130, 89, 214, 0.6);">
#     
# <b>Provide a thorough breakdown of your results.</b>  
# Explain every aspect, including:  
# 
# - ✅ **Architecture Choice** – Why did you choose this specific architecture? 
# - ✅ **Observations** – What do the numbers and trends indicate?  
# - ✅ **Patterns** – Are there any significant trends in your results?  
# - ✅ **Comparison** – How do your findings compare to expected outcomes?  
# - ✅ **Errors/Anomalies** – Any unexpected results? Why might they have occurred?  
# - ✅ **Insights** – What conclusions can you draw from these results?  
# 
# Take your time to articulate **every detail clearly and concisely**.  
# 
# </div>
# 

# %% [markdown]
# 
# B-VAE architecture is used because it makes sense as the image dataset we are working with have strong spatial features so convolutioanl layers will be beneficial in capturing details like the facial structure,pose,texture better than simple fcnn.Using a VAE instead of a normal AE will allow us to learn the structured latent space,and the Beta param helps control the tradeoff bw recon and disentanglement which is the main idea of this task.From the latent dim experiment, where we kept beta=5, we can see how increasing latent size improves performance as total loss drops from 351.3 for dim 10 drops to 328.74 for dim 40, and the recon loss also decreases significantly which means models captures more detail.The KL div increases slightly as latent size increases as expected since the model has more capacity to encode info. When comparing diff Beta values, there is a clear pattern,when Beta increases KL div decreases from 52.79 at beta=1 to 2.39 at beta=50, which shows stronger regularization of latent space.But, recon loss increases a lot from 150.96 at beta=1 to 514.91 at beta=50, meaning images become worse nd more blurry which matches the expected beta-VAE behaviour,where low Beta focuses on recon quality while high Beta encourages disentanglement but sacrifices some detail.The middle values like beta=5 and beta=10 give a better balance. the latent traversals also support my words,as higher Beta shows more controlled and interpretable changes in features but lower Beta can show more mixed or entangled changes.A limitation is that the model was trained only for 3 epochs on cpu so results may not have reached an optimum and reconstructions may still look slight blurry.plus, the total loss increases with Beta,because of the scaling so its more meaningfulto compare reconstruction loss and KL div separately.Overall the results clearly show the tradeoff bw reconstruction and disentanglement and the best setup here looks to be the latent dim of 40 and Beta either 5 or 10,which will give a reasonable balance between image quality and structutedlatent space.

# %% [markdown]
# <!-- CHAPTER 3 HEADER -->
# <div style="text-align: center;">
#     <h1 style="color: rgb(255, 165, 0); font-size: 50px; font-weight: bold;">
#         🍂 <span style="color: white;">Chapter 4</span> -  
#         <span style="color: rgb(255, 165, 0);">Autumn</span> 🍂
#         <span style="color: white;">[10 Points]</span>
#     </h1>
#     <hr style="height: 8px; width: 80%; background: linear-gradient(to right, white, rgb(255, 165, 0), white); border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 
# <!-- REFLECTION QUESTIONS BLOCK -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white; 
#             background: rgba(0, 0, 0, 0.6); border-radius: 15px; 
#             width: 80%; margin: auto; 
#             box-shadow: 0px 0px 30px rgba(255, 165, 0, 0.6);">
#     
# <b>Now that you have reached Autumn, it's time to reflect.</b>  
# Answer the following questions thoughtfully:  

# %% [markdown]
# ## 🔍 Reflection Question 1
# ### How does increasing β affect disentanglement and reconstruction quality? Please provide a detailed response (Max 100 Words)
# 
# Ans:
# Increasing beta strengthens KL div term which forces the latent space to follow a more structured and independent representation which improves disentanglement.As Beta increases individual latent dims seem to control more distinct features such as pose or brightness.But,cost of recon quality is downgraded as the model is more constrained and cannot freely encode all image details.This ends up in blurrier and less accurate reconstructions while for lower Beta values, reconstruction is better but it will lead to more entangled latent representations.So changing Beta values create a tradeoff bw disentanglement and recon accuracy.As seen in the results KL decreases from around 52.79 at beta=1 to 2.40 at beta=50 showing stronger regularization.As Beta increases individual latent dims seem to control more distinct features such as pose or brightness in the traversals.But cost of recon quality is downgraded as recon loss increases from 150.96 to 514.91 and images become visibly blurrier.

# %% [markdown]
# ## 🔍 Reflection Question 2
# ### Identify and discuss the limitations of β-VAE, such as loss of fine-grained details in reconstructions or failure to disentangle specific factors. Please provide a detailed response (Max 100 Words)
# 
# Ans: 
# 
# Beta VAE often struggles with this tradeoff bw disentanglement and recon quality, as Beta increases the model prioritizes a structured latent space which leads to loss of fine grained details and the reconstructions are blurrier.It may also fail to fully disentangle some factors becuase some attributes in the data set like age gender etc are correlated which makes independant representation difficultg.Plus, some latent dims can become inactive under high Beta which reduces model's capacity. Limited training time and model capacity can also restrict performance which prevents models from achieving both high quality reconstructions and perfect disentanglement at the same time.some latent dims can become inactive at high Beta as KL becomes very low (around 2.40) reducing capacity.Limited training epochs and model size also restrict performance so model cannot achieve both sharp reconstructions and perfect disentanglement at the same time

# %% [markdown]
# 

# %% [markdown]
# <!-- FINAL MISSION HEADER -->
# <div style="text-align: center;">
#     <h1 style="color: rgb(255, 215, 0); font-size: 55px; font-weight: bold;">
#         🎯 <span style="color: white;">Mission Accomplished!</span>  
#     </h1>
#     <h2 style="color: rgb(255, 140, 0); font-size: 40px; font-weight: bold;">
#         <b>The Last of Us: DL Edition Ends Here</b> 🎮🔥
#     </h2>
#     <hr style="height: 10px; width: 80%; background: linear-gradient(to right, white, rgb(255, 140, 0), white); border: none; margin-top: 10px; margin-bottom: 10px;">
# </div>
# 
# <!-- STORY CLOSURE --> 
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white; background: rgba(0, 0, 0, 0.7); border-radius: 15px; width: 80%; margin: auto; box-shadow: 0px 0px 40px rgba(255, 140, 0, 0.7);">
# <b>A Tale of Vengeance, Survival, and AI</b>
# 
# The journey was <b>brutal</b>, the road was <b>long</b>, but <b>Ellie never faltered</b>.
# Through <b>blood, sweat, and deep learning</b>, she <b>saw her mission through to the end</b>.
# 
# With the power of Variational Autoencoders (VAEs), she uncovered hidden enemies, infiltrating their ranks and exposing those who lurked in the shadows.
# The very faction that had <b>taken everything from her</b>—that shattered the last remnants of her world—had now been <b>brought to justice</b>.
# 
# 💔 <b>For those she lost. For those still fighting.</b> 💔
# 
# </div> <!-- SUBHEADING: HOW DID ELLIE USE DL? --> <div style="padding: 10px; text-align: center;"> <h2 style="color: white; font-size: 30px; font-weight: bold;"> 🔬 <b>How Did Ellie Use Deep Learning to Complete Her Mission?</b> </h2> </div> <!-- CINEMATIC STORY BLOCK --> <div style="padding: 30px; text-align: justify; font-size: 22px; color: white; background: rgba(0, 0, 0, 0.7); border-radius: 15px; width: 80%; margin: auto; box-shadow: 0px 0px 40px rgba(255, 140, 0, 0.7);">
# 🔥 <b>In a world where survival depends on identifying the enemy</b>, Ellie turned to deep learning for answers.
# 
# - ✅ Using a β-VAE, she <b>disentangled hidden facial attributes</b> and <b>revealed those who wished to stay hidden</b>.
# - ✅ She experimented with different <b>β values</b>, learning how the model traded off between <b>accuracy and interpretability</b>.
# - ✅ With enough training, she <b>decoded the WLF's disguises</b>, proving that <b>no mask, no shadow, no camouflage could stop the power of AI</b>.
# 
# Her mission was not just about revenge, but about ensuring no one else suffered the same fate.
# With the memory of the fallen in her heart and science in her hands, she rewrote fate itself.
# 
# ⚔️ <b>Justice has been served.</b>
# 🎮 The Last of Us: AI Edition has come to a close.
# 
# 🥀 For those we've lost. For those still standing. 🥀
# 
# </div>
# 
# 
# <!-- MARKING CRITERIA -->
# <div style="padding: 10px; text-align: center;">
#     <h2 style="color: white; font-size: 35px; font-weight: bold;">
#         📜 <b>Marking Criteria & Submission Guidelines</b>  
#     </h2>
# </div>
# 
# <!-- CRITERIA BLOCK -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white;
#             background: rgba(0, 0, 0, 0.7); border-radius: 15px;
#             width: 80%; margin: auto;
#             box-shadow: 0px 0px 40px rgba(255, 140, 0, 0.7);">
# 
# ## 📊 **How Will You Be Evaluated?**  
# 
# Unlike previous parts of the assignment, there are **no strict benchmarks** (e.g., specific loss values).  
# This part is **open-ended**, meaning **multiple correct implementations exist**.  
# 
# ✅ **We will assess your work based on the following:**  
# - **Architecture choices**: How well have you structured your VAE model?  
# - **Results**: How effectively does your model learn meaningful latent representations?  
# - **Quality of Visualizations**: The true measure of your model's success is in its ability to **clearly separate different features**. Your plots should **demonstrate disentanglement effectively**.  
# 
# </div>
# 
# <!-- SUBMISSION REQUIREMENTS -->
# <div style="padding: 10px; text-align: center;">
#     <h2 style="color: white; font-size: 30px; font-weight: bold;">
#         📂 <b>Submission Requirements</b>  
#     </h2>
# </div>
# 
# <!-- SUBMISSION INSTRUCTIONS BLOCK -->
# <div style="padding: 30px; text-align: justify; font-size: 22px; color: white;
#             background: rgba(0, 0, 0, 0.7); border-radius: 15px;
#             width: 80%; margin: auto;
#             box-shadow: 0px 0px 40px rgba(255, 140, 0, 0.7);">
# 
# ### 1️⃣ **Model Checkpoints**  
# 📌 **Save all 4 trained models** (one for each β value) and upload them to **Dropbox** under your name.  
# - **File format**: `.zip`  
# - **Naming format**: `<RollNumber>_PA3_1A_Models.zip`  
# 
# ### 2️⃣ **Notebook Submission**  
# 📌 Submit **this notebook and its Python file** (`.ipynb` and `.py`) on **LMS** with the rest of the assignment.  
# 
# </div>
# 
# <!-- FINAL CONGRATULATIONS BLOCK -->
# <div style="padding: 30px; font-size: 22px; color: white;
#             background: rgba(0, 0, 0, 0.7); border-radius: 15px;
#             width: 80%; margin: auto;
#             box-shadow: 0px 0px 40px rgba(255, 140, 0, 0.7); text-align: center; font-weight: bold;">
#     
# 🔥 **If you’ve made it this far, congratulations!**  
# You’ve successfully implemented a **β-VAE**, explored its impact, and helped Ellie on her quest.  
# 
# 👑 <b>You are now a true deep learning survivor.</b>  
# 
# 🚀 **See you in the next adventure!**  
# 
# </div>
# 


