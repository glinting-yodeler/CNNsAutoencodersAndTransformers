# Deep Learning Labs · CS437

Six programming assignments spanning convolutional networks, representation learning, generative models, transformers, model compression and federated learning. These are course submissions organized by topic so that each notebook can be inspected independently.

| Folder | Work covered |
| --- | --- |
| [`pa1-cnns/`](pa1-cnns/) | Convolution and cross-entropy from scratch; standard and bottleneck CNNs; a smaller PyTorch CNN with GradCAM; PCA analysis and initialization of convolutional filters. |
| [`pa2-autoencoders/`](pa2-autoencoders/) | Linear/convolutional autoencoders for image reconstruction and denoising; CT segmentation with a U-Net comparison. |
| [`pa3-gans/`](pa3-gans/) | GAN generation and latent interpolation; CycleGAN translation and ablations; DCGAN and WGAN-GP mode-collapse experiments. |
| [`pa4-transformers/`](pa4-transformers/) | Language and vision transformer components, sparse and temperature-scaled attention, and a hybrid CNN/ViT comparison. |
| [`pa5-diffusion/`](pa5-diffusion/) | DDPM/DDIM sampling, latent diffusion, class conditioning, and adaptive correction of latent drift. |
| [`pa6-compression-federated/`](pa6-compression-federated/) | Pruning, knowledge distillation, FedAvg/FedProx, and a fairness-aware aggregation challenge. |

## Selected results

In PA6's recorded comparison, a distilled-and-pruned ResNet-18 achieved **61.63% CIFAR-100 accuracy** with **3,375,135 nonzero parameters** and **69.9% sparsity**. The FedAvg baseline's worst-client accuracy was **77.5%**, compared with **80.0%** for the fairness-aware aggregation method in the reported experiment; its client-accuracy variance fell from **0.0055 to 0.0012**. These are assignment-specific measurements, not independent benchmark claims.

## Reading and running the work

Each folder contains the submitted notebooks; Python exports are included where they passed a syntax check. Notebook outputs and embedded generated images were cleared to keep Git manageable. The figures, training traces and data that appeared only as notebook outputs are therefore not reproduced in this copy. The source assignment data, model checkpoints, and several external datasets are also excluded. To rerun an assignment, follow its notebook's dataset and environment setup and supply the relevant data and packages (primarily PyTorch, NumPy and scikit-learn).

The notebooks contain course prompts as well as student implementations. They are educational experiments, not a single deployable library.
