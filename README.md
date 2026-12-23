# Neural Representations and Transformers

Three CS437 Deep Learning assignments exploring how models build and use representations, from convolutional filters through autoencoder latent spaces to transformer attention.

- [`pa1-cnns/`](pa1-cnns/): implemented convolution and cross-entropy from scratch, compared standard and bottleneck CNNs, trained a compact PyTorch CNN, inspected GradCAM explanations, and studied PCA-based feature analysis and filter initialization.
- [`pa2-autoencoders/`](pa2-autoencoders/): trained linear and convolutional autoencoders for reconstruction and denoising, then compared segmentation approaches, including a U-Net, on liver CT slices.
- [`pa4-transformers/`](pa4-transformers/): implemented language and vision transformer components; experimented with top-k sparse attention, temperature scaling, CNN patch stems and patch-size choices.

Each folder contains the submitted notebooks and any Python exports that passed syntax checks. Saved notebook outputs and generated images were removed to make the source practical to review; datasets and checkpoints are not included. Follow each notebook's dataset preparation and package setup to rerun its experiments. These are course assignments rather than a single integrated application.
