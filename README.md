# 🎨 GAN-Gogh: Artistic Style Transfer with CycleGAN

A PyTorch implementation of a Cycle-Consistent Adversarial Network (CycleGAN) for unpaired image-to-image translation, trained to transform photographs into the iconic style of Vincent van Gogh's paintings.

---

## 🌟 Project Showcase: Photo to Van Gogh

This project successfully learns a mapping from the domain of real-world photographs to the artistic domain of Van Gogh paintings. The model effectively captures the characteristic color palette, swirly brushstrokes, and textural elements of his work.

Due to computational limitations, the model was trained for **50 epochs**. This was sufficient to achieve excellent results for the photo-to-painting translation.

### Results at 50 Epochs

| Original Photograph | Generated Van Gogh Style |
| :---: | :---: |
| ![4b](https://github.com/user-attachments/assets/2672adbe-5a15-4f4e-8b32-54fb69dc1f17) | <img width="256" height="235" alt="4" src="https://github.com/user-attachments/assets/73094434-42b7-4d58-8e73-1614ad2925bb" /> |
| ![2b](https://github.com/user-attachments/assets/c834e21d-7746-4a9f-a4a1-569a02038f69) | <img width="256" height="235" alt="2" src="https://github.com/user-attachments/assets/f6a904a1-a871-45aa-aed1-abad86400cb3" />|



### A Note on the Reverse Translation (Van Gogh to Photo)

Translating a painting back into a photorealistic image is a significantly more complex task, as the model must "hallucinate" fine details that were never present in the source painting. While the model shows early signs of learning this reverse mapping, the 50-epoch training duration was not sufficient to produce a coherent photorealistic output. Achieving good results on this front would be a key goal for future work with extended training time.

---

## 🏗️ Architecture and Implementation

This project is built as a modular and well-documented Python application.

* **Model:** The core architecture is a CycleGAN based on the original paper, ["Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks"](https://arxiv.org/abs/1703.10593) by Zhu et al.
* **Framework:** Built entirely in **PyTorch**.
* **Key Improvement:** The generator utilizes **Resize-Convolution** for its upsampling blocks instead of `ConvTranspose2d`. This modern technique helps prevent the "checkerboard artifacts" common in GAN-generated images, leading to smoother and more visually appealing results.
* **Training:** The model was trained using the LSGAN loss (Mean Squared Error) for the adversarial component, combined with a cycle consistency loss and an identity loss.

---

## 🚀 Getting Started

Follow these instructions to set up the project and run the training yourself.

### 1. Prerequisites

* Python 3.9+
* PyTorch
* An NVIDIA GPU with CUDA support is highly recommended.

### 2. Clone the Repository

```bash
git clone [https://github.com/Anany25/Photo-to-VanGogh-GAN/](https://github.com/Anany25/Photo-to-VanGogh-GAN/)
cd Photo-to-VanGogh-GAN
```
### 3. Set Up a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```
### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Dataset Structure
Download the vangogh2photo dataset. Your data directory should be structured as follows:
```bash
data/
└── vangogh2photo/
    ├── trainA/  (Van Gogh training images)
    ├── trainB/  (Real photo training images)
    ├── testA/   (Van Gogh testing images)
    └── testB/   (Real photo testing images)
```
### 6. Start Training
To start training the model from scratch, simply run the main training script:

```bash
python train.py
```
Checkpoints will be saved to the /checkpoints folder and visual results from the test set will be saved to the /results folder after each epoch.

### 📁 File Structure
The project is organized into modular Python files for clarity and maintainability:

train.py: The main script to start the training process.

model.py: Contains the PyTorch definitions for the Generator and Discriminator networks.

dataset.py: Defines the custom VanGoghDataset class for loading and transforming the data.

config.py: A centralized file for all hyperparameters and configuration settings.

utils.py: Includes helper functions for saving checkpoints, logging losses, and generating image samples.

### 🔮 Future Work
Extended Training: Train the model for the full 200 epochs on a more powerful GPU to fully develop the Van Gogh-to-Photo translation.

Architectural Experiments: Integrate modern architectural improvements like Squeeze-and-Excitation (SE) blocks into the residual layers.

Loss Function Tuning: Experiment with different loss functions, such as WGAN-GP, for potentially more stable training over a longer duration.
