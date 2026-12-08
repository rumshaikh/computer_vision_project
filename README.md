# Human Silhouette Detection from Drone-Style Wildfire Imagery

A computer-vision project combining C++/OpenGL rendering with PyTorch autoencoders to identify human silhouettes in monochrome, smoke- and blur-like wildfire imagery.

## Overview

The project explores **Airborne Optical Sectioning (AOS)**: combining images from multiple focal planes to expose human silhouettes while reducing visual clutter.

It includes:

- A C++/OpenGL light-field renderer
- Cython bindings for Python
- PyTorch convolutional autoencoder experiments
- Pretrained MSE and combined-loss model weights

## Example
<img width="1789" height="842" alt="cv_loss" src="https://github.com/user-attachments/assets/9cdaf8c4-4645-4667-a718-7af42eb7069d" />
<img width="1820" height="885" alt="cv_results" src="https://github.com/user-attachments/assets/1f8b78aa-fee7-4ddd-b574-4aac98e817bd" />

## Approach

1. Render integral images from one or multiple focal planes.
2. Convert images to grayscale tensors.
3. Concatenate focal-plane inputs as model channels.
4. Encode the images using convolutional and batch-normalization layers.
5. Reconstruct a 512×512 human-silhouette image.
6. Train with reconstruction loss and compare validation results.

## Technologies

- C++17, C, OpenGL, and GLSL
- GLFW, GLM, and Assimp
- Cython
- Python and PyTorch
- NumPy, OpenCV, Pillow, Matplotlib, and torchvision
