# Classifying CIFAR-10 with Pretrained CLIP: Original vs Reconstructed Images

This project explores how the reconstruction quality of a convolutional autoencoder affects the zero-shot classification performance of a pretrained CLIP model on the CIFAR-10 dataset.

## Project Overview

The workflow compares CLIP’s predictions on:
- Original CIFAR-10 test images
- Reconstructed CIFAR-10 test images produced by a pretrained autoencoder

The goal is to measure whether reconstruction changes CLIP’s accuracy and per-class performance.

## What the Project Does

1. Loads the CIFAR-10 test dataset.
2. Selects the first 100 test images for a lightweight evaluation.
3. Loads a pretrained convolutional autoencoder from `cifar_autoencoder.pt`.
4. Reconstructs the test images using the autoencoder.
5. Uses pretrained CLIP (`openai/clip-vit-base-patch32`) for zero-shot classification.
6. Compares accuracy, precision, recall, and F1-score for original vs reconstructed images.
7. Visualizes the results with heatmaps and side-by-side image comparisons.

## Files

- `cifar_autoencoder.pt` — pretrained autoencoder weights.
- Notebook or Python script containing the CIFAR-10 + CLIP evaluation code.
- Generated plots showing classification report heatmaps and image comparisons.

## Requirements

The project uses:
- PyTorch
- torchvision
- transformers
- pandas
- seaborn
- matplotlib
- scikit-learn
- Pillow

## How It Works

### 1. Autoencoder Reconstruction
The model compresses each CIFAR-10 image into a low-dimensional latent representation and reconstructs it back into image form.

### 2. CLIP Zero-Shot Classification
CLIP compares each image against text prompts of the form:
- `a photo of a airplane`
- `a photo of a automobile`
- `a photo of a bird`
- and so on.

The class with the highest similarity score is selected as the prediction.

### 3. Performance Comparison
The project computes:
- Overall accuracy
- Classification reports for each class
- Heatmaps for precision, recall, and F1-score
- Metric differences between original and reconstructed images

## Output

Typical outputs include:
- Classification accuracy values for both image sets
- Per-class precision, recall, and F1-scores
- Heatmaps for visual comparison
- A figure comparing the first 10 original and reconstructed images

## Notes

The project is designed as an evaluation experiment, not a training-from-scratch CLIP model. CLIP is used in zero-shot mode with text prompts.
