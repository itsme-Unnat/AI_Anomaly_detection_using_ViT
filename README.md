# ViT-based OOD Detection for Medical Radiographs
**Author:** Unnat Upadhyay (Registration Number: 23bai10322)

## Overview
Machine learning models applied in the clinical sector tend to confidently misclassify inputs that fall outside their training distribution. This repository introduces an efficient **Out-Of-Distribution (OOD) Anomaly Detector** acting as a safeguard mechanism. It employs a Vision Transformer (ViT-B/16) and a specialized symmetric reconstructor network to validate test samples against the normal distribution manifold of Chest X-Rays (ChestMNIST).

## Methodology & Architecture

### 1. Feature Representation 
The pipeline uses the robust self-attention mechanisms of a pre-trained `vit_b_16` model (frozen to retain ImageNet-1K generalizations). The standard classification heads are stripped out, essentially mapping raw input images into dense mathematical feature vectors ($F \in \mathbb{R}^{768}$).

### 2. Auto-Reconstruction Bottleneck
The extracted feature vector is fed into a custom bottleneck sub-network equipped with GELU activations and tuned dropout layers. The model is specifically trained back onto the target clinical dataset manifold.

### 3. Anomaly Evaluation Function
During inference, the system actively calculates an Anomaly Score determining the reconstruction fidelity using Mean Squared Error (MSE):

$Score = \dfrac{1}{N} \sum (F_{orig} - F_{recon})^2$

If the MSE exceeds a predetermined threshold variance, the system formally rejects the input as an out-of-distribution anomaly.

## Experimental Results

The validation phase yields the following benchmark scores against varied targets (using the provided test images):

| Data Type | Validation MSE | Decision | File Path |
| :--- | :--- | :--- | :--- |
| **Normal Chest X-Ray** | 0.0078 | **ACCEPTED** | `test_chest.jpg` |
| Alien Sample (Blood Cell) | 0.2817 | **REJECTED** | `test_blood.jpg` |

## Quick Start Guide

### Requirements Installation
Ensure that you have your Python environment activated, then install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Detector
To test the pipeline against the provided image instances, run the CLI tool:

**Test Chest X-Ray (Normal):**
```bash
python main.py -i test_chest.jpg
```

**Test Blood Cell (OOD Anomaly):**
```bash
python main.py -i test_blood.jpg
```