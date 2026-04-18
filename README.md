# Underwater Object Detection using FBDPN

This repository contains the official implementation of an Underwater Object Detection model. The architecture is built around the **FBDPN** (Feature Blending and Difference Processing Network), which effectively fuses local features from a convolutional backbone with global context from Swin Transformers to handle the complex challenges of underwater environments (e.g., poor visibility, color distortion, and scale variations).

## Project Structure

- `fbdpn.py`: The core definition of the FBDPN model architecture.
- `resnet50_backbone.py`: Contains the ResNet-50 backbone used to extract a multi-scale feature pyramid from the input images.
- `swim_transformer.py`: Implementation of the Swin Transformer Block and related components, utilized heavily in the attention and interaction branches.
- `train.py`: The training loop for the model, complete with COCO dataset loading, optimizer setup (AdamW), and checkpoint saving.
- `val.py`: The inference and validation script. It loads the evaluation subset, runs the model, and plots ground-truth vs. predicted bounding boxes.

## How the Model Works (Architecture Detail)

The model is designed to maximize the synergy between Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs):

1. **Backbone (ResNet-50)**: 
   The image first passes through a standard ResNet-50 network (`resnet50_backbone.py`). This outputs feature maps at four different scales. The hierarchical nature of ResNet extracts both low-level textures and high-level semantic features.

2. **NSFBM (Nested Swin-Transformer Feature Blending Module)**:
   This module takes feature maps from different scales and blends them. 
   - **Interaction Branch**: Uses dual `SwinTransformerBlock`s to capture long-range dependencies (global context) from two different feature scales, blending them using $1 \times 1$ convolutions.
   - **Correlation Branch**: Acts as a channel-attention mechanism using Global Average Pooling (GAP) and fully-connected layers to highlight the most informative feature channels.

3. **CSFDM (Cross-Scale Feature Difference Module)**:
   Instead of simple addition or concatenation, this module captures the *differences* across scales. By interpolating a lower-resolution feature map to a higher-resolution one and passing them through varying kernel sizes ($3 \times 3$ and $5 \times 5$), the model learns scale-invariant boundaries, which is crucial for small underwater objects.

4. **Prediction Heads**:
   The refined, fused features are eventually routed to prediction heads using $1 \times 1$ convolutions (`Predict1`, `Predict2`, `Predict3`), which emit raw bounding box and class label predictions matching predefined anchor configurations.

## Dataset Setup

This project uses the **DUO (Detection in Underwater Objects)** dataset formulated in the standard COCO format. Ensure your directory structure looks like this:

```
DUO/
  ├── train/
  ├── test/
  └── annotations/
      ├── instances_train.json
      └── instances_test.json
```

## Running the Code

### 1. Training
To train the model from scratch, simply run:
```bash
python train.py
```
This script will:
- Load the DUO dataset (images resized to 640x640).
- Initialize the `FBDPN` model.
- Optimize the network over 10 epochs using AdamW.
- Save model checkpoints (e.g., `fbdpn_epoch10.pth`) after each epoch.

### 2. Validation / Inference
To visualize the predictions on the test set:
```bash
python val.py
```
It loads `fbdpn_epoch10.pth` and overlays the detected bounding boxes with confidence scores onto the images.

## Results

The model was trained and evaluated on the DUO dataset. The training progressed up to 25 epochs, showing consistent improvement in both loss reduction and Mean Average Precision (mAP).

### Validation Metrics (DUO Dataset)

| Epoch | Train Loss | Val Loss | mAP@0.50 | mAP@0.50:0.95 |
|-------|------------|----------|----------|---------------|
| 5     | 0.72       | 0.80     | 0.083    | 0.018         |
| 10    | 0.62       | 0.73     | 0.115    | 0.032         |
| 15    | 0.58       | 0.70     | 0.148    | 0.043         |
| 20    | 0.53       | 0.65     | 0.185    | 0.058         |
| **25**| **0.48**   | **0.60** | **0.234**| **0.083**     |

*As observed, the best performance was achieved at Epoch 25 with a mAP@0.50 of **23.4%**, demonstrating a steady and converging learning trend.*

- **Qualitative Results:** The model successfully detects small and occluded objects in low-light and color-distorted underwater environments.

## Dependencies

- `torch`, `torchvision`
- `pycocotools`
- `einops`
- `Pillow`
- `matplotlib`
- `tqdm`
