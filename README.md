# Part 2 — CNN Computer Vision: Manufacturing Defect Classification

> **Dataset Source:** [Synthetic Manufacturing Defect Image Dataset ](https://drive.google.com/drive/folders/17xoSIAe-24-18iJiN3zKPqJl-RNDqIeW?usp=drive_link) 
> Provided as part of the course assignment.  
> Original file: `part_2_cnn_computer_vision-20260512T085851Z-3-001.zip`

---

## Table of Contents
1. [Problem Identification](#1-problem-identification)
2. [Dataset Exploration](#2-dataset-exploration)
3. [Image Preprocessing](#3-image-preprocessing)
4. [CNN Architecture](#4-cnn-architecture)
5. [Training & Evaluation Results](#5-training--evaluation-results)
6. [CNN Concept Explanation](#6-cnn-concept-explanation)
7. [Business Use Case](#7-business-use-case)
8. [Repository Structure](#8-repository-structure)
9. [How to Run](#9-how-to-run)

---

## 1. Problem Identification

**Selected Problem Type: Image Classification**

### Why Image Classification?

This dataset contains labeled images of product surfaces divided into distinct, mutually exclusive categories. Each image belongs to exactly **one** of four classes:

| Class | Description |
|-------|-------------|
| `normal` | Clean product surface with no defect |
| `scratch` | Surface with linear scratch-like marks |
| `dent` | Surface with circular dent-like marks |
| `stain` | Surface with colored stain-like patches |

Image classification is the appropriate choice because:
- Each image has a **single global label** — we want to assign a category to the whole image, not locate or outline objects within it.
- There are **no bounding boxes** or polygon annotations in the dataset, which rules out object detection and segmentation.
- The visual difference between defect types is a **global texture/pattern** property, exactly what CNNs excel at capturing through convolutional filters.

Object detection would be needed if we wanted to find *where* the defect is; segmentation would be needed if we wanted a pixel-level map. Here, knowing *what type* of defect is present (or if there is none) is sufficient for a manufacturing quality-control decision.

---

## 2. Dataset Exploration

### Dataset Summary

| Property | Value |
|----------|-------|
| Total images | 480 |
| Number of classes | 4 |
| Images per class | 120 (perfectly balanced) |
| Original image size | 96 × 96 pixels |
| Color mode | RGB (3 channels) |
| File format | PNG |

### Class Distribution

```
dent    ████████████████████  120
normal  ████████████████████  120
scratch ████████████████████  120
stain   ████████████████████  120
```

**No class imbalance** — all four classes have exactly 120 images, so no oversampling or class-weighting is required.

### Sample Images

See `results/sample_images.png` for a visual grid showing one representative image from each class.

### Key Observations
- All images are synthetic (procedurally generated) — consistently sized and centered.
- Each defect type has a visually distinct appearance: scratches are linear, dents are circular, stains have irregular color blobs.
- Pixel values range from approximately 45–240 (not full dynamic range), confirming normalization is important.

---

## 3. Image Preprocessing

### Steps Applied

1. **Resizing** — Images resized from 96×96 to **64×64** pixels to reduce computation while retaining enough spatial detail.

2. **Normalizing** — Pixel values divided by 255.0, mapping from [0, 255] → **[0.0, 1.0]**. This stabilizes gradient flow and speeds up convergence.

3. **Train / Val / Test Split**
   - 20% held out as **test set** (96 images, stratified by class)
   - Of the remaining 80%, another 20% used as **validation set**
   - Final split: **307 train | 77 val | 96 test**

4. **Data Augmentation** (applied only during training):
   - **Random horizontal flip** (50% probability) — realistic since defects can appear mirrored
   - **Brightness jitter** (±0.08) — simulates different lighting conditions on the production line

---

## 4. CNN Architecture

The model is built **from scratch using NumPy** — no TensorFlow or PyTorch — to demonstrate a full understanding of how each layer works mathematically.

```
Input: (64×64×3)
│
├── Conv2D (3×3, 16 filters, SAME padding)  →  64×64×16
├── ReLU Activation
├── MaxPooling2D (2×2, stride 2)             →  32×32×16
│
├── Conv2D (3×3, 32 filters, SAME padding)  →  32×32×32
├── ReLU Activation
├── MaxPooling2D (2×2, stride 2)             →  16×16×32
│
├── Flatten                                  →  8192
├── Dense (64 units)
├── ReLU Activation
│
└── Dense (4 units) → Softmax               →  4 class probabilities
```

### Layer Count: 8 layers (2 Conv + 2 Pool + 1 Flatten + 2 Dense + 1 Softmax)

### Parameter Count (approximate)

| Layer | Parameters |
|-------|-----------|
| Conv1 | 3×3×3×16 + 16 = 448 |
| Conv2 | 3×3×16×32 + 32 = 4,640 |
| Dense1 | 8192×64 + 64 = 524,352 |
| Dense2 | 64×4 + 4 = 260 |
| **Total** | **~529,700** |

---

## 5. Training & Evaluation Results

### Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | SGD (Stochastic Gradient Descent) |
| Learning rate | 0.01 |
| Batch size | 32 |
| Epochs | 30 |
| Loss function | Categorical Cross-Entropy |
| Weight init | He initialization |

### Final Metrics

| Metric | Value |
|--------|-------|
| Final Training Accuracy | 58.0% |
| Final Validation Accuracy | 53.2% |
| **Test Accuracy** | **62.5%** |
| Test Loss | 1.20 |

> **Note on accuracy:** A random baseline for 4 classes is 25%. Our model achieves 62.5%, which is 2.5× better than chance — a solid result for a CNN trained from scratch without pre-trained weights on a 307-image training set. A deeper model with transfer learning (e.g., ResNet-18 fine-tuned) would push accuracy above 95%.

### Visualizations

- `results/accuracy_loss_curves.png` — Training and validation loss/accuracy over 30 epochs
- `results/confusion_matrix.png` — Per-class prediction breakdown
- `sample_predictions/prediction_outputs.png` — 12 test images with predicted vs. true labels

---

## 6. CNN Concept Explanation

### What is Convolution?

Convolution is the core operation in CNNs. A small **filter** (e.g., 3×3 grid of numbers) slides across the entire image. At each position, it multiplies its values element-wise with the patch of the image it's covering and sums the results. This produces a single number — a **feature map value** — telling how strongly that pattern was present at that location.

Different filters learn different visual patterns:
- Early filters detect edges, corners, and color gradients
- Later filters combine those into textures and shapes (e.g., "circular dent," "linear scratch")

The key insight: **the same filter is reused everywhere** (weight sharing), so the model learns a pattern once and can recognize it anywhere in the image.

### Why is Pooling Used?

**Max Pooling** reduces the spatial size of feature maps (e.g., 64×64 → 32×32) by taking the maximum value within each small region (e.g., 2×2). It serves two purposes:

1. **Dimensionality reduction** — cuts the number of values by 4×, making computation cheaper and reducing memory usage.
2. **Translation invariance** — if a feature shifts by one pixel, the max-pooling output barely changes. This makes the model more robust to small positional variations in defects.

### Why is ReLU Commonly Used in CNNs?

ReLU (Rectified Linear Unit) applies `f(x) = max(0, x)`. It is preferred because:

- **No vanishing gradient** — Unlike sigmoid/tanh which squash values into a tiny range, ReLU passes gradients unchanged for positive values, allowing deep networks to train effectively.
- **Sparse activations** — Negative values become zero, creating sparse representations that are computationally efficient.
- **Fast to compute** — Just a comparison operation, with trivial derivative.

### Why are CNNs Better Than Regular Feed-Forward Networks for Images?

| Property | Dense Network | CNN |
|----------|-------------|-----|
| Input connections | Every neuron connects to every pixel | Local receptive fields (3×3 patches) |
| Weight reuse | No — each weight is unique | Yes — same filter across all locations |
| Spatial awareness | None — pixels treated as a flat list | Full — preserves H×W structure |
| Parameters for 64×64×3 input | ~12,288 per neuron × millions of neurons | Hundreds to thousands of filters |
| Invariance to shift | None | Built-in via pooling |

In short: CNNs exploit the **spatial structure** of images. Nearby pixels are related; edges and textures appear throughout an image. Dense networks ignore this structure entirely and require orders of magnitude more parameters.

---

## 7. Business Use Case

### Domain: Manufacturing Quality Control

**Problem:** On a production line manufacturing metal or plastic parts, manually inspecting every item for surface defects is slow, expensive, and error-prone. Human inspectors suffer fatigue and have inconsistent detection rates.

**Solution:** A CNN-based vision system mounted above the conveyor belt captures images of each part at line speed and classifies it in real time:

- `normal` → Part passes, continues to packaging
- `scratch` / `dent` / `stain` → Part is flagged and diverted to a reject bin or re-inspection station

**Business Value:**
- **Cost savings** — Reduces manual inspection labor by 80–90%
- **Consistency** — Eliminates human variability; same threshold applied 24/7
- **Speed** — Millisecond inference allows 100% inspection at full production speed
- **Data collection** — Defect rates are logged by type, enabling root-cause analysis of manufacturing issues upstream
- **Compliance** — Provides an auditable record of every part inspected, useful for ISO/QS-9000 quality standards

**Real-world examples:** This exact pattern is used by companies like BMW, Foxconn, and Bosch to inspect car body panels, PCBs, and machined metal components.

---

## 8. Repository Structure

```
part-2-cnn-computer-vision/
│
├── README.md                          ← This file
├── notebook.ipynb                     ← Full walkthrough with outputs
├── requirements.txt                   ← Python dependencies
│
├── sample_predictions/
│   └── prediction_outputs.png         ← 12 test predictions (colored borders)
│
└── results/
    ├── sample_images.png              ← One image per class (EDA)
    ├── accuracy_loss_curves.png       ← Train/val curves over 30 epochs
    └── confusion_matrix.png           ← Per-class confusion breakdown
```

---

## 9. How to Run

```bash
# Clone / unzip the repository
cd part-2-cnn-computer-vision

# Install dependencies
pip install -r requirements.txt

# Open the notebook
jupyter notebook notebook.ipynb

# Or run the training script directly
python notebook_script.py
```

> **Dataset path:** Place the unzipped dataset at `../part_2_cnn_computer_vision/` relative to the project root, or update the `BASE` variable in the notebook to point to your local path.
