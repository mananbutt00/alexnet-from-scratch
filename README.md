# AlexNet From Scratch — Pure CuPy

> No PyTorch. No Keras. No shortcuts. Just NumPy-style math on the GPU.

This notebook implements the full AlexNet architecture from the original 
2012 paper (Krizhevsky et al.) using only CuPy for GPU acceleration. 
Every layer — convolution, pooling, dropout, LRN — is built by hand 
with forward and backward passes written from scratch.

---

## What You Will Learn

- How convolution really works using the im2col / col2im trick
- How backpropagation flows through every layer manually
- How Local Response Normalisation (LRN) works and why AlexNet used it
- How inverted dropout is implemented correctly
- How SGD with momentum and weight decay updates parameters
- How PCA colour jitter augmentation works
- Why learning rate matters more than almost anything else

---

## Original AlexNet Features Implemented

| Feature | Status |
|---|---|
| ReLU activation | ✅ From scratch |
| Overlapping Max Pooling (pool=3, stride=2) | ✅ From scratch |
| Local Response Normalisation (LRN) | ✅ From scratch |
| Dropout (p=0.5, two FC layers) | ✅ From scratch |
| SGD with Momentum (0.9) | ✅ From scratch |
| Weight Decay (5e-4, weights only) | ✅ From scratch |
| Data Augmentation (flip + crop) | ✅ From scratch |
| PCA Colour Jitter | ✅ From scratch |
| He Weight Initialisation | ✅ From scratch |
| Cosine LR Decay | ✅ From scratch |

---

## Architecture
Input (3, 64, 64)
→ Conv(3→32, k=5, pad=2) → ReLU → LRN → MaxPool(3, s=2)
→ Conv(32→64, k=3, pad=1) → ReLU → LRN → MaxPool(3, s=2)
→ Conv(64→128, k=3, pad=1) → ReLU → MaxPool(3, s=2)
→ Flatten
→ FC(6272→1024) → ReLU → Dropout(0.5)
→ FC(1024→1024) → ReLU → Dropout(0.5)
→ FC(1024→10)   ← logits

---

## Results

Trained on 10-class Tiny-ImageNet subset (5,000 training images):

| Epoch | Tr Loss | Tr Acc | Va Loss | Va Acc |
|---|---|---|---|---|
| 1 | 2.4095 | 15.66% | 2.0795 | 26.40% |
| 5 | 1.7472 | 38.06% | 1.6954 | 42.80% |
| 9 | 1.4760 | 48.44% | 1.4845 | 50.00% |

Random baseline = 10% (10 classes). Reaching 50% val accuracy 
from scratch with 5000 images and pure math is the goal here — 
not beating ImageNet benchmarks.

---

## Requirements

```bash
pip install cupy-cuda12x datasets matplotlib
```

Requires an NVIDIA GPU. Change `cupy-cuda12x` to match your CUDA version:
- CUDA 11.x → `cupy-cuda11x`
- CUDA 12.x → `cupy-cuda12x`

---

## How to Run

1. Clone the repo
```bash
git clone https://github.com/mananbutt00/alexnet-from-scratch
```
2. Open the notebook
```bash
jupyter notebook alexnet_scratch.ipynb
```
3. Run all cells top to bottom

---

## Dataset

Uses [Tiny-ImageNet](https://huggingface.co/datasets/zh-plus/tiny-imagenet) 
loaded automatically via HuggingFace datasets. Only the first 10 classes 
are used by default. Change `NUM_CLASSES` in Cell 2 to use more.

---
