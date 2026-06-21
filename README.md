# Matrix Convolution Engine

A from-scratch 2D convolution engine that bridges classical image processing and deep learning — built to answer the question: *do CNNs learn the same filters that engineers hand-designed?*

All convolution math is implemented manually using NumPy (no OpenCV, no scipy signal processing). A small CNN is then trained on MNIST and its learned kernels are extracted and compared against the hand-crafted ones side-by-side.

---

## What it does

**Filter an image** with any of 11 hand-crafted kernels (Sobel, Gaussian, Laplacian, Emboss, Unsharp Mask, and more), or supply your own weight matrix:

```bash
python convolve.py apply -i photo.jpg -f sobel-x
python convolve.py apply -i photo.jpg -f all          # comparison grid of every filter
python convolve.py apply -i photo.jpg --custom "0,-1,0;-1,4,-1;0,-1,0"
```

**Train a CNN on MNIST** (~60s on CPU, no GPU required):

```bash
python convolve.py train-cnn
```

**Run the full ML analysis** — learned kernels vs hand-crafted filters + layer-by-layer feature map activations:

```bash
python convolve.py analyze -i photo.jpg
```

**Inspect kernel weight matrices** as color-coded heatmaps:

```bash
python convolve.py kernels
```

---

## Output examples

| Filter Comparison Grid | CNN Kernel Analysis |
|---|---|
| `outputs/comparison_grid.png` | `outputs/cnn_analysis.png` |

The `cnn_analysis.png` figure has four rows:
- **Row 1** — 8 kernels the CNN learned from MNIST data (no human design)
- **Row 2** — Hand-crafted reference kernels from classical image processing
- **Row 3** — What each learned kernel *sees* in your input image (Conv1 activations, 28×28)
- **Row 4** — Higher-level feature maps from Conv2 after max-pooling (14×14)

The key observation: trained CNN kernels converge to edge detectors, gradient filters, and frequency detectors — strikingly similar to the Sobel, Laplacian, and Gabor filters signal processing engineers designed by hand.

---

## Technical highlights

### Convolution implementation

Two algorithms, switchable via `--mode`:

| Mode | Algorithm | Complexity | Best for |
|---|---|---|---|
| `direct` (default) | Sliding-window via `np.lib.stride_tricks` + `np.einsum` | O(H·W·kH·kW) | Small kernels (≤5×5) |
| `fft` | Frequency-domain multiplication via `np.fft.rfft2` | O(N log N) | Large kernels (≥7×7) |

The direct mode uses `sliding_window_view` to construct all kernel-sized windows in one vectorized pass, then contracts them against the kernel with `einsum` — no Python-level loops.

The FFT mode pads both the image and kernel to the next power-of-two size, multiplies in frequency domain, and crops back — the standard approach used by frameworks for large kernels.

### Padding modes

```bash
--padding zero    # fill border with 0s (default, matches torch.nn.Conv2d default)
--padding mirror  # reflect pixel values across the edge
--padding wrap    # treat the image as tiling
```

### CNN architecture

```
Input (1×28×28)
  → Conv2d(1→8,  3×3, padding=1, bias=False)  ← 8 learned kernels we visualize
  → ReLU → MaxPool2d(2×2)
  → Conv2d(8→16, 3×3, padding=1, bias=False)
  → ReLU → MaxPool2d(2×2)
  → Flatten → Linear(784→128) → ReLU → Linear(128→10)
```

Architecture kept minimal so the first-layer kernels stay interpretable. Achieves ~98% test accuracy on MNIST in 3 epochs.

Feature maps are extracted via PyTorch forward hooks — no model surgery required.

### Kernels available

| Flag | Filter | What it does |
|---|---|---|
| `identity` | Identity | No-op, sanity check |
| `box-blur` | Box Blur | Equal-weight 3×3 average |
| `gaussian-blur` | Gaussian Blur 3×3 | Center-weighted average |
| `gaussian-blur-5` | Gaussian Blur 5×5 | Larger, smoother blur |
| `sharpen` | Sharpen | Amplifies center, subtracts neighbors |
| `sobel-x` | Sobel X | Vertical edge detector (X gradient) |
| `sobel-y` | Sobel Y | Horizontal edge detector (Y gradient) |
| `laplacian` | Laplacian | All-direction edge detector (2nd derivative) |
| `emboss` | Emboss | Diagonal gradient, 3D texture illusion |
| `ridge` | Ridge Detection | All-direction, similar to early CNN layers |
| `unsharp-mask` | Unsharp Mask | Professional sharpening via blur subtraction |
| *(combined)* | Edge Magnitude | √(Sobel-X² + Sobel-Y²) — full edge strength |

---

## Setup

```bash
git clone https://github.com/<you>/matrix-convolution-engine
cd matrix-convolution-engine
pip install -r requirements.txt
```

No API keys. No paid services. MNIST downloads automatically on first `train-cnn` run (~11 MB).

---

## All commands

```
python convolve.py apply  -i <image> [-f <filter>] [--custom <kernel>] [--padding zero|mirror|wrap] [--mode direct|fft] [-o <output>]
python convolve.py kernels [-o <output>]
python convolve.py train-cnn [--epochs N] [--force]
python convolve.py analyze -i <image> [-o <output>] [--epochs N]
```
