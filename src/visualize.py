from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

OUTPUT_DIR = Path(__file__).parent.parent / 'outputs'


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_image(path: str, max_side: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Returns (rgb_array, gray_array) both capped at max_side px on longest edge."""
    img = Image.open(path).convert('RGB')
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    rgb = np.array(img)
    gray = np.array(img.convert('L'))
    return rgb, gray


def _norm_for_display(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        return ((arr - lo) / (hi - lo) * 255).astype(np.uint8)
    return arr.astype(np.uint8)


def _style() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.titlesize': 10,
        'axes.titleweight': 'bold',
        'figure.facecolor': '#0d1117',
        'axes.facecolor': '#0d1117',
        'text.color': '#e6edf3',
        'axes.titlecolor': '#e6edf3',
    })


# ---------------------------------------------------------------------------
# 1. Single-filter side-by-side
# ---------------------------------------------------------------------------

def save_single_filter(
    image_path: str,
    filter_name: str,
    padding: str = 'zero',
    mode: str = 'direct',
    output_path: Optional[str] = None,
) -> str:
    from .kernels import KERNELS
    from .convolution import apply_to_image

    _style()
    _, gray = _load_image(image_path)
    k = KERNELS[filter_name]
    result = apply_to_image(gray, k.matrix, padding=padding, mode=mode, normalize=k.normalize)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(gray, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Original', pad=8)
    axes[0].axis('off')

    axes[1].imshow(result, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title(k.name, pad=8)
    axes[1].axis('off')

    fig.suptitle(k.description, fontsize=9, color='#8b949e', y=0.02)
    fig.tight_layout(rect=[0, 0.04, 1, 1])

    out = output_path or str(OUTPUT_DIR / f'{filter_name}.png')
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 2. Full comparison grid
# ---------------------------------------------------------------------------

def save_comparison_grid(image_path: str, output_path: Optional[str] = None) -> str:
    from .kernels import KERNELS, COMPARISON_SET
    from .convolution import apply_to_image, edge_magnitude

    _style()
    _, gray = _load_image(image_path)

    panels: list[tuple[str, np.ndarray]] = [('Original', gray)]
    for name in COMPARISON_SET:
        k = KERNELS[name]
        result = apply_to_image(gray, k.matrix, normalize=k.normalize)
        panels.append((k.name, result))
    panels.append(('Edge Magnitude\n(Sobel X² + Y²)½', edge_magnitude(gray)))

    cols = 4
    rows = (len(panels) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4.2))
    axes = axes.flatten()

    for i, (title, arr) in enumerate(panels):
        axes[i].imshow(arr, cmap='gray', vmin=0, vmax=255)
        axes[i].set_title(title, pad=6, linespacing=1.4)
        axes[i].axis('off')

    for j in range(len(panels), len(axes)):
        axes[j].axis('off')

    fig.suptitle('Matrix Convolution Engine — Filter Comparison Grid', fontsize=13, y=1.01)
    fig.tight_layout()

    out = output_path or str(OUTPUT_DIR / 'comparison_grid.png')
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 3. Kernel weight matrix grid
# ---------------------------------------------------------------------------

def save_kernel_grid(output_path: Optional[str] = None) -> str:
    from .kernels import KERNELS

    _style()
    display = [(k, v) for k, v in KERNELS.items() if v.matrix.shape[0] <= 3]
    cols = 4
    rows = (len(display) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes = axes.flatten()

    for i, (_, k) in enumerate(display):
        mat = k.matrix
        abs_max = np.abs(mat).max() or 1
        im = axes[i].imshow(mat, cmap='RdBu_r', vmin=-abs_max, vmax=abs_max)
        axes[i].set_title(k.name, pad=6)
        axes[i].axis('off')

        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                color = '#e6edf3' if abs(val) > 0.5 * abs_max else '#8b949e'
                axes[i].text(c, r, f'{val:.2f}', ha='center', va='center',
                             fontsize=9, color=color)

    for j in range(len(display), len(axes)):
        axes[j].axis('off')

    fig.suptitle('Convolution Kernels — Weight Matrices', fontsize=13, y=1.01)
    fig.tight_layout()

    out = output_path or str(OUTPUT_DIR / 'kernel_grid.png')
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# 4. CNN analysis — learned kernels + feature maps + hand-crafted comparison
# ---------------------------------------------------------------------------

def save_cnn_analysis(
    image_path: Optional[str],
    model,
    output_path: Optional[str] = None,
) -> str:
    import torch
    from torchvision import transforms
    from .cnn import get_learned_kernels, get_feature_maps, sample_mnist_tensor
    from .kernels import KERNELS

    _style()

    learned = get_learned_kernels(model)  # (8, 3, 3)

    # Build image tensor for feature-map extraction
    if image_path and Path(image_path).exists():
        _, gray = _load_image(image_path, max_side=256)
        pil_gray = Image.fromarray(gray)
        transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        img_tensor = transform(pil_gray)
        display_img = gray
    else:
        img_tensor = sample_mnist_tensor()
        display_arr = img_tensor.squeeze().numpy()
        display_img = _norm_for_display(display_arr)

    feature_maps = get_feature_maps(model, img_tensor)
    conv1_maps = feature_maps['conv1']   # (8, 28, 28)
    conv2_maps = feature_maps['conv2']   # (16, 14, 14)

    handcrafted_ref = ['sobel-x', 'sobel-y', 'laplacian', 'ridge', 'gaussian-blur', 'sharpen', 'emboss', 'identity']

    # ── Figure layout ──────────────────────────────────────────────────────
    # Row 0: section label | 8 learned kernels
    # Row 1: section label | 8 hand-crafted reference kernels
    # Row 2: original img  | 8 conv1 feature maps
    # Row 3: blank         | sample of 8 conv2 feature maps
    fig = plt.figure(figsize=(22, 13))
    gs = gridspec.GridSpec(4, 9, figure=fig, hspace=0.55, wspace=0.25,
                           left=0.08, right=0.98, top=0.93, bottom=0.04)

    section_props = dict(ha='right', va='center', fontsize=8.5,
                         color='#8b949e', style='italic', wrap=True)

    # ── Row 0: Learned kernels ────────────────────────────────────────────
    fig.text(0.065, 0.835, 'CNN\nLearned\nKernels', **section_props)
    for i in range(8):
        ax = fig.add_subplot(gs[0, i + 1])
        mat = learned[i]
        abs_max = np.abs(mat).max() or 1
        ax.imshow(mat, cmap='RdBu_r', vmin=-abs_max, vmax=abs_max)
        ax.set_title(f'K{i}', fontsize=8)
        ax.axis('off')

    # ── Row 1: Hand-crafted reference ────────────────────────────────────
    fig.text(0.065, 0.615, 'Hand-\nCrafted\nFilters', **section_props)
    for i, name in enumerate(handcrafted_ref):
        ax = fig.add_subplot(gs[1, i + 1])
        mat = KERNELS[name].matrix
        abs_max = np.abs(mat).max() or 1
        ax.imshow(mat, cmap='RdBu_r', vmin=-abs_max, vmax=abs_max)
        ax.set_title(KERNELS[name].name, fontsize=7.5)
        ax.axis('off')

    # ── Row 2: Input + conv1 feature maps ────────────────────────────────
    fig.text(0.065, 0.395, 'Conv1\nActivations\n(28×28)', **section_props)
    ax_orig = fig.add_subplot(gs[2, 0])
    ax_orig.imshow(display_img, cmap='gray')
    ax_orig.set_title('Input', fontsize=8)
    ax_orig.axis('off')

    for i in range(8):
        ax = fig.add_subplot(gs[2, i + 1])
        ax.imshow(_norm_for_display(conv1_maps[i]), cmap='viridis')
        ax.set_title(f'FM{i}', fontsize=8)
        ax.axis('off')

    # ── Row 3: Conv2 feature maps ─────────────────────────────────────────
    fig.text(0.065, 0.175, 'Conv2\nActivations\n(14×14)', **section_props)
    for i in range(min(8, conv2_maps.shape[0])):
        ax = fig.add_subplot(gs[3, i + 1])
        ax.imshow(_norm_for_display(conv2_maps[i]), cmap='plasma')
        ax.set_title(f'FM{i}', fontsize=8)
        ax.axis('off')

    fig.suptitle(
        'CNN Internals — Learned Kernels vs Hand-Crafted Filters & Feature Map Activations',
        fontsize=12, fontweight='bold',
    )

    out = output_path or str(OUTPUT_DIR / 'cnn_analysis.png')
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
