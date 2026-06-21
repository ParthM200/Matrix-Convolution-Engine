from __future__ import annotations
from typing import Literal

import numpy as np

PaddingMode = Literal['zero', 'mirror', 'wrap']
ConvMode = Literal['direct', 'fft']

_PAD_MODES: dict[str, str] = {'zero': 'constant', 'mirror': 'reflect', 'wrap': 'wrap'}


def convolve2d(
    image: np.ndarray,
    kernel: np.ndarray,
    padding: PaddingMode = 'zero',
) -> np.ndarray:
    """
    Direct 2D cross-correlation using vectorized sliding windows.

    Implements the same operation as torch.nn.Conv2d (cross-correlation, not
    true convolution — kernel is not flipped). For symmetric kernels like
    Gaussian this makes no difference; for asymmetric ones like Sobel the
    distinction matters and is intentional here to match deep learning convention.

    Complexity: O(H * W * kH * kW) — fully vectorized via stride tricks + einsum,
    so no Python-level loops despite operating at the array level.
    """
    image = image.astype(float)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2

    padded = np.pad(image, ((ph, ph), (pw, pw)), mode=_PAD_MODES[padding])
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum('ijkl,kl->ij', windows, kernel)


def convolve2d_fft(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    FFT-based convolution. O(N log N) — faster for large kernels (≥ 7×7).

    Pads both signals to the next power-of-2 FFT size, multiplies in frequency
    domain, then inverse-transforms and crops back to the original image shape.
    Equivalent to zero-padding in the spatial domain.
    """
    image = image.astype(float)
    h, w = image.shape
    kh, kw = kernel.shape

    # Next power-of-2 for efficient FFT
    out_h = int(2 ** np.ceil(np.log2(h + kh - 1)))
    out_w = int(2 ** np.ceil(np.log2(w + kw - 1)))

    img_fft = np.fft.rfft2(image, s=(out_h, out_w))

    # Center the flipped kernel in an FFT-sized canvas
    k_canvas = np.zeros((out_h, out_w))
    k_canvas[:kh, :kw] = np.flip(kernel)
    ker_fft = np.fft.rfft2(k_canvas)

    result = np.fft.irfft2(img_fft * ker_fft, s=(out_h, out_w))

    ph, pw = kh // 2, kw // 2
    return result[ph : ph + h, pw : pw + w]


def apply_to_image(
    image: np.ndarray,
    kernel: np.ndarray,
    padding: PaddingMode = 'zero',
    mode: ConvMode = 'direct',
    normalize: bool = False,
) -> np.ndarray:
    """
    Apply a 2D kernel to a grayscale (H, W) or RGB (H, W, 3) image.

    Args:
        normalize: If True, linearly stretch output to [0, 255].
                   Use for edge/gradient kernels whose raw output spans negative values.
    """
    fn = (
        convolve2d_fft
        if mode == 'fft'
        else lambda img, k: convolve2d(img, k, padding)
    )

    if image.ndim == 2:
        result = fn(image.astype(float), kernel)
    else:
        channels = [fn(image[:, :, c].astype(float), kernel) for c in range(image.shape[2])]
        result = np.stack(channels, axis=2)

    if normalize:
        lo, hi = result.min(), result.max()
        if hi > lo:
            result = (result - lo) / (hi - lo) * 255.0

    return np.clip(result, 0, 255).astype(np.uint8)


def edge_magnitude(image: np.ndarray, padding: PaddingMode = 'zero', mode: ConvMode = 'direct') -> np.ndarray:
    """
    Combines Sobel X and Y via L2 norm: sqrt(Gx² + Gy²).
    Produces a full edge-strength map stronger than either axis alone.
    """
    from .kernels import KERNELS

    sobel_x = KERNELS['sobel-x'].matrix
    sobel_y = KERNELS['sobel-y'].matrix

    fn = (
        convolve2d_fft
        if mode == 'fft'
        else lambda img, k: convolve2d(img, k, padding)
    )

    gray = image if image.ndim == 2 else np.mean(image, axis=2)
    gray = gray.astype(float)

    gx = fn(gray, sobel_x)
    gy = fn(gray, sobel_y)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)

    lo, hi = magnitude.min(), magnitude.max()
    if hi > lo:
        magnitude = (magnitude - lo) / (hi - lo) * 255.0

    return np.clip(magnitude, 0, 255).astype(np.uint8)
