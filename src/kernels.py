import numpy as np
from dataclasses import dataclass


@dataclass
class Kernel:
    name: str
    matrix: np.ndarray
    description: str
    normalize: bool = False  # stretch output to 0-255 (needed for edge/gradient kernels)


KERNELS: dict[str, Kernel] = {
    'identity': Kernel(
        name='Identity',
        matrix=np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float),
        description='No change — verifies pipeline correctness',
    ),
    'box-blur': Kernel(
        name='Box Blur',
        matrix=np.ones((3, 3), dtype=float) / 9,
        description='Averages all 9 neighbors equally',
    ),
    'gaussian-blur': Kernel(
        name='Gaussian Blur 3×3',
        matrix=np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16,
        description='Weighted average, heavier at center (approximates Gaussian distribution)',
    ),
    'gaussian-blur-5': Kernel(
        name='Gaussian Blur 5×5',
        matrix=np.array([
            [1,  4,  6,  4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1,  4,  6,  4, 1],
        ], dtype=float) / 256,
        description='Larger Gaussian — smoother, more expensive',
    ),
    'sharpen': Kernel(
        name='Sharpen',
        matrix=np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float),
        description='Amplifies center pixel, subtracts neighbors — enhances fine detail',
    ),
    'sobel-x': Kernel(
        name='Sobel X',
        matrix=np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
        description='Gradient in X direction — highlights vertical edges',
        normalize=True,
    ),
    'sobel-y': Kernel(
        name='Sobel Y',
        matrix=np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float),
        description='Gradient in Y direction — highlights horizontal edges',
        normalize=True,
    ),
    'laplacian': Kernel(
        name='Laplacian',
        matrix=np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=float),
        description='Second derivative — detects all edges regardless of direction',
        normalize=True,
    ),
    'emboss': Kernel(
        name='Emboss',
        matrix=np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=float),
        description='Diagonal gradient — creates a raised 3D texture illusion',
        normalize=True,
    ),
    'ridge': Kernel(
        name='Ridge Detection',
        matrix=np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=float),
        description='All-direction edge detector — similar to what CNNs learn early on',
        normalize=True,
    ),
    'unsharp-mask': Kernel(
        name='Unsharp Mask',
        matrix=np.array([
            [-1, -1, -1, -1, -1],
            [-1,  2,  2,  2, -1],
            [-1,  2,  8,  2, -1],
            [-1,  2,  2,  2, -1],
            [-1, -1, -1, -1, -1],
        ], dtype=float) / 8,
        description='Subtracts blurred version from original — professional sharpening technique',
    ),
}

# Filters shown in the comparison grid (excludes 5×5 variants to keep grid clean)
COMPARISON_SET = [k for k in KERNELS if k not in ('gaussian-blur-5', 'unsharp-mask')]


def parse_custom_kernel(kernel_str: str) -> np.ndarray:
    """Parse a kernel string like '0,-1,0;-1,4,-1;0,-1,0' into a numpy array."""
    try:
        rows = [row.strip() for row in kernel_str.strip().split(';')]
        matrix = [[float(v) for v in row.split(',')] for row in rows]
        arr = np.array(matrix, dtype=float)
        if arr.ndim != 2:
            raise ValueError
        return arr
    except (ValueError, IndexError) as e:
        raise ValueError(
            f'Invalid kernel format. Use rows separated by ";" and values by ","\n'
            f'Example: "0,-1,0;-1,4,-1;0,-1,0"'
        ) from e
