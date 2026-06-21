#!/usr/bin/env python3
"""
Matrix Convolution Engine
~~~~~~~~~~~~~~~~~~~~~~~~~
Apply hand-crafted image filters, train a CNN on MNIST, and compare
what the network learns against classical kernel design.

Usage:
    python convolve.py apply  -i photo.jpg -f sobel-x
    python convolve.py apply  -i photo.jpg -f all
    python convolve.py apply  -i photo.jpg --custom "0,-1,0;-1,4,-1;0,-1,0"
    python convolve.py kernels
    python convolve.py train-cnn
    python convolve.py analyze -i photo.jpg
"""
from __future__ import annotations
from pathlib import Path

import click
import numpy as np
from PIL import Image
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
def cli() -> None:
    """Matrix Convolution Engine — image filtering & CNN kernel visualizer."""


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------

@cli.command()
@click.option('--image',   '-i', required=True,  help='Path to input image.')
@click.option('--filter',  '-f', 'filter_name',  default='all',
              help='Filter name, or "all" to generate a comparison grid. '
                   'Run `kernels` to see all options.')
@click.option('--custom',  '-c', default=None,
              help='Custom kernel. Rows separated by ";", values by ",". '
                   'Example: "0,-1,0;-1,4,-1;0,-1,0"')
@click.option('--padding', '-p', default='zero',
              type=click.Choice(['zero', 'mirror', 'wrap']),
              help='Border padding strategy (default: zero).')
@click.option('--mode',    '-m', default='direct',
              type=click.Choice(['direct', 'fft']),
              help='Convolution algorithm. Use fft for large kernels (≥7×7).')
@click.option('--output',  '-o', default=None, help='Output file path.')
def apply(image: str, filter_name: str, custom: str | None,
          padding: str, mode: str, output: str | None) -> None:
    """Apply a convolution filter to an image."""
    from src.kernels import KERNELS, parse_custom_kernel
    from src.convolution import apply_to_image
    from src.visualize import save_comparison_grid, save_single_filter

    _require_image(image)

    if custom:
        try:
            kernel = parse_custom_kernel(custom)
        except ValueError as e:
            console.print(f'[red]{e}[/red]')
            raise SystemExit(1)

        _print_kernel(kernel, title='Custom kernel')
        gray = _to_gray(image)
        result = apply_to_image(gray, kernel, padding=padding, mode=mode, normalize=True)
        out = _save_array(result, output or 'outputs/custom_filter.png')
        console.print(f'[green]✓ Saved to {out}[/green]')
        return

    if filter_name == 'all':
        console.print('[cyan]Generating comparison grid...[/cyan]')
        out = save_comparison_grid(image, output)
    elif filter_name in KERNELS:
        k = KERNELS[filter_name]
        console.print(f'[cyan]Applying {k.name}...[/cyan]')
        _print_kernel(k.matrix, title=k.name, description=k.description)
        out = save_single_filter(image, filter_name, padding=padding, mode=mode, output_path=output)
    else:
        console.print(f'[red]Unknown filter "{filter_name}". Run `kernels` to list options.[/red]')
        raise SystemExit(1)

    console.print(f'[green]✓ Saved to {out}[/green]')


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------

@cli.command()
@click.option('--output', '-o', default=None, help='Output path for kernel weight grid image.')
def kernels(output: str | None) -> None:
    """List all available kernels and save a weight-matrix visualization."""
    from src.kernels import KERNELS
    from src.visualize import save_kernel_grid

    table = Table(title='Available Kernels', box=box.ROUNDED, border_style='cyan')
    table.add_column('Name',        style='cyan',  no_wrap=True)
    table.add_column('Size',        style='yellow', justify='center')
    table.add_column('Normalizes',  style='magenta', justify='center')
    table.add_column('Description', style='white')

    for key, k in KERNELS.items():
        sh = k.matrix.shape
        table.add_row(key, f'{sh[0]}×{sh[1]}', '✓' if k.normalize else '—', k.description)

    console.print(table)

    out = save_kernel_grid(output)
    console.print(f'\n[green]✓ Kernel grid saved to {out}[/green]')


# ---------------------------------------------------------------------------
# train-cnn
# ---------------------------------------------------------------------------

@cli.command('train-cnn')
@click.option('--epochs', default=3, show_default=True, help='Training epochs.')
@click.option('--force',  is_flag=True, default=False,
              help='Re-train even if a saved model already exists.')
def train_cnn(epochs: int, force: bool) -> None:
    """Train a CNN on MNIST and save the weights to outputs/mnist_cnn.pth."""
    from src.cnn import MODEL_PATH, train

    if MODEL_PATH.exists() and not force:
        console.print(f'[yellow]Model already exists at {MODEL_PATH}. Use --force to retrain.[/yellow]')
        return

    console.print(Panel(
        f'Training ConvNet on MNIST for [bold]{epochs}[/bold] epoch(s).\n'
        'Architecture: Conv(1→8, 3×3) → Conv(8→16, 3×3) → MaxPool → FC(784→128→10)',
        title='Training', border_style='cyan',
    ))
    train(epochs=epochs, verbose=True)
    console.print(f'[green]✓ Model saved to {MODEL_PATH}[/green]')


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------

@cli.command()
@click.option('--image',  '-i', default=None,
              help='Input image. Omit to use a random MNIST sample.')
@click.option('--output', '-o', default=None, help='Output path for analysis figure.')
@click.option('--epochs',       default=3, show_default=True,
              help='Epochs to train if no saved model found.')
def analyze(image: str | None, output: str | None, epochs: int) -> None:
    """
    Full ML analysis: compare CNN-learned kernels against hand-crafted filters
    and visualize layer-by-layer feature map activations.
    """
    from src.cnn import load_or_train
    from src.visualize import save_cnn_analysis

    if image:
        _require_image(image)

    console.print('[cyan]Loading CNN model...[/cyan]')
    model = load_or_train(epochs=epochs, verbose=True)

    console.print('[cyan]Extracting learned kernels and feature maps...[/cyan]')
    out = save_cnn_analysis(image, model, output)
    console.print(f'[green]✓ Analysis saved to {out}[/green]')

    console.print(Panel(
        '[bold]What you\'re seeing:[/bold]\n\n'
        '• [cyan]Row 1[/cyan] — 8 kernels the CNN learned from data (no human design)\n'
        '• [cyan]Row 2[/cyan] — Hand-crafted kernels from classical image processing\n'
        '• [cyan]Row 3[/cyan] — What each learned kernel "sees" in your input image (Conv1)\n'
        '• [cyan]Row 4[/cyan] — Higher-level feature maps after a second conv + pooling layer\n\n'
        'Notice: learned kernels often resemble edge detectors and frequency filters —\n'
        'the same patterns signal processing engineers designed by hand decades ago.',
        title='Reading the output', border_style='yellow',
    ))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_image(path: str) -> None:
    if not Path(path).exists():
        console.print(f'[red]Image not found: {path}[/red]')
        raise SystemExit(1)


def _to_gray(path: str, max_side: int = 512) -> np.ndarray:
    img = Image.open(path).convert('L')
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    return np.array(img)


def _save_array(arr: np.ndarray, path: str) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def _print_kernel(matrix: np.ndarray, title: str = 'Kernel',
                  description: str = '') -> None:
    rows = []
    for row in matrix:
        rows.append('  '.join(f'{v:6.3f}' for v in row))
    body = '\n'.join(rows)
    if description:
        body += f'\n\n[dim]{description}[/dim]'
    console.print(Panel(body, title=f'[bold cyan]{title}[/bold cyan]', border_style='dim'))


if __name__ == '__main__':
    cli()
