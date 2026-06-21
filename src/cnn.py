from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MODEL_PATH = Path(__file__).parent.parent / 'outputs' / 'mnist_cnn.pth'
DATA_DIR = Path(__file__).parent.parent / 'data'


class ConvNet(nn.Module):
    """
    Small CNN trained on MNIST. Architecture kept intentionally minimal so the
    first conv layer's 8 learned 3×3 kernels are easily interpretable — they
    converge to edge detectors and frequency filters similar to hand-crafted ones.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(16 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def train(epochs: int = 3, verbose: bool = True) -> ConvNet:
    """Train on MNIST and persist weights. ~60s on CPU, ~15s with MPS/CUDA."""
    device = _device()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    DATA_DIR.mkdir(exist_ok=True)
    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=0)

    model = ConvNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss, correct = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(images)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == labels).sum().item()

        if verbose:
            acc = correct / len(train_set) * 100
            avg_loss = total_loss / len(loader)
            print(f'  Epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}  acc={acc:.1f}%')

    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    return model.eval()


def load_or_train(epochs: int = 3, verbose: bool = True) -> ConvNet:
    model = ConvNet()
    if MODEL_PATH.exists():
        if verbose:
            print(f'  Loaded saved model from {MODEL_PATH.name}')
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=True))
        except TypeError:
            model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    else:
        if verbose:
            print('  No saved model — training on MNIST (~60s on CPU)...')
        model = train(epochs=epochs, verbose=verbose)
    return model.eval()


def get_learned_kernels(model: ConvNet) -> np.ndarray:
    """Return conv1 kernels as (8, 3, 3) array — each of the 8 learned filters."""
    weights = model.conv1.weight.detach().cpu().numpy()  # (8, 1, 3, 3)
    return weights[:, 0, :, :]  # squeeze input-channel dim -> (8, 3, 3)


def get_feature_maps(model: ConvNet, image_tensor: torch.Tensor) -> dict[str, np.ndarray]:
    """
    Run a single image through the model and capture intermediate activations
    from conv1 and conv2 via forward hooks. Returns (C, H, W) arrays per layer.
    """
    activations: dict[str, np.ndarray] = {}

    def _hook(name: str):
        def fn(_, __, output: torch.Tensor) -> None:
            activations[name] = output.detach().cpu().numpy()[0]  # drop batch dim
        return fn

    handles = [
        model.conv1.register_forward_hook(_hook('conv1')),
        model.conv2.register_forward_hook(_hook('conv2')),
    ]
    with torch.no_grad():
        model(image_tensor.unsqueeze(0))
    for h in handles:
        h.remove()

    return activations


def sample_mnist_tensor() -> torch.Tensor:
    """Return a single MNIST test image as a (1, 28, 28) tensor for demo purposes."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    DATA_DIR.mkdir(exist_ok=True)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    img, _ = test_set[0]
    return img


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
