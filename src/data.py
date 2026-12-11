"""Fashion-MNIST loading. Downloads once to ./data via torchvision, then reuses the cache."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Fashion-MNIST's own published per-channel mean/std (grayscale, single channel).
_MEAN, _STD = (0.2860,), (0.3530,)


def get_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])


def get_dataloaders(batch_size: int = 64, val_fraction: float = 0.1, seed: int = 42):
    """Returns (train_loader, val_loader, test_loader).

    val_fraction splits out a validation set from the official 60,000-image
    training set (held out from training, used only for model selection) —
    the official 10,000-image test set is never touched until final evaluation.
    """
    transform = get_transforms()

    full_train = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True, transform=transform)

    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = torch.utils.data.random_split(full_train, [n_train, n_val], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader
