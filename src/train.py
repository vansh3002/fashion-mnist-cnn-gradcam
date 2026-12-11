"""Train SimpleCNN on Fashion-MNIST. Run: python src/train.py"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from model import SimpleCNN

SEED = 42
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODEL_PATH = RESULTS_DIR / "model.pt"
HISTORY_PATH = RESULTS_DIR / "metrics" / "training_history.json"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def train(epochs: int = 8, lr: float = 1e-3, batch_size: int = 64) -> dict:
    set_seed()
    device = torch.device("cpu")

    train_loader, val_loader, test_loader = get_dataloaders(batch_size=batch_size, seed=SEED)

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

    elapsed = time.time() - start
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Training time: {elapsed:.1f}s")
    print(f"Test loss={test_loss:.4f}  Test accuracy={test_acc:.4f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics").mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)

    history["test_loss"] = test_loss
    history["test_acc"] = test_acc
    history["training_time_seconds"] = elapsed
    history["epochs"] = epochs
    history["seed"] = SEED
    with open(HISTORY_PATH, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    return history


if __name__ == "__main__":
    train()
