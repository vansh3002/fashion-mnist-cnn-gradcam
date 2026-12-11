"""A small CNN for Fashion-MNIST, kept simple enough to fully explain in an interview."""

import torch.nn as nn


class SimpleCNN(nn.Module):
    """Two conv blocks (conv -> BN -> ReLU -> maxpool) + two FC layers.

    Deliberately not a ResNet/VGG-style deep network -- Fashion-MNIST's
    28x28 grayscale images and 10 classes don't need one, and a network this
    small trains in a few minutes on CPU while still comfortably beating a
    linear baseline. The last conv layer (self.conv2) is exposed as
    `self.feature_layer` for Grad-CAM to hook into.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28x28 -> 14x14
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        # Grad-CAM hooks onto the output of this layer (last conv feature map,
        # before the final maxpool/flatten) -- see src/gradcam.py.
        self.feature_layer = self.conv2

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.classifier(x)
