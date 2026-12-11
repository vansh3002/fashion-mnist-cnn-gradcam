"""Grad-CAM (Selvaraju et al., 2017): a visual explanation for a CNN's decision.

Core idea: the gradient of the predicted class score with respect to the
last conv layer's feature maps tells you how much each feature map
contributed to that prediction. Global-average-pool those gradients per
channel to get an importance weight per channel, then take a weighted sum
of the feature maps themselves -- ReLU'd, because we only care about
features that push *toward* the predicted class, not away from it. The
result is a coarse heatmap, upsampled back to image resolution, showing
where the network "looked" to make its decision.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        self._forward_handle = target_layer.register_forward_hook(self._save_activations)
        self._backward_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, output):
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, target_class: int) -> torch.Tensor:
        """input_tensor: (1, C, H, W). Returns a (H, W) heatmap in [0, 1]."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, target_class]
        score.backward()

        # Global-average-pool the gradients over spatial dims -> one weight per channel.
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        weighted_activations = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        heatmap = F.relu(weighted_activations)

        heatmap = heatmap.squeeze()
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        heatmap = F.interpolate(
            heatmap.unsqueeze(0).unsqueeze(0),
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze()
        return heatmap

    def close(self):
        self._forward_handle.remove()
        self._backward_handle.remove()
