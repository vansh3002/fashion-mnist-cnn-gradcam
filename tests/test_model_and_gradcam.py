"""Fast sanity tests -- no training, no dataset download. Checks shapes and
that Grad-CAM actually produces a heatmap, not that the model is accurate."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gradcam import GradCAM  # noqa: E402
from model import SimpleCNN  # noqa: E402


def test_model_output_shape():
    model = SimpleCNN(num_classes=10)
    dummy = torch.randn(4, 1, 28, 28)
    out = model(dummy)
    assert out.shape == (4, 10)


def test_model_is_deterministic_given_seed():
    """Same seed -> same initial weights. Both models must be in eval()
    mode for this comparison: in train() mode, nn.Dropout draws from the
    global RNG stream *during the forward pass itself*, so model1's forward
    call advances the shared RNG state before model2's forward call reads
    it -- the two dropout masks would differ even with identical weights,
    which would look like a weight-init bug but isn't one. eval() disables
    dropout entirely, isolating weight initialization as the only thing
    being checked here.
    """
    torch.manual_seed(0)
    model1 = SimpleCNN().eval()
    torch.manual_seed(0)
    model2 = SimpleCNN().eval()
    dummy = torch.randn(1, 1, 28, 28)
    out1 = model1(dummy)
    out2 = model2(dummy)
    assert torch.allclose(out1, out2)


def test_gradcam_output_shape_matches_input():
    model = SimpleCNN()
    model.eval()
    cam = GradCAM(model, model.feature_layer)
    dummy = torch.randn(1, 1, 28, 28, requires_grad=True)
    heatmap = cam.generate(dummy, target_class=0)
    assert heatmap.shape == (28, 28)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0 + 1e-5
    cam.close()


def test_gradcam_handles_all_zero_gradient_case():
    """If every activation is zero (e.g. a dead-ReLU edge case), generate()
    must not raise a divide-by-zero error -- it should return an all-zero
    heatmap instead."""
    model = SimpleCNN()
    model.eval()
    cam = GradCAM(model, model.feature_layer)
    dummy = torch.zeros(1, 1, 28, 28, requires_grad=True)
    heatmap = cam.generate(dummy, target_class=0)
    assert heatmap.shape == (28, 28)
    cam.close()
