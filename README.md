# fashion-mnist-cnn-gradcam

A small convolutional neural network trained on Fashion-MNIST, with
Grad-CAM used to actually look at *why* the network confuses specific
pairs of classes — not just report an accuracy number.

## Research question

Fashion-MNIST's 10 classes include several that are visually similar by
construction (Shirt vs. Pullover vs. Coat vs. T-shirt/top — all upper-body
garments photographed the same way). The question this project asks: for
the specific class pairs the model confuses most, does a Grad-CAM heatmap
show the network attending to a plausible, garment-relevant region (collar,
sleeve, hem), or to something that looks like an artifact? That's a
falsifiable thing to check, not just "train a CNN and report accuracy."

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) — 70,000
grayscale 28x28 images, 10 classes, a drop-in harder replacement for MNIST.
Downloaded automatically via `torchvision.datasets.FashionMNIST` the first
time you run the code (cached in `data/`, gitignored).

## Methodology

- **Model** (`src/model.py`): two conv blocks (conv → batchnorm → ReLU →
  maxpool) followed by two fully-connected layers. Deliberately small —
  not a ResNet or VGG variant — because Fashion-MNIST doesn't need one and
  a network this size is something I can actually walk through layer by
  layer in an interview.
- **Training** (`src/train.py`): Adam optimizer, cross-entropy loss, a
  held-out validation split (10% of the official training set) for
  monitoring, the official 10,000-image test set touched only once at the
  end. Seed fixed (`SEED = 42`) for reproducibility.
- **Explainability** (`src/gradcam.py`): Grad-CAM (Selvaraju et al., 2017)
  implemented from the gradient/activation definition directly — forward
  and backward hooks on the last conv block, not a third-party Grad-CAM
  library — so I can explain exactly what every line does.
- **Evaluation** (`src/evaluate.py`): confusion matrix, per-class
  precision/recall/F1, and Grad-CAM heatmaps specifically for the
  highest-count off-diagonal confusion-matrix cells (the actual most-
  confused pairs, not an arbitrary example image).

## Workflow

```
Fashion-MNIST (torchvision, auto-downloaded)
        |
        v
  train/val split (90/10) + untouched test set
        |
        v
  SimpleCNN training (Adam, cross-entropy, seed=42)
        |
        v
  results/model.pt + training_history.json
        |
        v
  evaluate.py: confusion matrix -> most-confused pairs
        |
        v
  Grad-CAM on those specific pairs -> results/figures/gradcam_confused_pairs.png
```

## Repository structure

```
fashion-mnist-cnn-gradcam/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── build_notebook.py
├── src/
│   ├── data.py
│   ├── model.py
│   ├── gradcam.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── 01_train_and_evaluate.ipynb
├── tests/
│   └── test_model_and_gradcam.py
└── results/
    ├── figures/
    └── metrics/
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate  # .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Execution

```bash
python src/train.py      # ~10-25 min on a CPU laptop for 8 epochs
python src/evaluate.py   # confusion matrix, classification report, Grad-CAM figures
pytest tests/ -v         # fast structural tests, no training/download required
```

Or open `notebooks/01_train_and_evaluate.ipynb` and run all cells — it
calls the exact same `src/` functions.

## Results

**Honest status: training was started and interrupted partway through in
this environment (it was killed before completing all 8 epochs) — this
README does not contain fabricated accuracy numbers.** The fast tests
(`pytest tests/`, no training required) pass: the model's forward pass
produces the correct output shape, weight initialization is reproducible
under a fixed seed with `eval()` mode (see the comment in
`test_model_is_deterministic_given_seed` for a real bug this caught —
comparing two models in `train()` mode gave different outputs even with
identical weights, because `nn.Dropout` draws from the *shared* global RNG
stream during the forward pass itself, so the first model's forward call
advances the state the second model's call then reads from), and Grad-CAM
produces a correctly-shaped heatmap including in the degenerate
all-zero-input edge case.

Run `python src/train.py` followed by `python src/evaluate.py` yourself to
produce the real numbers for the table below:

| Metric | Expected range (Fashion-MNIST, a CNN this size) | My run |
|---|---|---|
| Test accuracy | 90-92% is typical for a 2-conv-block CNN | `[TBD - paste measured value from my run]` |
| Most-confused pair | Shirt/Pullover/Coat/T-shirt-top confusion is well documented on this dataset | `[TBD - paste measured value from my run]` |
| Training time (CPU, 8 epochs) | — | `[TBD - paste measured value from my run]` |

## Interpretation

Fill in after running: does the Grad-CAM heatmap for the top confused pair
land on a garment-relevant region (collar/sleeve/hem), or somewhere that
looks arbitrary? That observation — stated plainly, whatever it turns out
to be — is the actual finding of this project, not the accuracy number.

## Limitations

- Fashion-MNIST is a clean, centered, single-garment-per-image benchmark —
  this says nothing about real, cluttered product photography.
- Grad-CAM on a 7x7 feature map (the output resolution of this network's
  last conv block) gives a coarse heatmap, not pixel-precise localization —
  deeper networks with more conv blocks give sharper Grad-CAM maps at the
  cost of more parameters and training time.
- No hyperparameter search was run — 8 epochs, `lr=1e-3`, `batch_size=64`
  were chosen as reasonable defaults, not tuned.

## Future scope

- Compare Grad-CAM against a second explainability method (e.g. SHAP or
  Integrated Gradients) on the same confused pairs, to check whether they
  agree.
- A small hyperparameter sweep (learning rate, batch size) with the
  validation set already set aside for exactly this purpose.

## References

- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep
  Networks via Gradient-based Localization.* ICCV.
- Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image
  Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747.
