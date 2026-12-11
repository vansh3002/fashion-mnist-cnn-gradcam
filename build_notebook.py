"""Generates notebooks/01_train_and_evaluate.ipynb from this script, so the
notebook's code always matches src/ exactly instead of drifting. Run once:
python build_notebook.py

The notebook is saved WITHOUT executed outputs -- run it yourself (Kernel ->
Restart & Run All) to produce real outputs. This repo does not ship fake
notebook output cells.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
    "# Fashion-MNIST CNN with Grad-CAM — training and evaluation\n\n"
    "This notebook calls the same code in `src/` directly (`train.py`, "
    "`evaluate.py`) rather than duplicating logic here, so there is exactly "
    "one implementation of the training loop and the Grad-CAM code to keep "
    "correct.\n\n"
    "Run all cells top to bottom. On a CPU laptop, training for 8 epochs "
    "takes roughly 10-25 minutes depending on hardware."
))

cells.append(nbf.v4.new_code_cell(
    "import sys\n"
    "sys.path.insert(0, 'src')\n\n"
    "from train import train\n"
    "from evaluate import main as run_evaluation"
))

cells.append(nbf.v4.new_markdown_cell("## 1. Train the model"))
cells.append(nbf.v4.new_code_cell("history = train(epochs=8, lr=1e-3, batch_size=64)"))

cells.append(nbf.v4.new_markdown_cell(
    "## 2. Evaluate: confusion matrix, classification report, Grad-CAM\n\n"
    "Saves figures to `results/figures/` and metrics to `results/metrics/`."
))
cells.append(nbf.v4.new_code_cell("run_evaluation()"))

cells.append(nbf.v4.new_markdown_cell(
    "## 3. Inspect results inline"
))
cells.append(nbf.v4.new_code_cell(
    "from IPython.display import Image, display\n"
    "display(Image('results/figures/training_curves.png'))\n"
    "display(Image('results/figures/confusion_matrix.png'))\n"
    "display(Image('results/figures/gradcam_confused_pairs.png'))"
))

cells.append(nbf.v4.new_markdown_cell(
    "## 4. Read the numeric results\n\n"
    "`results/metrics/classification_report.json` has per-class precision/"
    "recall/F1. `results/metrics/training_history.json` has the loss/"
    "accuracy curves and final test accuracy."
))
cells.append(nbf.v4.new_code_cell(
    "import json\n"
    "with open('results/metrics/classification_report.json') as f:\n"
    "    report = json.load(f)\n"
    "with open('results/metrics/training_history.json') as f:\n"
    "    hist = json.load(f)\n\n"
    "print('Test accuracy:', hist['test_acc'])\n"
    "print('Training time (s):', hist['training_time_seconds'])"
))

nb["cells"] = cells
with open("notebooks/01_train_and_evaluate.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Wrote notebooks/01_train_and_evaluate.ipynb")
