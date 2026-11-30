"""Plot the target and trained split models (state dicts) with their selected experts.
Usage: plot_runs.py <out.png> <model.pt>..."""
import sys

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/user/moe-shaping/src")
from joint_floor import X, Y  # noqa: E402
from model.moe import Model  # noqa: E402
from functools import partial  # noqa: E402

from model.router import MLPRouter, SplitRouter  # noqa: E402

paths = sys.argv[2:]
cols = 4
rows = -(-len(paths) // cols)
fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
for ax, path in zip(axes.flat, paths):
    model = Model([1, 1], 4, 2, partial(SplitRouter, selector=MLPRouter))
    # Without the selector's bonus, which only matters in training.
    model.load_state_dict(torch.load(path), strict=False)
    with torch.no_grad():
        pred, outputs = model(X[:, None])
    sel = outputs[0].selected_experts
    always = [e for e in range(4) if (sel == e).any(1).all()]
    ax.plot(X, Y, "k", lw=3, alpha=0.3)
    ax.plot(X, pred[:, 0], "C3", lw=1)
    for j in range(2):
        ax.scatter(X, -4.4 - 0.5 * j + 0 * X, c=[f"C{i}" for i in sel[:, j]], s=2)
    mse = (pred[:, 0] - Y).pow(2).mean().item()
    ax.set_title(f"MSE {mse:.3f}, always selected: {always}", fontsize=8)
    ax.set_ylim(-5.2, 5)
    ax.tick_params(labelsize=6)
for ax in axes.flat[len(paths):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=110)
