"""Share of seeds that fit each target (MSE below 1% of the target's variance) for joint
routing, joint routing with the swap loss, and split routing, from proto.py's
results.jsonl. Usage: plot_summary.py <results.jsonl> <out.png>"""

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GENTLE_VAR = 2.3029  # variance of the split_background target on the grid
runs = {}
for line in open(sys.argv[1]):
    run = json.loads(line)
    runs[run["name"]] = run


def fit_share(name):
    run = runs[name]
    if "fit<1%var" in run:
        return run["fit<1%var"]
    return float(np.mean(np.array(run["mse"]) < 0.01 * GENTLE_VAR))


TARGETS = {
    "split_background": "gentle",
    "fixed_balanced": "fixed_balanced",
    "fixed_imbalanced_pair": "fixed_imbalanced_pair",
    "random_model": "random_model",
    "piecewise_linear": "piecewise_linear",
}
# Run names per (router size, method); gentle's runs predate the naming scheme.
NAMES = {
    ("linear", "joint"): {"gentle": "joint", "*": "{t}__joint_lin"},
    ("linear", "joint + swap loss"): {"*": "{t}__jointswap_lin"},
    ("linear", "split"): {"gentle": "gentle__split_lin_pw", "*": "{t}__split_lin"},
    ("MLP", "joint"): {"gentle": "joint_mlp", "*": "{t}__joint_mlp"},
    ("MLP", "joint + swap loss"): {"*": "{t}__jointswap_mlp"},
    ("MLP", "split"): {"gentle": "pw_sample1", "*": "{t}__split_mlp"},
}
METHODS = ["joint", "joint + swap loss", "split"]
COLORS = {"joint": "#257de0", "joint + swap loss": "#f47230", "split": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
rows = np.arange(len(TARGETS))[::-1]
height = 0.26
for ax, size in zip(axes, ["linear", "MLP"]):
    for m, method in enumerate(METHODS):
        names = NAMES[(size, method)]
        shares = [
            fit_share(names.get(short, names["*"]).format(t=short))
            for short in TARGETS.values()
        ]
        ys = rows + (1 - m) * height
        ax.barh(ys, shares, height=height, color=COLORS[method], edgecolor="white",
                linewidth=1.5, label=method)
        for y, share in zip(ys, shares):
            ax.text(share + 0.015, y, f"{share:.0%}", va="center", fontsize=7, color=TEXT)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.set_title(f"{size} routers", fontsize=10, color=TEXT, loc="left")
axes[0].set_yticks(rows)
axes[0].set_yticklabels(list(TARGETS), fontsize=8, color=TEXT)
axes[0].legend(loc="lower center", bbox_to_anchor=(1.05, -0.2), ncol=3, frameon=False,
               fontsize=8)
fig.suptitle("Share of 64 seeds that fit the target (MSE < 1% of its variance), 5000 steps",
             fontsize=10, color=TEXT, x=0.02, ha="left")
plt.tight_layout()
plt.savefig(sys.argv[2], dpi=200, bbox_inches="tight")
