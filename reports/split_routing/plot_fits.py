"""Plot the target and the best joint fits saved by joint_floor.py."""
import sys

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from joint_floor import X, Y, moe

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, path in zip(axes, sys.argv[1:]):
    p = torch.load(path)
    E = p["a"].numel()
    pred = moe(X, *[p[k][None] for k in ["rw", "rc", "rw", "rc", "a", "b"]])[0]
    sel = (p["rw"] * X[:, None] + p["rc"]).topk(2, -1).indices
    ax.plot(X, Y, "k", lw=3, alpha=0.4, label="target (split, 4 experts)")
    ax.plot(X, pred.detach(), "C3", lw=1.2, label=f"joint, {E} experts")
    for i in range(E):
        ax.plot(X, p["a"][i] * X + p["b"][i], ":", lw=0.8, color=f"C{i}")
    for j in range(2):  # strip with the selected experts
        ax.scatter(X, -4.6 - 0.4 * j + 0 * X, c=[f"C{i}" for i in sel[:, j]], s=2)
    mse = (pred - Y).pow(2).mean().item()
    ax.set_title(f"joint, {E} experts, |router slope| <= 1.5: MSE {mse:.4f}")
    ax.set_ylim(-5.2, 5)
    ax.legend(fontsize=7, loc="upper left")
plt.tight_layout()
plt.savefig("joint_fits.png", dpi=130)
