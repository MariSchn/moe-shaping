"""The toy's end-of-run plots for an LM run: renders the per-step expert counts and biases that
Megatron's --expert-load-file wrote with the toy's `render` into `<out_dir>/anims/` and logs them
to the W&B run (from WANDB_RUN_ID, WANDB_PROJECT, WANDB_ENTITY), one row per layer.

Usage: uv run python lm/log_plots.py <expert_load.jsonl> <out_dir>
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import wandb  # noqa: E402
from monitoring.visualization import render  # noqa: E402


def main(path: str, out_dir: str) -> None:
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    pulls = np.cumsum([row["sample_count"] for row in rows], axis=0)
    frames = []
    for row, row_pulls in zip(rows, pulls):
        layers = [{"sample_count": np.array(counts)} for counts in row["sample_count"]]
        # Like the toy's load-balancing router, which plots its biases and pulls.
        if "routing_biases" in row:
            for layer, biases, layer_pulls in zip(layers, row["routing_biases"], row_pulls):
                layer["routing_biases"] = np.array(biases)
                layer["pulls"] = layer_pulls
        frames.append({"step": row["iteration"], "layers": layers})

    render(frames, os.path.join(out_dir, "anims"), animate=True)
    layer_ids = rows[0].get("layers", range(len(frames[0]["layers"])))
    with wandb.init(dir=out_dir, resume="must") as run:
        run.define_metric("plots/anims/*", step_metric="layer")
        for i, layer_id in enumerate(layer_ids):
            layer_dir = Path(out_dir) / "anims" / f"layer{i}"
            plots = {"layer": layer_id}
            for path in sorted(layer_dir.iterdir()):
                key = f"plots/anims/{path.stem}"
                if path.suffix == ".png":
                    plots[key] = wandb.Image(str(path))
                elif path.suffix == ".mp4":
                    plots[key] = wandb.Video(str(path), format="mp4")
            run.log(plots)


if __name__ == "__main__":
    main(*sys.argv[1:])
