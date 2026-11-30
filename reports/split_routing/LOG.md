# Split routing log

## 2026-11-30: Can joint routing still fit the counterexample?

**Answer: yes, almost perfectly, so we can't claim joint routing is bad on this target.** It's not overfitting: joint routing builds the same function a different way. The best joint MoE with 6 experts reaches MSE 0.0009 (target variance 2.3, so 0.04% unexplained), with 4 experts 0.0078, both with router slopes capped at 1.5 (the split solution's own largest slope). Fairly sure: the joint fits are the best of 2 x 512 restarts; better ones may exist, which only strengthens this.

Plot: [joint_fits.png](joint_fits.png). Joint routing doesn't keep expert B paired with each specialist. It uses different pairs and larger expert outputs, which reproduce the jumps and the curves closely. The theorem from last time still holds (an exact fit is impossible), but the leftover error is tiny.

Best joint MSE by router-slope cap (`joint_floor.py`):

| experts | cap 1.5 | cap 5 | no cap |
|---|---|---|---|
| 4 | 0.0078 | 0.022 | 0.017 |
| 6 | 0.0009 | 0.011 | 0.010 |

A steeper router doesn't help; the uncapped runs are just harder to optimize.

**How the selector's training signal works.** For each token, a MoE layer outputs `y`. Swapping one selected expert for another changes that output by some `d`. Backprop already gives `g`, the gradient of the loss with respect to `y`. A second-order Taylor expansion then estimates the change in loss as `g·d + |d|^2 / output_dim`. That is exact for the last layer with MSE and an approximation in earlier layers. The estimate itself is one dot product per candidate, so it's cheap. The cost is computing `d`, which needs the swapped-in expert's output for that token, i.e. one extra expert forward per swap tried. Right now nothing is sampled: the toy computes every expert anyway, so it tries all `top_k * (num_experts - top_k)` = 4 swaps. At scale you'd try one random swap per token: about `1/top_k` extra expert compute (+12.5% for top-8), less if only some tokens get one. The selector is then trained to rank the experts of the best-looking candidate on top.

**Changes to tracked files:** added `reports/split_routing/` (this log, `joint_floor.py`, `plot_fits.py`, the plot). No code changes.

**Next steps** (reply with a number):
1. Find a target where joint routing has a real error gap, e.g. one that reuses specialists across regions or has more regions than joint routing can cover with its experts. I'd check each candidate with `joint_floor.py` first. About 1–2 h.
2. Make split routing learnable on the current target without new hyperparameters. Idea: the selector learns each expert's average estimated loss change instead of copying each token's winning swap, which should cut the noise that made it drift. About 1 h.
3. Both, 1 first, since without a gap, learnability doesn't prove the point.
