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

## 2026-11-30: A less noisy selector signal (step 2)

**Answer: it doesn't help, and the real problem is the gating head, not noise in the selector.** I fit each expert's selector score to "how much the loss would drop with this expert in the pair" instead of copying each token's best swap. From scratch it reaches median MSE 0.15 over 8 seeds, the same as the current margin version (0.15). Started near the true solution, it drifts to about 0.14 on all 4 seeds (margin version: 0.01–0.15). Fairly sure about the cause below: I've seen it in every failed run I inspected.

**Why it fails.** In the failed runs the gating head gets steep, giving weights of 0 or 1, and does the switching itself: it zeroes out whichever selected expert is wrong. That is joint routing's top-1 solution. Once an expert has weight about 0, swapping it in or out changes nothing, so the selector gets no signal and can't take the switching back. The gating head learns from the main loss gradient and corrects every selector mistake, so it wins the race.

**How the selector is trained, in plain words.** Each step, for each token:
1. The selector picks the top-2 experts by its scores, the gating head weights them, and the experts and gating head learn from the loss as usual.
2. Then "what if": take the 4 pairs you get by swapping one chosen expert for an unchosen one, and estimate each pair's loss. The estimate is exact in this toy; at scale you'd try one random swap per token.
3. The selector is nudged so that the experts of the best pair score highest. So it learns, for each input, which experts belong in the pair. It's like a bandit that tries alternatives and remembers which paid off.

**On whether the toy can show a gap:** I doubt a convincing one exists in the 1D linear toy. Linear experts absorb any fixed weight by rescaling, and with a 1D input a linear selector can only produce about one more region than joint routing gets from the same number of experts. Split routing's real advantage is combinatorial: with E experts it can use up to E(E-1)/2 different pairs as distinct functions, while joint routing with hard switching uses about E. That only pays off with richer inputs or deeper models, i.e. at scale. I agree with using the toy only to check that split routing trains, and measuring the benefit at scale.

**Changes to tracked files:** none. I tried the change in `src/model/router.py` and reverted it.

**Next steps** (reply with a number):
1. Cheap check of the cause: train with the gating head reduced to its bias (no slope). It can't fit the target exactly, but the selector would then have to do the switching, and we'd see whether it learns to. No new hyperparameter. About 30 min.
2. Remove the blind spot: score swaps with equal weights for the selector, ignoring the gating head, so experts zeroed out by the gating head still get evaluated. A small change with no new hyperparameter. About 45 min.
3. Stop tuning the toy and compare split routing to joint routing in a small multi-layer or multi-dimensional setting where the combinations could matter. A few hours, and I'd want to agree on the setup first.

## 2026-11-30: Does the gating head know which experts are selected?

**Answer: partly, and for top-2 it's enough.** The gating head gives every expert a score, but the softmax only runs over the selected experts' scores. So for a selected pair `(i, j)` the weights are `sigmoid(h_i - h_j)`, which depends on which pair was picked: B next to specialist 1 gets a different weight than B next to specialist 2. What it can't do is let the ratio between two experts depend on a third selected one: `w_i / w_j = exp(h_i - h_j)` regardless of who else is in the set. That only matters for `top_k >= 3`, and joint routing has the same limit. Sure about this; it follows from the softmax.

**Not the cause of the failure.** The target was built with exactly this gating, and with the selector fixed at the right one, the gating head and experts reach about 0 error. The failure is the gating head compensating for selector mistakes. A gating head that sees the selected set would have even more freedom to compensate, so I'd expect it to make that worse in the toy.

**Where your idea could matter:** with `top_k >= 3` at scale, e.g. gating that attends over the selected experts' outputs. That's more machinery, so I'd only try it once split routing trains at all.

**Changes to tracked files:** none.

**Next steps** (unchanged, reply with a number):
1. Gating head reduced to its bias, to check the cause. About 30 min.
2. Score swaps with equal weights, ignoring the gating head, to remove the blind spot. About 45 min.
3. Compare split vs. joint routing in a small multi-layer or multi-dimensional setting. A few hours, setup to agree first.

## 2026-11-30: Gating head reduced to its bias (step 1)

**Answer: the cause is confirmed. When the gating head can't switch, the selector learns the switching itself.** In every one of the 8 seeds the selection changes along x and the fit follows the target's jumps. 2 of 8 seeds (MSE 0.035, 0.060) match or beat the best this restricted model gets when started at the target's structure (0.063). The other 6 (0.14–0.26) put a switch in the wrong place or merge two pieces, i.e. ordinary local optima like those joint MoEs get. Fairly sure about the cause; 8 seeds is too few to pin down the success rate.

Plot: [gate_bias_runs.png](gate_bias_runs.png). The first panel is the reference started at the target; the others are seeds 0–6. The strips at the bottom show the two selected experts at each x. Setup: `router=split`, `target=split_background`, default config (5000 steps, Adam 1e-2), with `layers.0.router.scorer.0.weight` set to 0 and frozen.

Compared with the full gating head, the MSE is similar (median 0.15 there, 0.15 here). The difference is who does the switching: there the gating weights go to 0/1 and the selector is idle, here the selector does it. A bias-only gating head can't fit this target exactly, so this was a diagnostic, not a fix.

**Changes to tracked files:** added `plot_runs.py` and the plot. No code changes; the gating slope was frozen in my run script.

**Next steps** (reply with a number):
1. Keep the full gating head but score swaps with equal weights for the selector, so experts the gating head zeroed out still get evaluated. This targets exactly the blind spot found here, with no new hyperparameter. About 45 min.
2. Attack the remaining local optima with exploration on the selector, using the repo's existing UCB bonus (its existing `ucb_weight` setting, no new knob). About 1 h.
3. Stop here on the toy and set up a multi-layer or multi-dimensional comparison of split vs. joint routing. A few hours; setup to agree first.

## 2026-11-30: How the selector is trained, with an example

Code: `SplitRouter.update` in `src/model/router.py`.

**Why it needs its own training signal.** A normal router gets gradients because its scores also set the gate weights. The selector's scores are only used to pick the top-2, and a "pick the top-2" step has no gradient. So we build a target for it: which pair should have been picked for this token?

**One training step, for one token at x = -0.5**, with the target's experts (B = 6x, 1 = 1.5, 2 = -1.5, 3 = 0.5 + x) and its gating head. The target value is 1.07.
1. The selector currently picks {B, 2}. The output is -1.64, with loss (1.07 + 1.64)^2 = 7.3. Experts and gating head learn from this loss as usual.
2. Try every pair you get by swapping one picked expert for an unpicked one, and compute its loss:
   - {B, 1}: output 1.07, loss 0
   - {B, 3}: output -0.29, loss 1.8
   - {1, 2}: output 0, loss 1.1
   - {2, 3}: output -0.75, loss 3.3
3. The best pair is {B, 1}. Train the selector like a classifier on this token: the scores of B and 1 at x = -0.5 should each be at least 1 higher than the scores of 2 and 3. That's a hinge loss, and its gradient goes into the selector's weights; the optimizer then steps them with everything else.

Over many tokens the selector learns, for every x, which experts belong in the pair. It never needs a gradient through the top-2 itself.

**The second-order formula** only replaces step 2's "compute the loss" in layers that aren't the last one. There you'd only know the change of that layer's output, not the final loss, so you estimate the loss change from the gradient. In this one-layer toy it equals computing the loss exactly, as above.

**Cost:** step 2 needs the output of each swapped-in expert, i.e. extra expert computations. The toy computes all experts anyway. At scale you'd try one random swap per token instead of all of them.

**Next steps:** unchanged from the previous entry (1: score swaps with equal weights, 2: UCB exploration on the selector, 3: scale-up setting).

## 2026-11-30: Exploration on the selector: discounted UCB and aux-free load balancing (step 2)

**Answer: neither helps much, because neither stops the gating head from taking over the switching.** Over 8 seeds, median MSE (target 0): no bonus 0.16, discounted UCB 0.12, aux-free load balancing 0.13; no seed gets below 0.035. UCB is maybe slightly better, but that's within the seed noise. In every UCB and load-balancing run, on 30–80% of x one of the two selected experts has a gate weight below 0.02. That never happens in the target, whose smallest weight is 0.05, so the gating head is zeroing out experts there. Sure that exploration alone doesn't fix this; less sure about the small UCB gain.

Plot of the UCB runs, seeds 0–7, drawn without the bonus: [ucb_runs.png](ucb_runs.png). The smooth S-shaped steps at the jumps come from the gating head blending between experts.

| selector bonus | per-seed MSE (seeds 0–7) | median |
|---|---|---|
| none | 0.060 0.125 0.170 0.059 0.252 0.149 0.253 0.274 | 0.16 |
| discounted UCB (`ucb_weight=1`, `per_step=true`, `discount=0.5`) | 0.128 0.255 0.150 0.099 0.108 0.155 0.035 0.091 | 0.12 |
| aux-free LB (`gamma=2e-3`, decay over steps 0–1500) | 0.131 0.169 0.274 0.047 0.152 0.137 0.133 0.133 | 0.13 |

The MSE is with the bonus still active, as in training, since discounted UCB's bonus never decays to zero. Without it, the UCB median is 0.10.

**Changes to tracked files:**
- `SplitRouter` now takes its selector as any `MLPRouter` (`router.selector` in the config), so any existing bonus router (UCB, load balancing, ...) works as the selector without new code.
- `configs/router/split.yaml` and the target config are updated for this. The plain split router gives exactly the same results as before (seed 0: 0.0596).
- Added `experiments/split_exploration.sh` to rerun all three through `main.py`. My numbers come from a run script outside the repo with the same configs.

**Next steps** (reply with a number):
1. Stop the gating head from covering for the selector, with no new hyperparameter: only let the gating head learn on tokens where the current selection is already the best of the swaps tried. Then it can't learn to zero out a wrong expert. About 45 min.
2. Score the swaps with equal weights for the selector, so experts zeroed out by the gating head are still evaluated. About 45 min. 1 and 2 can be combined.
3. Move to a multi-layer or multi-dimensional setting. A few hours, setup to agree first.

## 2026-11-30: Gating head learns only where the selection is locally best (step 1)

**Answer: it helps partly.** Median MSE over 8 seeds drops from 0.16 to 0.12, and seed 3 reaches 0.024, the best from-scratch fit so far with the full gating head ([gate_keep_runs.png](gate_keep_runs.png), seed 3 is the 4th panel). In seeds 3 and 5 the gating head no longer zeroes out experts: the share of x with a gate weight below 0.02 is 0 (it was 30–80% in every earlier run). In the other 6 seeds it still happens (35–97%), so the takeover is reduced, not gone. Fairly sure the change does what it should; 8 seeds is too few to call the size of the gain.

| | per-seed MSE (seeds 0–7) | median |
|---|---|---|
| before | 0.060 0.125 0.170 0.059 0.252 0.149 0.253 0.274 | 0.16 |
| gating head learns only where no swap is better | 0.037 0.143 0.100 0.024 0.133 0.067 0.212 0.322 | 0.12 |

**My guess why the takeover still happens:** this rule only blocks it on tokens where a better pair exists among the swaps tried. A selection can be locally best even when one expert in it is useless; then the gating head can still learn to zero that expert out, and no single swap fixes it. This is speculative; I haven't checked it.

**On your question about the equal-weights option:** you're right. It would only give the selector its signal back after the gating head has zeroed an expert out, which treats the symptom, not the cause.

**Changes to tracked files:**
- `SplitRouter.update` now replaces the gating head's gradient with one from only the tokens where the current selection beats every swap tried. No new hyperparameter.
- `MoELayer` keeps the gradient of the gating scores for this.
- Checked that `bandit` and `random` routers still run.

**Next steps** (reply with a number):
1. Add discounted UCB on the selector on top of this. Exploration could move the remaining seeds out of their local optima now that the gating head interferes less. About 30 min.
2. Check my guess above: log over training when and where the gating head turns steep in the failed seeds. About 30 min.
3. Move to a multi-layer or multi-dimensional setting. A few hours, setup to agree first.

## 2026-11-30: Discounted UCB on top, and how many tokens the gating head learns from (step 1)

**Answer: UCB makes it worse here, and the gating head isn't starved.**
- **UCB:** with discounted UCB on the selector (`discount=0.5`, per step), median MSE over 8 seeds rises from 0.12 to 0.14 with the bonus turned off for evaluation (0.20 with it on). No seed gets below 0.06.
- **Your concern:** the gating head learns from 30–60% of tokens at the very start and 45–100% later ([gating_token_share.png](gating_token_share.png)), so it's never close to starved. UCB lowers that share by about 10 points, because its exploration picks pairs that a swap would beat.

Sure the gating head isn't starved in this toy; fairly sure about UCB, within 8 seeds.

| | per-seed MSE (seeds 0–7) | median |
|---|---|---|
| gating head learns only where no swap is better | 0.037 0.143 0.100 0.024 0.133 0.067 0.212 0.322 | 0.12 |
| + discounted UCB, evaluated without the bonus | 0.148 0.062 0.101 0.071 0.140 0.205 0.244 0.280 | 0.14 |

**What the curves show.** The two good seeds (3 and 5, thick lines) climb to 90–100%: the selection becomes the best available almost everywhere. The failed seeds plateau at 45–75%. So on 25–55% of tokens a single swap would lower the loss, yet the selector never adopts it. In those seeds the bottleneck is now the selector, not the gating head. My guess, unchecked: the per-token best swaps there contradict each other in a way a linear selector can't represent, so it settles on a compromise.

**Your concern at scale.** It could matter more there: with many experts, a token's selection may rarely be the best of the swaps tried. If so, a softer version would learn on every token but count tokens less the more a swap would help. I'd only add that if we see starvation.

**Changes to tracked files:** added the plot. No code changes. My run script now records `swapped_fraction`, which `SplitRouter` already logs to wandb.

**Next steps** (reply with a number):
1. Check the selector guess: in a failed seed, compare the per-token best pairs with what a linear selector can represent, e.g. by fitting a fresh linear selector to them offline. About 30 min.
2. Give the selector more capacity (`router.selector.hidden_dim=16 router.selector.num_layers=2`) to see if the failed seeds then follow the best swaps. Existing settings, no new code. About 20 min.
3. Move to a multi-layer or multi-dimensional setting. A few hours, setup to agree first.
