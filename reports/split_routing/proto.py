"""Vectorized copy of the repo's training of one MoE layer on the split_background target
(4 linear experts, top-2, linear routers, Adam 1e-2, batch 128, 5000 steps), for many
seeds at once. Prints the per-seed MSE on a grid and a summary, and appends it to
results.jsonl.

Usage: proto.py --name NAME [--routing joint|split] [options below]
"""

import argparse
import itertools
import json
import time

import torch

torch.set_num_threads(1)

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--routing", default="split", choices=["joint", "split"])
# What the experts and the gating head learn on: the selector's selection, or the best
# candidate of the local search (hard EM).
p.add_argument("--train_on", default="selected", choices=["selected", "best"])
# With train_on=selected: whether the gating head / experts learn on every token or
# only where no candidate beats the selection.
p.add_argument("--gate", default="best_only", choices=["all", "best_only"])
p.add_argument("--experts", default="all", choices=["all", "best_only"])
p.add_argument("--candidates", default="swaps", choices=["swaps", "all", "sample1"])
p.add_argument("--selector", default="linear", choices=["linear", "mlp"])
# The joint router, or the split router's gating head.
p.add_argument("--scorer", default="linear", choices=["linear", "mlp"])
# hinge: the best candidate's experts outscore every other expert by 1. pairwise: in
# every tried swap, the better of the two swapped experts outscores the worse by 1.
p.add_argument("--sel_loss", default="hinge", choices=["hinge", "ce", "pairwise"])
p.add_argument(
    "--target",
    default="gentle",
    choices=["gentle", "saw", "fixed_balanced", "fixed_imbalanced_pair", "random_model", "piecewise_linear"],
)
# Joint routing only: also train the router with the selector's loss on swaps.
p.add_argument("--joint_swap_loss", action="store_true")
p.add_argument("--seeds", type=int, default=64)
p.add_argument("--steps", type=int, default=5000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--save", action="store_true", help="save the final parameters")
args = p.parse_args()
torch.manual_seed(args.seed)

E, K, B, R = 4, 2, 128, args.seeds
# Targets: split_background ("gentle") and its variant "saw" are split MoEs; the
# repo's fixed_balanced, fixed_imbalanced_pair and random_model are joint MoEs, and
# piecewise_linear has 4 random pieces. Parameters are (R, E), one target per seed.
SPLIT_TARGETS = {
    "gentle": dict(
        sw=[0.0, -10.0, 0.0, 10.0],
        sb=[10.0, -10 / 3, 0.0, -10 / 3],
        gw=[0.0, -1.5, -1.5, -1.5],
        gb=[0.0, 1.5, 1.5, 1.5],
        a=[6.0, 0.0, 0.0, 1.0],
        b=[0.0, 1.5, -1.5, 0.5],
    ),
}
SPLIT_TARGETS["saw"] = dict(
    SPLIT_TARGETS["gentle"], gw=[0.0, -6.0, -6.0, -6.0], gb=[0.0, -1.5, 2.5, 6.5]
)
JOINT_TARGETS = {
    "fixed_balanced": dict(
        gw=[-13.0, -1.5, 1.5, 13.0], gb=[-4.0, 0.0, 0.0, -4.0],
        a=[-5.0, 1.0, 1.0, -5.0], b=[5.0, 0.0, 0.0, -5.0],
    ),
    "fixed_imbalanced_pair": dict(
        gw=[-6.0, 6.0, 0.0, 0.0], gb=[0.0, 0.0, -7.0, -7.0],
        a=[2.0, 2.0, 0.0, 0.0], b=[-8.0, 8.0, 0.0, 0.0],
    ),
}
gen = torch.Generator().manual_seed(1000 + args.seed)
if args.target in SPLIT_TARGETS or args.target in JOINT_TARGETS:
    TARGET = {
        k: torch.tensor(v).expand(R, E)
        for k, v in {**SPLIT_TARGETS, **JOINT_TARGETS}[args.target].items()
    }
elif args.target == "random_model":
    TARGET = {k: torch.rand(R, E, generator=gen) * 2 - 1 for k in ["gw", "gb", "a", "b"]}
else:  # piecewise_linear
    TARGET = {k: torch.randn(R, 4, generator=gen) for k in ["slopes", "intercepts"]}


def uniform(*shape, bound=1.0):
    """nn.Linear's default initialization for fan-in 1 / ``1 / bound**2``."""
    return ((torch.rand(*shape) * 2 - 1) * bound).requires_grad_()


def linear(w, b, x):
    """``(R, E)`` weights and biases on ``(R, N)`` inputs -> ``(R, N, E)``."""
    return w[:, None] * x[..., None] + b[:, None]


def combine(h, f, idx):
    """Softmax over the gating scores ``h`` of the experts ``idx`` ``(..., k)`` times
    their outputs ``f``."""
    return (torch.softmax(h.gather(-1, idx), -1) * f.gather(-1, idx)).sum(-1)


def target(x):
    t = TARGET
    if args.target == "piecewise_linear":
        piece = ((x + 1) / 0.5).floor().clamp(0, 3).long()
        return t["slopes"].gather(-1, piece) * x + t["intercepts"].gather(-1, piece)
    h = linear(t["gw"], t["gb"], x)
    f = linear(t["a"], t["b"], x)
    scores = linear(t["sw"], t["sb"], x) if "sw" in t else h
    return combine(h, f, scores.topk(K, -1).indices)


def router(kind):
    """A linear router, or an MLP with one hidden layer of 16 units, like the repo's
    with ``num_layers=2, hidden_dim=16``. Returns its parameters and function."""
    if kind == "linear":
        w, c = uniform(R, E), uniform(R, E)
        return [w, c], lambda x: linear(w, c, x)
    H = 16
    w1, b1 = uniform(R, H), uniform(R, H)
    w2, b2 = uniform(R, H, E, bound=H**-0.5), uniform(R, E, bound=H**-0.5)

    def mlp(x):
        hidden = torch.relu(w1[:, None] * x[..., None] + b1[:, None])
        return torch.einsum("rnh,rhe->rne", hidden, w2) + b2[:, None]

    return [w1, b1, w2, b2], mlp


# Parameters, created like the repo's: experts, the gating head (or joint router),
# and the selector.
a, b = uniform(R, E), uniform(R, E)
scorer_params, scorer = router(args.scorer)
params = [a, b, *scorer_params]
sel_params, selector = router(args.selector) if args.routing == "split" else ([], None)


optimizer = torch.optim.Adam(params + sel_params, lr=1e-2)
PAIRS = torch.tensor(list(itertools.combinations(range(E), K)))


def candidates(sel):
    """The selection first, then its swaps of a selected for an unselected expert
    (all, or one at random), or every pair, ``(R, N, C, K)``, and for each swap the
    expert it removes and the one it adds, ``(R, N, C - 1)`` each."""
    if args.candidates == "all":
        pairs = PAIRS.expand(*sel.shape[:2], -1, -1)
        return torch.cat([sel[..., None, :], pairs], -2), None, None
    is_sel = torch.zeros(*sel.shape[:2], E, dtype=torch.long).scatter(-1, sel, 1)
    unsel = (torch.arange(E) + E * is_sel).argsort(-1)[..., : E - K]
    cands, outs, ins = [sel], [], []
    if args.candidates == "swaps":
        slots = list(itertools.product(range(K), range(E - K)))
    else:
        slots = [(torch.randint(K, (*sel.shape[:2], 1)), torch.randint(E - K, (*sel.shape[:2], 1)))]
    for i, j in slots:
        i = torch.full((*sel.shape[:2], 1), i) if isinstance(i, int) else i
        j = torch.full((*sel.shape[:2], 1), j) if isinstance(j, int) else j
        cands.append(sel.scatter(-1, i, unsel.gather(-1, j)))
        outs.append(sel.gather(-1, i))
        ins.append(unsel.gather(-1, j))
    return torch.stack(cands, -2), torch.cat(outs, -1), torch.cat(ins, -1)


def gather_candidates(v, cands):
    return v[..., None, :].expand(*cands.shape[:-1], E).gather(-1, cands)


@torch.no_grad()
def evaluate():
    """MSE on a grid and the target's variance there, per seed."""
    x = torch.linspace(-1, 1, 2001).expand(R, -1)
    f, h = linear(a, b, x), scorer(x)
    sel = (h if args.routing == "joint" else selector(x)).topk(K, -1).indices
    y = target(x)
    return (combine(h, f, sel) - y).pow(2).mean(-1), y.var(-1)


stats = {"keep": []}
start = time.time()
for step in range(args.steps):
    x = torch.rand(R, B) * 2 - 1
    t = target(x)
    f, h = linear(a, b, x), scorer(x)
    sel_loss = 0.0
    if args.routing == "joint" and not args.joint_swap_loss:
        y = combine(h, f, h.topk(K, -1).indices)
    else:
        # The joint router's scores serve as its own selection scores.
        g = h if args.routing == "joint" else selector(x)
        sel = g.detach().topk(K, -1).indices
        cands, outs, ins = candidates(sel)
        with torch.no_grad():
            yc = (
                torch.softmax(gather_candidates(h, cands), -1)
                * gather_candidates(f, cands)
            ).sum(-1)
            lc = (yc - t[..., None]).pow(2)
            best = lc.argmin(-1)
        best_experts = cands.gather(-2, best[..., None, None].expand(-1, -1, 1, K))[
            ..., 0, :
        ]
        keep = (best == 0)[..., None]
        stats["keep"].append(keep.float().mean(1)[:, 0])
        if args.train_on == "best":
            y = combine(h, f, best_experts)
        else:
            h_used = h if args.gate == "all" else torch.where(keep, h, h.detach())
            f_used = f if args.experts == "all" else torch.where(keep, f, f.detach())
            y = combine(h_used, f_used, sel)
        if args.sel_loss == "hinge":
            others = torch.ones_like(g).scatter(-1, best_experts, 0.0)
            gaps = 1 - (g.gather(-1, best_experts)[..., None] - g[..., None, :])
            sel_loss = (gaps.relu() * others[..., None, :]).sum((-1, -2)).mean(1).sum()
        elif args.sel_loss == "ce":
            dist = torch.zeros_like(g).scatter(-1, best_experts, 1 / K)
            sel_loss = -(dist * torch.log_softmax(g, -1)).sum(-1).mean(1).sum()
        else:
            swap_wins = lc[..., 1:] < lc[..., :1]
            winner = torch.where(swap_wins, ins, outs)
            loser = torch.where(swap_wins, outs, ins)
            gaps = 1 - (g.gather(-1, winner) - g.gather(-1, loser))
            sel_loss = gaps.relu().sum(-1).mean(1).sum()
    loss = (y - t).pow(2).mean(1).sum()
    optimizer.zero_grad()
    (loss + sel_loss).backward()
    optimizer.step()

mse, var = evaluate()
rel = mse / var
summary = {
    "rel_median": rel.median().item(),
    "fit<1%var": (rel < 0.01).float().mean().item(),
    "name": args.name,
    "args": vars(args),
    "median": mse.median().item(),
    "q25": mse.quantile(0.25).item(),
    "q75": mse.quantile(0.75).item(),
    "min": mse.min().item(),
    "solved<0.01": (mse < 0.01).float().mean().item(),
    "below<0.03": (mse < 0.03).float().mean().item(),
    "exact<0.001": (mse < 0.001).float().mean().item(),
    "mse": [round(v, 5) for v in mse.tolist()],
    "minutes": (time.time() - start) / 60,
}
if stats["keep"]:
    keep = torch.stack(stats["keep"])  # (steps, R)
    summary["final_keep"] = keep[-500:].mean().item()
print(
    f"{args.name}: median {summary['median']:.4f} (q25 {summary['q25']:.4f}, "
    f"q75 {summary['q75']:.4f}) min {summary['min']:.4f} "
    f"<0.001 {summary['exact<0.001']:.2f} <0.01 {summary['solved<0.01']:.2f} "
    f"<0.03 {summary['below<0.03']:.2f} | rel median {summary['rel_median']:.4f} "
    f"fit<1%var {summary['fit<1%var']:.2f} "
    f"[{summary['minutes']:.1f} min]",
    flush=True,
)
with open("results.jsonl", "a") as fh:
    fh.write(json.dumps(summary) + "\n")
if args.save:
    torch.save(
        {"params": [v.detach() for v in params + sel_params], "args": vars(args)},
        f"proto_{args.name}.pt",
    )
