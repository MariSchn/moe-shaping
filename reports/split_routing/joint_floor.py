"""Best joint-routing fit to the split_background target when the router's slopes are
capped at <cap>, over 2 x 512 restarts. Usage: joint_floor.py <num_experts> <cap or inf>"""

import math
import sys

import torch

torch.set_num_threads(1)
torch.manual_seed(0)
X = torch.linspace(-1, 1, 401)


def moe(x, sel_w, sel_c, gate_w, gate_c, a, b, k=2):
    """Batched over models: parameters (R, E), x (N,). Linear router(s) and experts."""
    g = sel_w[:, None] * x[None, :, None] + sel_c[:, None]
    h = gate_w[:, None] * x[None, :, None] + gate_c[:, None]
    f = a[:, None] * x[None, :, None] + b[:, None]
    idx = g.topk(k, dim=-1).indices
    return (torch.softmax(h.gather(-1, idx), -1) * f.gather(-1, idx)).sum(-1)


# configs/target/split_background.yaml, with the selector scaled down 10x (only its
# ranking matters), so every router slope of the split solution is at most 1.5.
target = dict(
    sel_w=torch.tensor([[0.0, -1.0, 0.0, 1.0]]),
    sel_c=torch.tensor([[1.0, -1 / 3, 0.0, -1 / 3]]),
    gate_w=torch.tensor([[0.0, -1.5, -1.5, -1.5]]),
    gate_c=torch.tensor([[0.0, 1.5, 1.5, 1.5]]),
    a=torch.tensor([[6.0, 0.0, 0.0, 1.0]]),
    b=torch.tensor([[0.0, 1.5, -1.5, 0.5]]),
)
Y = moe(X, **target)[0]

if __name__ == "__main__":
    E, cap = int(sys.argv[1]), float(sys.argv[2])
    R, steps, best = 512, 4000, math.inf
    for scale in [0.5, 4.0]:
        p = {
            k: torch.randn(R, E) * (scale if k[0] == "r" else 2.0)
            for k in ["rw", "rc", "a", "b"]
        }
        p["rw"].clamp_(-cap, cap)
        for v in p.values():
            v.requires_grad_()
        opt = torch.optim.Adam(p.values(), lr=3e-2)
        for _ in range(steps):
            pred = moe(X, p["rw"], p["rc"], p["rw"], p["rc"], p["a"], p["b"])
            loss = (pred - Y).pow(2).mean(1)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            with torch.no_grad():
                p["rw"].clamp_(-cap, cap)
        with torch.no_grad():
            pred = moe(X, p["rw"], p["rc"], p["rw"], p["rc"], p["a"], p["b"])
            loss = (pred - Y).pow(2).mean(1)
        i = loss.argmin()
        if loss[i] < best:
            best = loss[i].item()
            torch.save(
                {k: v[i].detach() for k, v in p.items()}, f"joint_fit_E{E}_cap{cap}.pt"
            )
        print(
            f"scale {scale}: best {loss[i]:.5f} max|slope| {p['rw'][i].abs().max():.1f}",
            flush=True,
        )
    print(f"RESULT E={E} cap={cap} mse={best:.5f}")
