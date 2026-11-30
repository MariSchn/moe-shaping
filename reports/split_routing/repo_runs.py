"""My run script for the repo-trained numbers in LOG.md: trains with src/training.py on a
Hydra config and prints each seed's MSE on a grid (or 4096 fixed random inputs for input_dim > 1).

Usage: repo_runs.py <router> <target> <seeds> [hydra overrides...]. Env: SEED0 first seed,
TAG name of the saved models, SRC another src/ copy (for scratch variants), RECORD=1 keep the
logged swap metrics, NOISY/ORACLE/GATE_BIAS=1 for the start-near-target and bias-only-gating tests."""
# usage: eval_runs.py <router> <target> <seeds> [overrides...]
import sys, torch
import os
sys.path.insert(0, os.environ.get("SRC", "/home/user/moe-shaping/src"))
torch.set_num_threads(1)
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from training import train
from utils import set_seed
router, target_name, seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])
with initialize_config_dir("/home/user/moe-shaping/configs", version_base="1.3"):
    cfg = compose("config", [f"router={router}", f"target={target_name}", "wandb.enabled=false", "logging.frame_every=1000000", *sys.argv[4:]])
import training
records = {}
if os.environ.get("RECORD"):  # record the logged metrics instead of sending them to wandb
    cfg.wandb.enabled = True
res = []
for seed in range(int(os.environ.get("SEED0", 0)), int(os.environ.get("SEED0", 0)) + seeds):
    set_seed(seed)
    target = instantiate(cfg.target, device=torch.device("cpu"))
    model = instantiate(cfg.model)
    if os.environ.get("NOISY"):  # start at the target, experts and scorer perturbed
        state = target.model.state_dict()
        model.load_state_dict({k: v + (0 if "selector" in k else 0.3 * torch.randn_like(v)) for k, v in state.items()})
    if os.environ.get("ORACLE"):  # start at the target
        model.load_state_dict(target.model.state_dict())
    if os.environ.get("GATE_BIAS"):  # gating head reduced to its bias
        w = model.layers[0].router.scorer[0].weight
        w.data.zero_(); w.requires_grad_(False)
    opt = instantiate(cfg.optimizer)([p for p in model.parameters() if p.requires_grad])
    import io, contextlib
    log = records.setdefault(seed, [])
    training.wandb.log = lambda m, log=log: log.append({k: v for k, v in m.items() if "swap" in k or k == "loss"})
    with contextlib.redirect_stderr(io.StringIO()):
        train(model, target, opt, cfg)
    if model.input_dim == 1:
        x = torch.linspace(-1, 1, 2001)[:, None]
    else:  # fixed random inputs
        x = torch.rand(4096, model.input_dim, generator=torch.Generator().manual_seed(123)) * 2 - 1
    with torch.no_grad():
        pred, outs = model(x)
        y = target(x)
        mse = (pred - y).pow(2).mean().item()
        rel = mse / y.var().item()
        used = [len(o.selected_experts.unique()) for o in outs]
    res.append(mse); print(f"seed {seed} mse {mse:.5f} rel {rel:.5f} experts_used {used}", flush=True)
    torch.save(model.state_dict(), f"model_{router}_{target_name}_{os.environ.get('TAG', '')}_{seed}.pt")
torch.save(records, f"records_{os.environ.get('TAG', '')}_{os.environ.get('SEED0', 0)}.pt")
res = torch.tensor(res)
print(f"{router} {target_name}: min {res.min():.5f} median {res.median():.5f}")
