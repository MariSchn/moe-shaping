# `lm/` — LM-scale MoE training

This directory scales the MoE training from the
toy `src/` experiments up to a real (small) Mixture-of-Experts **language model**,
trained on the [CSCS Alps](https://docs.cscs.ch/) cluster (GH200 nodes) on top of
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM).

It is adapted from the [`swiss-ai/lsaie-ss26-gipfelsturm`](https://github.com/swiss-ai/lsaie-ss26-gipfelsturm)
training harness: a thin SLURM launcher around Megatron-LM. The launcher uses
Megatron's native MoE with a small model preset.

## Setup

**1. Configure your paths:**

```bash
cp config.sh.example config.sh
# Edit: SBATCH_ACCOUNT, WANDB_API_KEY (optional)
```

`config.sh` is git-ignored; the example is committed as a template. `WORKDIR` is
auto-derived from the launcher's location, so you only set it to run Megatron
from a different checkout (e.g. a scratch copy).

**2. Initialize the Megatron-LM submodule** (pinned to `core_v0.20.1`):

```bash
git submodule update --init lm/Megatron-LM   # run from the repo root
```

**3. Set up the EDF container environment** (copy `alps3.toml` to `~/.edf/`):

```bash
mkdir -p ~/.edf
sed "s|workdir = .*|workdir = \"$HOME\"|" alps3.toml > ~/.edf/alps3.toml
```

## Running

```bash
./launch.sh [steps] [nodes]          # default: 1000 steps, 1 node (4 GH200)
```

The launcher generates a self-contained SLURM script in `logs/` and submits it.
Environment variables can override the model dimensions in `launch.sh`.

```bash
./launch.sh 50                                # quick smoke run
NUM_EXPERTS=16 HIDDEN=768 NUM_LAYERS=12 ./launch.sh 2000
```

The default uses 32 layers, hidden size 4096, 16 experts of width 448, top-2
routing, with full causal attention over the configured sequence length
(4096 tokens by default). See the [Phi-tiny-MoE-instruct config](https://huggingface.co/microsoft/Phi-tiny-MoE-instruct/blob/main/config.json).

## Container image

**alps3** extended image (NGC PyTorch 26.01-py3): includes a patched NCCL,
libfabric, OpenMPI, nvshmem. A working EDF env is in `alps3.toml`.

## Dataset

[Nemotron-ClimbMix](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix)
`climbmix_small` subset, pre-tokenized with the GPT-2 BPE tokenizer
(`data/gpt2-vocab.json`, `data/gpt2-merges.txt`). Already converted to Megatron's
binary format on capstor:

```
/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small_megatron/climbmix_small.{bin,idx}
```

To re-download / re-convert, see `data/download_climbmix.sh` and
`data/convert_data.sbatch`.

> Checkpointing is currently disabled due to a [known SIGSEGV bug](https://github.com/NVIDIA/Megatron-LM/issues/1861)
> on GH200/ARM64; rely on in-run eval (`--eval-interval`) rather than resume.

## Megatron-LM patches

Megatron-LM is a git submodule pinned to a release. Local modifications live as
patch files in `patches/`. Before each run, `launch.sh` resets the Megatron
checkout and applies the patches one at a time in filename order. Keep each
patch isolated to one concern, with a comment header documenting intent and how
to relocate the code if line numbers shift on a future Megatron version.

Verify a patch applies cleanly:

```bash
cd Megatron-LM && git apply --check ../patches/0001-logging.patch
```

### Current patches

| Patch | Description |
|-------|-------------|
| `0001-logging.patch` | Logs tokens/sec/GPU and the toy's metrics: `loss`, per-layer expert load, parameter count |
| `0002-discounted-ucb-routing.patch` | Adds a Discounted UCB bonus for top-k expert selection |

## Dependencies

- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) `core_v0.20.1` (git submodule)
