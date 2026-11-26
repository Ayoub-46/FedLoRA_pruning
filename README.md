# FedLoRA pruning framework

A compact, source-only snapshot of the federated LoRA framework. It includes the
client/server training loop, aggregation, data and model adapters, attack and
defense implementations, and clean-data pruning methods. Research outputs,
checkpoints, datasets, and cluster job scripts are intentionally omitted.

## Layout

| Path | Contents |
| --- | --- |
| `src/fedlora_attacks/fl/` | Client training, server rounds, aggregation, and checkpoints |
| `src/fedlora_attacks/attacks/` | Text and image backdoor attacks and attack hooks |
| `src/fedlora_attacks/defenses/` | Server-side defenses that score or reject client updates |
| `src/fedlora_attacks/analysis/` | Channel masks and pruning analyses, including Fine-Pruning, ANP, IMS, and PURE |
| `configs/` | Hydra component and experiment configuration |
| `experiments/` | A paired smoke run and checkpoint-based pruning drivers |
| `tests/` | Focused runtime, attack, defense, and pruning checks |

The pruning methods in `analysis/` are **post-training checkpoint defenses**.
They do not currently appear as selectable `defense=` values in the federated
server; those configs select update-level defenses. The pruning implementations
adapt published methods to LoRA transformer checkpoints, rather than reproduce
the papers' original architectures.

## Quickstart

Use Python 3.10–3.12. The pinned PyTorch and torchvision packages must come
from compatible builds; see `pyproject.toml` for versions.

```bash
pip install -e '.[dev]'
fedlora-run experiment=quickstart
python experiments/paired_backdoor.py
```

The default quickstart uses a small synthetic text task and runs on CPU. It
writes artifacts under `outputs/`, which Git ignores. Other model and data
configs may download pretrained models or datasets.

The runtime composes `configs/config.yaml`, builds the selected data, model,
attack, defense and aggregation in `runner.py`, then runs training through
`fl/client.py` and `fl/server.py`. To select an update-level defense or attack:

```bash
fedlora-run experiment=quickstart defense=norm_bound attack=neurotoxin
```

## Pruning checkpoints

`experiments/stage1_pruning_baselines.py` runs Fine-Pruning, ANP, and IMS on a
saved attacked checkpoint. `experiments/stage1_pure_baseline.py` runs PURE on an
AG News BERT checkpoint. These drivers use clean fitting and selection data;
the held-out test phase evaluates a frozen selection. They require a compatible
checkpoint and dataset, so the synthetic quickstart alone is not a full pruning
study. Run either script with `--help` for its arguments.

The mask primitives live in `analysis/channel_masks.py`; the fitting and
selection populations are defined in `analysis/mask_data.py`. Use the selected
model and dataset configs with the checkpoint's saved run context.

## Tests

```bash
pytest -q
```
