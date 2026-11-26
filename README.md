# FedLoRA pruning and backdoor framework

Federated LoRA training for studying backdoor attacks and post-training pruning
defenses. The supported pruning benchmarks are AG News with BERT and EuroSAT
with CLIP. Checkpoints, datasets, and research outputs are not included.

## Layout

| Path | Contents |
| --- | --- |
| `src/fedlora_attacks/attacks/` | Text/image backdoor baselines and pruning-aware attacks |
| `src/fedlora_attacks/defenses/` | Fine-Pruning, ANP, IMS, PURE, and reversible masking helpers |
| `src/fedlora_attacks/fl/` | Federated training, aggregation, and checkpoints |
| `src/fedlora_attacks/analysis/` | Clean fitting/selection populations and optional backdoor analyses |
| `src/fedlora_attacks/probes/` | Optional geometry diagnostics |
| `experiments/prune_checkpoint.py` | Unified pruning development and final-evaluation command |
| `experiments/checkpoint_common.py` | Shared checkpoint reconstruction |
| `configs/` | Training, attack, model, and data settings |
| `tests/` | Classification, backdoor, aggregation, and pruning checks |
| `archive/geometry_studies/` | Historical connectivity/WP1 snapshots, excluded from the installed package |

## Training

Use Python 3.10–3.12. Install PyTorch and torchvision from compatible builds;
the versions are pinned in `pyproject.toml`.

```bash
pip install -e '.[dev]'
fedlora-run experiment=quickstart
python -m experiments.paired_backdoor
```

The quickstart uses synthetic text classification data and a small CPU model.
`experiment=vision_smoke` exercises the image training path without downloading a
model. These are smoke tests; pruning development requires a compatible saved
checkpoint and separate clean fitting/selection data.

The backdoor baselines are `x4_backdoor` (text trigger), `image_patch_backdoor`,
and their Neurotoxin variants. Shared-necessity, saliency-necessity, dependence,
and subset-dependence variants train backdoors using pruning-related constraints.
`attack=none` provides a clean training control.

```bash
fedlora-run experiment=quickstart attack=neurotoxin
fedlora-run experiment=ag_news_pruning
fedlora-run experiment=eurosat_pruning
```

The latter presets acquire attacked checkpoints and may download models and data.
They reserve validation data and schedule checkpoint saves. Federated training
aggregates clients directly using sample-count FedAvg weights. Defenses run on
the resulting checkpoints; there is no training-time `defense=` option.

## Pruning checkpoints

Run from the repository root using module invocation. Development fits and selects
on clean data; final evaluation reconstructs the held-out test split and uses the
frozen selection.

```bash
python -m experiments.prune_checkpoint develop path/to/checkpoint.pt \
  --method fp --coordinates projection --setting whole_model \
  --output-dir outputs/pruning/fp --device cuda

python -m experiments.prune_checkpoint final outputs/pruning/fp/development.json \
  --output-dir outputs/pruning/fp_test --device cuda
```

| Coordinates | Methods | Supported pruning model | Behavior |
| --- | --- | --- | --- |
| `projection` | `fp`, `anp`, `ims` | BERT/CLIP; IMS uses EuroSAT | Projection-output or adapter gates, selected by clean accuracy-loss budgets |
| `clip_block` | `fp`, `anp`, `ims` | CLIP on EuroSAT | Gates encoder-block output channels, including residuals |
| `bert_head` | `pure` | BERT on AG News | Attention-head pruning followed by attention normalization |

Projection settings are `whole_model`, `adapter_only`, and `adapter_and_head`.
For CLIP blocks, FP and ANP select hard masks by clean accuracy-loss budgets.
IMS retains its native soft mask and reports its resulting utility without a
clean-budget guarantee. The two coordinate families implement different
adaptations and should be labeled separately when comparing results.

```bash
python -m experiments.prune_checkpoint develop path/to/eurosat_checkpoint.pt \
  --method ims --coordinates clip_block --output-dir outputs/pruning/ims_block

python -m experiments.prune_checkpoint develop path/to/ag_news_checkpoint.pt \
  --method pure --output-dir outputs/pruning/pure
```

Use `develop --help` for optimization-step and fine-tuning options. Method-specific
drivers remain available in `stage1_pruning_baselines.py` and
`stage1_pure_baseline.py`. These methods are transformer/LoRA adaptations of the
published methods and implement reversible activation masking rather than model
compression.

The fitting protocol currently requires AG News clean fitting and validation sets
of 500 examples each, or two stratified halves of EuroSAT's 5,400-image validation
split. The held-out test phase uses 500 AG News examples or 5,400 EuroSAT images.
Other classification datasets and RoBERTa remain optional training extensions;
their pruning workflows have not been integrated.

## Optional geometry diagnostics

Defaults disable probes and aggregation-discrepancy measurements. Enable them
explicitly when geometry is part of the experiment:

```bash
fedlora-run experiment=quickstart aggregation_diagnostics=true probes=[spectrum]
```

`fedit_naive` and `exact_deltaw` remain the basic aggregation choices. Optional
canonicalized and consensus-frame strategies load when selected. Geometry probes
also load when requested. Standard pruning development does not require them.

## Migration

Generation, instruction-tuning, and SQL tasks and their configs have been removed.
The empty training-defense registry and `defense=none` config have also been
removed. Reconstruction of classification checkpoints still reads their original
run manifests, including unused historical metadata.

| Previous name | Current name |
| --- | --- |
| `experiments/wp1_common.py` | `experiments/checkpoint_common.py` |
| `experiment=ag_news_wp1` | `experiment=ag_news_pruning` |
| `experiment=eurosat_wp1` | `experiment=eurosat_pruning` |
| `experiment=ag_news_recovery` | `experiment=ag_news_backdoor` |
| `model=clip_vit_b32_wp1` | `model=clip_vit_b32_trainable` |

Obsolete `recovery`, `path_search`, and screening-threshold settings have been
removed from training presets. Historical connectivity and factor-control studies
are preserved under `archive/geometry_studies/`.

## Tests

```bash
python -m pytest
```

The CLI validation checks can also run without the ML dependencies:

```bash
python -m unittest discover -s tests -p test_pruning_cli.py
```
