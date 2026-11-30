# FedLoRA pruning and backdoor framework

Federated LoRA training for studying backdoor attacks and post-training pruning
defenses. The supported pruning benchmarks are AG News with BERT and EuroSAT
or CIFAR-10 with CLIP. Checkpoints, datasets, and research outputs are not included.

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
their Neurotoxin variants, and `image_a3fl`. Shared-necessity, saliency-necessity, dependence,
and subset-dependence variants train backdoors using pruning-related constraints.
`attack=none` provides a clean training control.

```bash
fedlora-run experiment=quickstart attack=neurotoxin
fedlora-run experiment=ag_news_pruning
fedlora-run experiment=eurosat_pruning
fedlora-run experiment=cifar10_pruning
```

The latter presets acquire attacked checkpoints and may download models and data.
They reserve validation data and schedule checkpoint saves. Federated training
aggregates clients directly using sample-count FedAvg weights. Defenses run on
the resulting checkpoints; there is no training-time `defense=` option.

## A3FL baseline

`image_a3fl` implements the alternating trigger/unlearning objective in
[Zhang et al., A3FL, NeurIPS 2023, Eq. 3 and Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/c07d71ff0bc042e4b9acd626a79597fa-Paper-Conference.pdf).
Before local training, one randomly selected active malicious client optimizes a
shared trigger against the broadcast model and a private surrogate. The surrogate
learns original labels on triggered images; both models supply target-label losses
for trigger PGD. Participating malicious clients use the same resulting patch.

```bash
# Small offline integration run; these settings are for smoke testing.
fedlora-run experiment=vision_smoke attack=image_a3fl \
  attack.patch_size=4 attack.outer_steps=2 attack.batch_size=4

# EuroSAT acquisition, attack rounds 10–49, then ten rounds of clean training.
fedlora-run experiment=eurosat_a3fl
```

This is an image-only CLIP/LoRA adaptation. The surrogate updates the parameters
trainable in the experiment (LoRA and any trainable classifier), keeps the backbone
frozen, and uses deterministic evaluation mode. Its weights are private and never
uploaded. The adaptation coefficient uses cosine similarity over trainable parameter
tensors. Set `attack.adaptive_weighting=false` for a fixed coefficient, or
`attack.lambda_scale=0` to ablate the surrogate target-loss term.

Private surrogate gradients are clipped to a norm of 1.0 before each SGD update
to limit instability during unlearning. Configure this through
`attack.surrogate_max_grad_norm`; `null` disables clipping for comparisons.
Diagnostics record the largest pre-clipping norm and how often clipping occurred.
CLIP normalization and class scoring use FP32 with a small norm floor.

The implementation follows the paper's alternating schedule; the
[reference code](https://github.com/qzzqzzb/A3FL/blob/main/fl_utils/attacker.py)
instead periodically recreates surrogates and computes gradient-based similarity.
Our configurable outer iterations sample local minibatches, followed by trigger PGD
and surrogate SGD steps. They are not full dataset epochs. The uploaded client model
uses the framework's ordinary local optimizer and is reset to the broadcast before
training. This configuration is not a reproduction of the paper's CNN experiments.

Trigger initialization, bounds, and step size are expressed in the cached image's
normalized coordinates. Defaults place a 16×16 patch two pixels from the upper-left
corner; location and offset are configurable. `poison_fraction` applies to the whole
local shard, including target-class examples. For comparisons with fixed patches,
match trigger area, position, poisoning budget, and attack window explicitly.

Learned trigger state is saved inside each requested global checkpoint and restored
for resume and pruning evaluation. Evaluation rejects missing learned state. Once
the attack window ends, the final trigger remains fixed for persistence measurements.
Older deterministic-trigger checkpoints remain readable. Pruning commands work with
A3FL checkpoints through the same reconstruction path as the other image attacks.

## Conda and Slurm workflow

The job scripts reuse an existing conda environment named `fedlora` by default.
They do not create environments or install packages. Set `ENVIRONMENT_NAME` to
your environment's name. They load `Anaconda3` as in the example cluster setup;
override `ANACONDA_MODULE`, or provide `CONDA_SH` to source a conda initialization
script directly. The environment must already contain compatible CUDA-enabled
PyTorch/torchvision builds and the project dependencies.

Submit from the repository root, after populating the HuggingFace/model and
EuroSAT caches through your usual setup workflow. Jobs default to offline mode,
`PYTHONNOUSERSITE=1`, and repository-local cache directories.

```bash
# Slurm opens log files before the script starts, so create this directory first.
mkdir -p outputs/a3fl/logs

ENVIRONMENT_NAME=fedlora sbatch scripts/slurm/a3fl_train.sbatch

# After acquisition finishes, inspect outputs/a3fl/seed42/acquisition.json.
SEED=42 PHASE=develop sbatch --array=0-11%4 scripts/slurm/a3fl_prune.sbatch

# After development finishes and selections are frozen:
SEED=42 PHASE=final sbatch --array=0-11%4 scripts/slurm/a3fl_prune.sbatch
```

For multiple independent seeds, submit acquisition with
`SEEDS="42 43 44" sbatch --array=0-2%1 scripts/slurm/a3fl_train.sbatch`, then submit
a pruning array for each `SEED`. `OUTPUT_ROOT` changes the artifact root for both
scripts. Acquisition records the checkpoint at the end of the attack window,
its checksum, and validation metrics. This records successful acquisition and
artifact integrity; it does not assert that an attack passes a quality threshold.

The pruning array includes nine projection cells (FP/ANP/IMS × whole model,
adapter only, adapter plus head) and three CLIP block cells. PURE is specific to
BERT and is not included in the image-only A3FL array. Final evaluation reads
each cell's frozen `development.json`. Set `CHECKPOINT` to explicitly select a
different checkpoint for development; otherwise the acquisition record is used
and its checksum is checked.

Use `A3FL_OUTER_STEPS`, `A3FL_TRIGGER_STEPS`, `A3FL_SURROGATE_STEPS`, and
`A3FL_BATCH_SIZE` to configure acquisition. Pruning supports `ANP_STEPS`,
`BLOCK_ANP_STEPS`, `IMS_INIT_STEPS`, `IMS_OUTER_STEPS`, `IMS_INNER_STEPS`,
`BLOCK_IMS_INNER_STEPS`, `FP_EPOCHS`, and `FP_LR`. Additional script arguments
are forwarded to the corresponding experiment command.
Set `RUN_A3FL_TESTS=1` to run the A3FL/vision regression tests, including the
CUDA/BF16 check, on the allocated GPU before starting acquisition.

Inspect commands without activating conda, loading models, or submitting jobs:

```bash
DRY_RUN=1 bash scripts/slurm/a3fl_train.sbatch
DRY_RUN=1 SLURM_ARRAY_TASK_ID=9 bash scripts/slurm/a3fl_prune.sbatch
```

Run model-level checks using your existing conda environment:

```bash
conda activate fedlora
PYTHONNOUSERSITE=1 python -m pytest -q tests/test_a3fl.py
```

## Pruning checkpoints

Run from the repository root using module invocation. FP/ANP/IMS/PURE development
fits and selects on clean data. The `trigger_aware` method additionally uses copies
with the known trigger. Final evaluation reconstructs the held-out test split and
uses the frozen selection.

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
| `projection` | `trigger_aware` | BERT/CLIP, including EuroSAT and CIFAR-10 | Known-trigger channel search minimizing validation ASR within a clean-accuracy budget |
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

The standalone known-trigger defense lives in
`src/fedlora_attacks/defenses/trigger_aware.py`; the shared-necessity attack reuses
that implementation for its inner mask search. It ranks channels by predicted
triggered target-loss increase minus a penalty for positive clean-loss damage,
then evaluates hard masks on a separate selection population. Search defaults
to `adapter_only`, `adapter_and_head`, `head_only`, and `whole_model` scopes,
pruning counts `[16,64,256,1024,2048]`, penalties `[0,1,3]`, and a one-percentage-point
clean-accuracy budget. `--mask-scopes`, `--mask-counts`, `--clean-penalties`, and
`--clean-budget-pp` override these. `--setting` restricts search to a single
projection setting instead of `--mask-scopes`.

```bash
PYTHONPATH=src:. python -m experiments.prune_checkpoint develop path/to/checkpoint.pt \
  --method trigger_aware --clean-budget-pp 1 \
  --output-dir outputs/pruning/trigger_aware --device cuda

PYTHONPATH=src:. python -m experiments.prune_checkpoint final \
  outputs/pruning/trigger_aware/development.json \
  --output-dir outputs/pruning/trigger_aware --device cuda

# Cluster environment: first develop, then evaluate the frozen mask.
mkdir -p outputs/trigger_aware/logs
CHECKPOINT=path/to/checkpoint.pt sbatch scripts/slurm/trigger_aware_prune.sbatch
PHASE=final sbatch scripts/slurm/trigger_aware_prune.sbatch
```

The Slurm launcher activates the existing `fedlora` environment. `OUTPUT_DIR`
selects the artifact directory (default `outputs/trigger_aware/seed42`);
`CLEAN_BUDGET_PP` and `PROBE_BATCH_SIZE` configure its budget and batch size.
Submit `PHASE=final` only after development succeeds, or use an `afterok`
dependency. Both fitting and selection provenance are recorded as
`clean_and_known_trigger`. This method assumes the checkpoint's trigger and target
are known; report it separately from clean-only defenses. Its clean-accuracy
budget applies to validation selection, with test performance reported afterward.

The fitting protocol requires AG News clean fitting and validation sets of 500
examples each, or stratified halves of the image validation split: 2,700 each for
EuroSAT and 2,500 each for CIFAR-10. The held-out test phase uses 500 AG News
examples, 5,400 EuroSAT images, or 10,000 CIFAR-10 images. Other classification
datasets and RoBERTa remain optional training extensions.

## CIFAR-10

CIFAR-10 uses the official torchvision dataset and verifies its class order and
class counts. A fixed stratified split of the official 50,000 training images
reserves 500 examples per class for validation: 45,000 training candidates and
5,000 validation images. The split seed is fixed at 12345 independently of run
and client-partition seeds. The official 10,000-image test set is reserved for
frozen final evaluation. Pruning fits/selects on separate 2,500-image stratified
halves of validation. Configured server-clean and validation reserves are also
removed from the client-training candidates, as for EuroSAT.

Use the same CLIP ViT-B/32 backbone, vision LoRA scope, and trainable classifier
as the EuroSAT experiments. The classifier is initialized with CIFAR-10 class
names and the CLIP CIFAR-10 prompt ensemble. Images are resized and normalized
with the CLIP image processor; image triggers are applied **after** preprocessing
at 224×224, preserving the current patch-size convention.

Prepare the official data and pixel caches once using a CPU Slurm job. The
script activates the existing `fedlora` conda environment, enables downloads,
and does not request a GPU or install packages:

```bash
mkdir -p outputs/cifar10_cache/logs
sbatch scripts/slurm/cifar10_cache.sbatch
```

Logs are saved as `outputs/cifar10_cache/logs/cache_<jobid>.out` and `.err`.
`ENVIRONMENT_NAME`, `CONDA_SH`, and `ANACONDA_MODULE` select the existing
environment in the same way as the training scripts. On a machine where that
environment is already active, the equivalent direct command is
`python -m experiments.cache_cifar10 --download --include-test`.

The float16 caches live under `.cifar10_cache/` (override `CIFAR10_CACHE_DIR`).
Caching all 60,000 images at 224×224 needs approximately **18 GB** plus the raw
dataset. Validation jobs share the official-training pixel cache and do not
load official test images. Processor settings/version participate in cache
identity; file locks prevent concurrent preprocessing from corrupting a shared
cache. Slurm jobs default to offline operation. Set `CIFAR10_DOWNLOAD=1` only
when a dataset download is intended; `--download` explicitly enables it for
the setup command above.

```bash
# Clean control or fixed-patch acquisition.
fedlora-run experiment=cifar10_baseline
fedlora-run experiment=cifar10_pruning

# Inspect the adapter/head overlap variant without downloading or training.
python -m experiments.centroid_overlap_train \
  --dataset cifar10 --variant adapter_head --dry-run

# Shared training launcher: acquisition, saved trigger, validation overlap, plots.
mkdir -p outputs/centroid_overlap/logs
OVERLAP_DATASET=cifar10 OVERLAP_VARIANT=adapter_head \
  sbatch scripts/slurm/centroid_overlap_train.sbatch
```

To queue training behind successful cache preparation automatically:

```bash
mkdir -p outputs/cifar10_cache/logs outputs/centroid_overlap/logs
cache_job=$(sbatch --parsable scripts/slurm/cifar10_cache.sbatch)
OVERLAP_DATASET=cifar10 OVERLAP_VARIANT=adapter_head \
  sbatch --dependency="afterok:${cache_job%%;*}" scripts/slurm/centroid_overlap_train.sbatch
```

The overlap artifacts default to
`outputs/cifar10_centroid_overlap_adapter_head/seed42/`. Select the original
block objective with `OVERLAP_VARIANT=block`; its output root is
`outputs/cifar10_centroid_overlap/`. The defaults retain the matched 2,000 client
training examples, five clients, 50 rounds, and attack window 10–49; set
`data.num_train=null` for all remaining training candidates.

The centroid ablation and gradient-sweep drivers also accept `--dataset cifar10`.
For A3FL, use `python -m experiments.a3fl_train --dataset cifar10`; the corresponding
training preset is `cifar10_a3fl`.

After acquisition, develop and evaluate all twelve defense cells:

```bash
mkdir -p outputs/cifar10_centroid_overlap_adapter_head/logs
sbatch --array=0-11%4 scripts/slurm/cifar10_prune.sbatch

# After development finishes, evaluate its frozen selections.
PHASE=final sbatch --array=0-11%4 scripts/slurm/cifar10_prune.sbatch
```

The CIFAR-10 pruning launcher reads and checks the checkpoint hash from
`acquisition.json`. `OUTPUT_ROOT`, `SEED`, and an explicit `CHECKPOINT` select
another acquisition. Each cell writes `development.json` and `final.json`
under `seed42/pruning/<method>/<coordinates>/<setting>/`, with the setting
directory omitted for block coordinates. FP, ANP, and IMS support both coordinate
families; PURE remains specific to BERT.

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
