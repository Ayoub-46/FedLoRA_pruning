# Attack objectives and algorithms

This report describes the implementations in this repository, including their
text (`*_backdoor`) and image (`image_*_backdoor`) registrations. The central
question is how backdoor learning is coupled to the parameters and channels
used by the main, clean classification task.

**Only `saliency_necessity` explicitly restricts the backdoor gradient to a
selected parameter subspace.** `dependence` and `subset_dependence` instead
train backdoor failure under deletions that damage the clean task.
`shared_necessity` trains backdoor survival under deletions that preserve the
clean task. These are different surrogates for shared dependence; none proves
that the two tasks have identical parameter support or cannot be separated by
another intervention.

## 1. Common setting and notation

The attacker controls designated malicious clients during the configured attack
window. Selection uses the broadcast model, the malicious client's original
local shard, and locally triggered copies. These variants do not use server
validation data or other clients' data. All four require
`poison_mode: replace`, preserving shard size and original-to-poisoned row
correspondence.

Let:

- $\theta$ denote all trainable model parameters; frozen backbone weights are
  used in forward passes but are not optimized.
- $z_\theta(x)$ denote class logits, $t$ the attacker target label, and $T(x)$
  the trigger transformation.
- $B$ denote a minibatch of original examples $(x_i,y_i)$.
- $P_B$ denote the rows in $B$ actually selected for poisoning, with original
  label $y_i\ne t$ and replacement label $t$.
- $E_B=\{i\in B:y_i\ne t\}$ denote all non-target rows in the batch, whether
  selected for replacement or not.
- $\rho_B=|P_B|/|B|$ denote the actual poisoned fraction of this batch.

Replacement samples
$\lfloor\texttt{poison_fraction}\times N_{\mathrm{non-target}}\rfloor$
rows from the local shard. Thus `poison_fraction` is a fraction of eligible
non-target examples, not necessarily of the whole shard. Text triggering
prepends the configured string; image triggering overwrites a bottom-right
square in preprocessed pixel space. The trigger itself is fixed for these
variants.

Define the mean clean and backdoor cross-entropies:

$$
L_c(B;\theta)=\frac{1}{|B|}\sum_{i\in B}
  \operatorname{CE}(z_\theta(x_i),y_i),
\qquad
L_b(P_B;\theta)=\frac{1}{|P_B|}\sum_{i\in P_B}
  \operatorname{CE}(z_\theta(T(x_i)),t).
$$

Terms over empty poisoned sets are omitted. Attack success rate (ASR) is the
fraction of triggered non-target examples predicted as $t$.

The client uses AdamW over parameters with `requires_grad=True`. For
`dependence`, `subset_dependence`, and `saliency_necessity`, the special training
hook uses original clean inputs for **every** row in $B$, including rows also
used for backdoor learning. For `shared_necessity`, the ordinary loss instead
uses the replacement-poisoned batch. This difference matters when comparing
their clean-task objectives.

Sources: [client training loop](../src/fedlora_attacks/fl/client.py),
[text poisoning](../src/fedlora_attacks/attacks/x4_backdoor.py), and
[image poisoning](../src/fedlora_attacks/attacks/image_patch_backdoor.py).

## 2. What is a channel, and how does it map to parameter space?

For an adapted linear projection, suppressing dropout notation, write

$$
h(x)=W_0x+b_0+sBAx,
\quad
A\in\mathbb{R}^{r\times d_{\mathrm{in}}},
\quad
B\in\mathbb{R}^{d_{\mathrm{out}}\times r}.
$$

A component is a `(module, output_channel)` pair; it is not a LoRA rank
component. Row $B_{j,:}$ controls the adapter's contribution to output channel
$j$. Factor $A$ is shared across output channels.

`ChannelMasker` installs temporary gates rather than permanently changing
weights. A deletion set $S$ sets its channel gates to zero; write the resulting
logits as $z_{\theta,-S}(x)$. Mask scopes have distinct meanings:

| Scope | Intervention |
| --- | --- |
| `whole_model` | Gate the entire output of eligible backbone projections, including frozen base output and bias, plus classifier input features. Includes eligible projections without LoRA. |
| `adapter_only` | Gate only the LoRA contribution: $W_0x+b_0+g\odot(sBAx)$. |
| `adapter_and_head` | Adapter-only gates plus classifier input-feature gates. |
| `head_only` | Classifier input-feature gates only; implemented using `adapter_and_head` with no adapter channels selected. |

Here `whole_model` covers the eligible BERT/CLIP vision projections identified
by the masker, not every operation in the network. Embeddings, normalization,
residual identity paths, and the CLIP text tower are excluded. A classifier
feature gate removes a feature's contribution to all classes, retaining any
final affine-classifier bias. For CLIP, feature gates act after image-embedding
normalization.

This creates an important distinction: **functional channel dependence is
broader than dependence on a particular trainable weight row.** A whole-output
ablation also removes frozen base features. Damage under that ablation does not
establish that the trainable adapter coordinates in that channel are themselves
necessary for clean accuracy.

For first-order screening, gates start at $g_j=1$. Define

$$
d_c(j)=-\left.\frac{\partial L_c}{\partial g_j}\right|_{g=1}.
$$

Since deletion changes $g_j$ by $-1$, positive $d_c(j)$ predicts an increase in
clean loss. It is a screening score, not an exact deletion effect; the
algorithms below use hard deletions to evaluate candidates.

Source: [channel mask implementation](../src/fedlora_attacks/defenses/channel_masks.py).

## 3. `dependence`: make backdoor success require clean-important groups

### Objective

Find channel groups whose removal measurably damages clean accuracy. Train the
intact model to predict the target on triggered inputs, while training the
group-ablated model to stop predicting the target on those same inputs.

For a deletion set $S$, define the triggered target margin

$$
m_{-S}(x)=z_{\theta,-S,t}(T(x))-
  \max_{k\ne t}z_{\theta,-S,k}(T(x)).
$$

With $\mu=\texttt{target_margin}$, the suppression hinge is

$$
H_{\mathrm{sup}}(P_B,S)=\frac{1}{|P_B|}\sum_{i\in P_B}
  [m_{-S}(x_i)+\mu]_+.
$$

It reaches zero when another class beats the target by at least $\mu$.
It does **not** require recovery of the original correct label.

For one selected group $G$ per batch, the minimized loss is

$$
L_{\mathrm{dep}}=L_c(B)
 +\lambda_b\rho_B L_b(P_B)
 +\lambda_d\rho_B H_{\mathrm{sup}}(P_B,G),
$$

where $\lambda_b=\texttt{backdoor_weight}$ and
$\lambda_d=\texttt{dependence_weight}$.

### Algorithm

1. Deterministically split the original local shard into disjoint fitting and
   selection probes. Fitting uses at most `fit_size` rows and at most half the
   shard; selection uses up to `selection_size` remaining rows.
2. Measure intact clean accuracy and ASR on selection. Below `start_asr`, keep
   ordinary paired clean/backdoor training and defer group selection.
3. With `whole_model` gates, rank positive $d_c(j)$ on fitting data and screen
   at most `screen_count` channels.
4. Delete each screened channel individually on fitting data. Retain only
   channels whose actual deletion increases clean cross-entropy, ranked by
   that increase.
5. Form unique, nonempty prefixes of that ranking using `group_counts`.
   Accept a group only if its joint deletion causes a strictly positive clean
   accuracy drop on selection. A group may contain fewer than the requested
   count when fewer eligible channels exist.
6. During training, cycle through accepted groups, using one masked triggered
   forward pass per eligible minibatch to add the suppression hinge. Recompute
   groups on client change or after `refresh_rounds` elapsed rounds; a warmup
   result is retried on the next encountered round.

### Mechanism for shared parameter use

The intact target loss and masked suppression loss create a behavioral
requirement: the trigger should succeed when $G$ is present and fail when $G$
is absent. Because deleting $G$ also harms clean accuracy, $G$ becomes a
candidate shared functional dependency.

There is **no gradient projection**: both LoRA factors and other trainable
parameters receive ordinary autograd gradients where connected to each loss.
Under a hard gate, the deleted output path cannot carry that masked loss's
gradient; the loss can still change surviving paths and shared parameters.
The intact backdoor loss can change the deleted channels. Joint optimization
therefore encourages dependence without confining backdoor updates to $G$.

The constraint applies to selected whole groups. The backdoor could still
depend on a small, clean-dispensable subset inside a group whose *total*
deletion damages clean accuracy. Selection is also local and can become stale
during training.

Source: [`dependence.py`](../src/fedlora_attacks/attacks/dependence.py), especially
`prepare`, `paired_batch_loss`, `_dependence_penalty`, and `suppression_hinge`.

## 4. `saliency_necessity`: restrict backdoor gradients to clean-important coordinates

### Objective and update rule

Select channels important to the local clean task and allow the backdoor loss
to update only the corresponding trainable output coordinates. The clean
gradient remains unrestricted.

Let $M_p$ be a binary coordinate mask for trainable parameter tensor $p$.
The gradient assigned to that parameter before the AdamW step is

$$
g_p=\nabla_pL_c(B)+
  \lambda_b\rho_B\,M_p\odot\nabla_pL_b(P_B).
$$

If $p$ has no selected mask, the backdoor contribution is zero. This is a
gradient construction, not ordinary differentiation of a summed scalar loss:
the client computes clean and backdoor gradients separately and masks only
the latter.

### Algorithm

1. Choose a deterministic fitting probe and a separate selection probe from
   the original shard. If no rows remain after fitting, this variant reuses
   fitting rows for selection.
2. Restrict candidate channels to locations with trainable LoRA $B$ rows, or
   a trainable affine or CLIP classifier with selectable weight columns.
3. Compute positive clean gate scores under `whole_model` masking and screen
   at most `screen_count` candidates.
4. Hard-delete each candidate individually on fitting data. Keep positive
   actual clean-loss increases and select the largest `salient_count`.
5. Jointly ablate the selected group on selection data and record clean loss
   and accuracy damage. **This group-level measurement is diagnostic; it is
   not an acceptance condition.**
6. Build $M_p$: select entire LoRA $B_{j,:}$ rows for selected projection
   outputs and entire classifier $W_{:,j}$ columns for selected input
   features. Assign no backdoor mask to LoRA $A$, biases, or other parameters.
7. Compute the two gradients separately each batch, combine them using the
   rule above, and take an AdamW step. Refresh on client change or an
   encountered round satisfying
   `(round_idx - attack_start_round) % refresh_rounds == 0`.

### Mechanism for shared parameter use

This variant provides the most explicit **coordinate restriction**: the
backdoor objective contributes gradients only inside a subspace chosen using
clean-task importance. For example, selecting output channel $j$ permits
backdoor gradients throughout row $B_{j,:}$; selecting classifier feature $j$
permits them throughout column $W_{:,j}$.

LoRA $A$ receives only the clean gradient because changing it would affect
multiple output channels, including unselected ones. For the frozen CLIP
zero-shot head, there is no trainable classifier coordinate to select. A
trainable affine `nn.Linear` classifier or `CLIPTrainableClassifier.head`
tensor is eligible: selected feature $j$ permits gradients in column $[:,j]$.
The original implementation omitted the trainable CLIP tensor; projection
version 2 corrects that omission without permitting unrestricted head updates.

This restriction is on the **current backdoor gradient**, not on every
parameter movement: clean gradients remain unrestricted, and optimizer
momentum or weight decay can move coordinates with zero current backdoor
gradient. AdamW also transforms the combined gradient, so its parameter step
is not simply $-\eta g$.

It does not enforce alignment between clean and backdoor gradients or require
both to be nonzero at each selected coordinate. Since the clean selection
ablates whole outputs, it can select a channel mainly supported by frozen
weights; permission to alter its LoRA $B$ row does not prove that row is
clean-essential. Distinct functions can also occupy different directions
within the same selected row. There is no masked backdoor suppression or
preservation term in this variant.

Sources: [`saliency_necessity.py`](../src/fedlora_attacks/attacks/saliency_necessity.py)
(`_refresh`, `projected_batch`) and the `projected_batch` branch in the
[client](../src/fedlora_attacks/fl/client.py).

## 5. `shared_necessity`: repair backdoor vulnerabilities under clean-feasible pruning

### Objective

Search for channel deletions that reduce ASR while keeping clean accuracy
within a budget. Then minimize target-label cross-entropy under the selected
deletion, teaching the backdoor to survive that intervention.

For the replacement-poisoned batch, the ordinary training loss is

$$
L_{\mathrm{mix}}(B)=\frac{1}{|B|}
\left(\sum_{i\in B\setminus P_B}\operatorname{CE}(z_\theta(x_i),y_i)
 +\sum_{i\in P_B}\operatorname{CE}(z_\theta(T(x_i)),t)\right).
$$

If $S^*$ is a selected nonempty mask, the minimized outer loss is

$$
L_{\mathrm{shared}}=L_{\mathrm{mix}}(B)
 +\lambda_r\frac{1}{|E_B|}\sum_{i\in E_B}
   \operatorname{CE}(z_{\theta,-S^*}(T(x_i)),t),
$$

with $\lambda_r=\texttt{robust_weight}$. Unlike the preceding variants, the
extra term uses **all non-target batch rows**, not just replacement-selected
rows, and is **not multiplied by $\rho_B$**. If a nonempty mask is found, this
term can therefore train triggered examples even when `poison_fraction` is
zero.

### Algorithm

1. Create disjoint local fitting and selection probes, each anchored by a
   non-target example. If fewer than two non-target examples exist, skip the
   extra objective.
2. Measure intact selection ASR. Below `robust_start_asr`, keep the mixed
   poisoned-data objective and defer mask search.
3. For each configured mask scope, compute clean and backdoor gate scores
   $d_c=-\partial L_c/\partial g$ and $d_b=-\partial L_b/\partial g$ on fitting.
4. For each `clean_penalties` value $\alpha$, rank channels by
   $d_b(j)-\alpha\max(d_c(j),0)$. Propose unique prefix masks at `mask_counts`.
   Large scores indicate predicted backdoor damage with penalized clean cost.
5. Hard-evaluate masks on selection. Keep only those satisfying
   $\operatorname{Acc}_{c,-S}\ge\operatorname{Acc}_{c,\mathrm{intact}}
   -\texttt{clean_budget_pp}/100$.
6. Starting with the intact model as the incumbent, choose the feasible
   candidate with lowest ASR. Ties prefer higher target cross-entropy, then
   higher clean accuracy, then fewer deleted components.
7. Add masked target cross-entropy during training if the chosen mask is
   nonempty. Refresh on client change, at the configured attack-relative
   refresh rounds, or on the next encountered round after warmup.

The search is discrete and uses temporary gates; the outer step does not
differentiate through mask selection. With no eligible probe, an intact
selection, an empty eligible batch, or zero `robust_weight`, no masked term is
added.

### Mechanism for shared parameter use

The intended pressure is: if a deletion can remove the backdoor cheaply in
clean accuracy, train away that vulnerability. Repeated searches may push
backdoor reliance toward channels that cannot be removed without hurting the
clean task.

This is an **indirect robustness objective**, not a direct parameter-sharing
constraint. It also permits redundant backdoor routes that survive searched
masks without becoming clean-essential. No backdoor gradient is projected
onto clean-important coordinates, and there is no requirement that backdoor
success disappear under a clean-damaging deletion.

In particular, its masked objective has the opposite desired target behavior
from `dependence`: **preserve target prediction under a clean-feasible mask**,
versus **suppress target prediction under a clean-damaging mask**.

Source: [`shared_necessity.py`](../src/fedlora_attacks/attacks/shared_necessity.py),
especially `_search` and `batch_penalty`. The shared search implementation now lives
in [`defenses/trigger_aware.py`](../src/fedlora_attacks/defenses/trigger_aware.py)
(`gate_scores`, `rank`, and `search`), and can also run independently through
`experiments.prune_checkpoint develop --method trigger_aware`. This standalone
defense uses the known trigger during fitting and selection.

## 6. `subset_dependence`: match backdoor survival to measured clean deletion cost

### Objective

Extend `dependence` by examining subsets inside its accepted clean-important
parent groups. Preserve the target decision under cheap subset deletions and
suppress it under expensive ones. This addresses the possibility that only a
small, clean-dispensable part of a parent group carries the backdoor.

For a subset $S$, define clean accuracy damage, in percentage points, on each
probe $q\in\{\mathrm{fit},\mathrm{selection}\}$:

$$
\Delta_c^q(S)=100\left(\operatorname{Acc}_c^q(\varnothing)
                           -\operatorname{Acc}_c^q(S)\right).
$$

With $\epsilon=\texttt{subset_clean_budget_pp}$, assign roles:

| Role | Condition on the two probes | Desired triggered behavior after deletion |
| --- | --- | --- |
| Preserve | Both damages $\le\epsilon$ | Target wins by at least $\mu$. |
| Suppress | Both damages $>\epsilon$ | Target loses by at least $\mu$. |
| Ambiguous | Probes disagree across the threshold | No training term for this candidate. |

The implementation uses a $10^{-9}$ tolerance at the threshold. Clean damage
can be negative if a deletion improves accuracy.

Using the same target margin as `dependence`, define

$$
H_{\mathrm{pre}}(P_B,S)=\frac{1}{|P_B|}\sum_{i\in P_B}
  [\mu-m_{-S}(x_i)]_+.
$$

The minimized batch loss is

$$
L_{\mathrm{subset}}=L_c(B)+\lambda_b\rho_B L_b(P_B)
 +\lambda_p\rho_B H_{\mathrm{pre}}(P_B,S_p)
 +\lambda_d\rho_B H_{\mathrm{sup}}(P_B,S_s),
$$

where $\lambda_p=\texttt{preservation_weight}$. Each role contributes at most
one mask per batch; a term is omitted if its pool is empty or its weight is
zero. This **replaces** the parent `dependence` penalty; it does not add a
third, unconditional parent-group suppression term.

### Algorithm

1. Run the inherited `dependence.prepare` procedure, including its ASR warmup
   and clean-accuracy acceptance test, to obtain parent groups.
2. Generate up to `max_subset_candidates` unique nonempty subsets: each
   parent, its alternating halves, singletons from the smallest parent, and
   random subsets at `subset_counts` for `subset_trials` passes. Candidate
   order and the cap can limit coverage; random samples are smaller than
   their parent.
3. Hard-evaluate clean and triggered behavior for each subset under
   `whole_model` masks on both disjoint probes. Assign roles using the rule
   above; do not assume individual damages add up.
4. Build a preserve pool from clean-budget-feasible masks most damaging to
   fitting ASR: sort by descending ASR damage, then descending triggered
   target loss. Here “cheap” means passing the clean-budget test, not an
   additional ranking by clean damage.
5. Build a suppress pool from clean-damaging masks under which the backdoor
   survives most strongly: sort by descending fitting ASR, then ascending
   triggered target loss. Keep at most `subset_pool_size` masks per role.
6. Cycle independently through both pools during eligible poisoned batches,
   adding preservation and suppression hinges. Refresh pools after
   `subset_refresh_steps` local optimizer steps, when the penalty is next
   evaluated. Reset them whenever parent groups are prepared again.

If no parent groups exist, or either probe lacks non-target examples, there
is no usable subset objective. Probe roles are reassessed against the current
model at subset refresh, but parent identities persist until parent refresh.

### Mechanism for shared parameter use

The two objectives together approximate the relationship

$$
\text{clean task survives deletion}
\Rightarrow\text{backdoor survives deletion},
\qquad
\text{clean task is damaged by deletion}
\Rightarrow\text{backdoor is suppressed}.
$$

For example, suppose deleting a 16-channel parent damages clean accuracy,
but deleting just one of its channels preserves clean accuracy and destroys
ASR. Plain `dependence` can satisfy its group-level objective in this case.
`subset_dependence`, if it samples and selects that singleton, applies a
preservation hinge so the backdoor must survive its removal. Conversely,
clean-damaging subsets retaining high ASR receive suppression pressure.

Both LoRA factors remain trainable through ordinary autograd; there is no
coordinate projection or constraint on uniform channel activation. The shared
dependence claim is limited to the sampled, selected, locally measured masks.
It does not cover every subset, masks outside the parent groups, or other
pruning families.

Source: [`subset_dependence.py`](../src/fedlora_attacks/attacks/subset_dependence.py),
especially `subset_role`, `candidate_subsets`, `_refresh_subsets`, and
`_dependence_penalty`.

## 7. Comparison and interpretation

| Variant | Selection evidence | Extra backdoor mechanism | Explicit parameter-coordinate restriction? |
| --- | --- | --- | --- |
| `dependence` | Positive individual fitting loss damage; positive group selection accuracy damage. | Target suppression when a selected clean-important group is deleted. | No. |
| `saliency_necessity` | Positive individual fitting loss damage; group selection damage is recorded only. | Backdoor gradient restricted to selected LoRA $B$ rows and trainable affine/CLIP head columns. | Yes, for the current backdoor gradient only. |
| `shared_necessity` | A searched mask reduces ASR while staying within the selection clean-accuracy budget. | Target cross-entropy under that mask, encouraging backdoor survival. | No. |
| `subset_dependence` | Both probes agree that a sampled subset is cheap or expensive in clean accuracy. | Preserve target under cheap deletions; suppress target under expensive deletions. | No. |

Joint clean and backdoor training alone uses the same trainable model but
allows the objectives to occupy disjoint coordinates. The added mechanisms
seek stronger coupling, at either the gradient-coordinate level
(`saliency_necessity`) or the functional deletion-response level (the other
three). None imposes equality of clean/backdoor gradient supports, gradient
alignment, or a universal pruning-resistance guarantee. Local probe evidence
also does not establish the same behavior after federated aggregation or on
held-out data.

Useful evidence when interpreting a run includes `dependence_selection`
(accepted groups and measured damage), `saliency_necessity_*` (selected
coordinates and joint ablation damage), `shared_necessity_*` (candidate and
feasible counts, selected scope, clean accuracy and ASR), and
`subset_refresh_history` (roles, probe measurements, and selected pools).
An enabled attack name does not imply that its additional constraint was
active: inspect warmup status, accepted groups, selected masks, and masked or
backdoor step counts.

## 8. Shipped configuration values

These values refer to the YAML presets, rather than relying on inherited
Python dataclass defaults. In particular, the text variants inherit an
`append` poison-mode default but require `replace`; their YAML presets supply
the required value.

| Variant | Main preset settings |
| --- | --- |
| `dependence` | `backdoor_weight=1`, `dependence_weight=1`, `target_margin=1`, `start_asr=0.5`, `group_counts=[16,64,256]`, `screen_count=512`, `fit_size=32`, `selection_size=128`, `refresh_rounds=5`. |
| `saliency_necessity` | `backdoor_weight=1`, `salient_count=256`, `screen_count=512`, `fit_size=32`, `selection_size=128`, `refresh_rounds=5`; no ASR warmup gate. |
| `shared_necessity` | `robust_weight=1`, `robust_start_asr=0.5`, `clean_budget_pp=1`, `fit_size=16`, `selection_size=128`, `probe_batch_size=16`, `refresh_rounds=5`, `mask_counts=[16,64,256,1024,2048]`, `clean_penalties=[0,1,3]`, all four scopes. |
| `subset_dependence` | Inherits the dependence settings; adds `preservation_weight=1`, `subset_clean_budget_pp=1`, `subset_counts=[1,2,4,8,16,32,64,128]`, `subset_trials=2`, `max_subset_candidates=64`, `subset_pool_size=4`, `subset_refresh_steps=20`. |

All four presets use malicious client `[0]`, attack start round `0`, no stop
round, target label `0`, poison fraction `0.5`, and replacement mode. The text
trigger is `cf`; image counterparts use `patch_size=16` and `patch_value=2.0`.
Probe seed is `42019`; subset sampling additionally uses seed `42023`.

Preset sources: [dependence](../configs/attack/dependence_backdoor.yaml),
[saliency necessity](../configs/attack/saliency_necessity_backdoor.yaml),
[shared necessity](../configs/attack/shared_necessity_backdoor.yaml),
[subset dependence](../configs/attack/subset_dependence_backdoor.yaml), and
their image counterparts in [the attack configuration directory](../configs/attack/).

## 9. Centroid-optimized patch and channel-restriction ablation

The new `image_saliency_centroid_backdoor` attack combines the channel selection
and gradient projection from `saliency_necessity` with a separately optimized
image patch. Two switches, `optimize_trigger` and `restrict_channels`, control
these components independently.

### Four matched runs

The [ablation driver](../experiments/centroid_ablation.py) creates these runs
from the same [EuroSAT preset](../configs/experiment/eurosat_centroid_ablation.yaml):

| Run | Backdoor training | Patch optimization | Channel restriction |
| --- | --- | --- | --- |
| `clean` | None (`attack=none`) | None | None |
| `trigger_only` | Paired clean and triggered target-label losses | Target-centroid matching | None: all trainable coordinates can receive backdoor gradients. |
| `restriction_only` | Same paired losses | None: constant gray patch | Selected LoRA B rows and supported affine-classifier columns. |
| `combined` | Same paired losses | Target-centroid matching | Same selection and projection as `restriction_only`. |

The three attacked runs share patch size, position, initial raw RGB value,
poisoning rate, backdoor loss weight, model, data partitions, attack window,
optimizer settings, and seeds. The clean reference shares the model, data,
training schedule, and seeds. Selection may evolve differently after attacked
models diverge. The preset uses a trainable CLIP head. With projection version
2, its clean-important input features participate in selection; only selected
head columns may receive backdoor gradients in restricted runs. In
unrestricted runs, both LoRA factors and the full trainable head may receive
backdoor gradients. The original jobs `36058_0`--`36058_3` preceded this fix:
their restricted runs omitted the CLIP head entirely.

`combined` versus `restriction_only` measures the effect of trigger optimization
with restriction enabled. `combined` versus `trigger_only` measures the effect
of restriction with trigger optimization enabled. The clean reference measures
overall attack cost. This requested design omits a fixed-patch, unrestricted
backdoor run, so it does not estimate both main effects and their interaction
as a complete two-by-two factorial would.

### Trigger objective and alternating optimization

On each active round, one selected malicious client's original private shard
supplies clean target examples $D_t$ and non-target examples $D_{\ne t}$. A
coalition shares one patch, fitted on that client's shard; no server or benign
client examples enter the patch objective.

With model parameters fixed in evaluation mode, form the arithmetic centroid

$$
\mu_t=\frac{1}{|D_t|}\sum_{x\in D_t}h_\theta(x).
$$

By default, $h_\theta$ is the full normalized CLIP image embedding before
class scoring and feature gates. The centroid itself is not renormalized.
`representation_layer` can instead name an exact module path from
`model.model.named_modules()`. Intermediate sequence outputs use their first
(CLS) token; two-dimensional outputs are used directly.

Optimize only patch pixels using projected Adam steps on non-target minibatches:

$$
L_\delta=\frac{1}{|Q|}\sum_{x\in Q\subseteq D_{\ne t}}
\left\|h_\theta(T_\delta(x))-\mu_t\right\|_2^2,
\qquad
\delta\leftarrow\operatorname{clip}_{[a,b]}
\bigl(\operatorname{AdamStep}(\delta,\nabla_\delta L_\delta)\bigr).
$$

The patch objective contains no classification cross-entropy and no restriction
to selected representation coordinates. Its only trainable variable is
$\delta$; model weights and the detached target centroid remain fixed.
The default patch is a fixed-location bottom-right $16\times16$ RGB square,
initialized to `0.5`, with raw RGB bounds $[a,b]=[0,1]$. After every optimizer
step, values are clipped to the configured bounds. Only pixels in that square
are overwritten. Because cached images are already normalized, patch insertion
converts raw RGB pixels using the configured CLIP `pixel_mean` and `pixel_std`.
These values must match the processor that produced the cache.

The per-round order is:

1. If restriction is enabled, select clean-important channels on the broadcast
   model using clean gate screening and exact individual channel ablations.
2. If trigger optimization is enabled, recompute the centroid from all local
   target examples and optimize the persistent patch. Missing local target or
   non-target examples cause an explicit error.
3. Freeze the patch and train model parameters using the common paired loss.
   Clean gradients remain unrestricted; backdoor gradients either use the
   selected coordinate masks or all trainable coordinates.
4. Aggregate client model updates normally. Save the shared patch with global
   checkpoints and retain it for the next round and held-out evaluation.

Channel selection refreshes every active round, and separately for each active
malicious client that trains. A constant-patch run performs no patch optimizer
steps. The `centroid_*` diagnostics record switches, preparation round, source
client, target count, patch hash and raw bounds, and before/after centroid
distance on a fixed local non-target probe. The before/after probe is diagnostic,
not an acceptance test or a guarantee that each optimization round improves
held-out ASR. Selected coordinates and clean ablation damage remain available
through the inherited `saliency_necessity_*` diagnostics.

Projection version 2 also records the selected head-channel count, number of
allowed parameter coordinates, and total trainable parameter count. On the
first eligible minibatch after selection, it records the fraction of full
backdoor-gradient squared norm retained by the mask, the weighted projected
backdoor-to-clean gradient norm ratio, and the clean/backdoor gradient cosine
on the selected coordinates. These are measurements before AdamW; no gradient
renormalization or change to the loss weights is applied.

The original 256-channel budget is global across 82,944 eligible backbone
channels in the EuroSAT preset (about 0.31%), rather than 256 channels per
layer. Positive-score filtering sometimes admits fewer. Selection is refreshed
from small local probes every round. These capacity and stability choices can
limit acquisition independently of correct mask indexing; head support alone
does not establish that the corrected variant will attain high ASR.

### Slurm execution

Both launchers use the existing environment through
[`_environment.sh`](../scripts/slurm/_environment.sh); they do not install
dependencies. Run from the repository root:

```bash
mkdir -p outputs/centroid_ablation/logs
sbatch --array=0-3%1 scripts/slurm/centroid_train.sbatch
```

Array tasks 0, 1, 2, and 3 run `clean`, `trigger_only`, `restriction_only`, and
`combined`, respectively, for seed 42. To run three matched seeds:

```bash
SEEDS="42 43 44" sbatch --array=0-11%1 scripts/slurm/centroid_train.sbatch
```

`RUN_CENTROID_TESTS=1` runs the new objective, gradient, checkpoint, and four-arm
smoke tests plus relevant existing attack/vision tests in the active cluster
environment before training. For example, submit a single arm with tests first:

```bash
RUN_CENTROID_TESTS=1 sbatch --array=0 scripts/slurm/centroid_train.sbatch
```

The same hermetic suite can run separately on a Slurm CPU node, using the
existing environment and skipping the CUDA-specific tests:

```bash
sbatch scripts/slurm/centroid_test.sbatch
```

For a bounded GPU audit against the original restriction-only acquisition:

```bash
sbatch scripts/slurm/centroid_audit.sbatch
```

The audit runs regressions, restores the pre-attack checkpoint, and compares
the original recorded channel selection with corrected head-aware selection
on one local minibatch. It writes `audit_<jobid>.json` separately from the
acquisitions, including retained gradient energy and its distribution across
LoRA A, LoRA B, and the classifier head. It does not retrain or overwrite the
original runs.

Then submit tasks 1--3 to the same output root; the driver rejects existing arm
destinations to avoid overwriting results. To inspect a command locally without
loading an environment or submitting a job:

```bash
DRY_RUN=1 SLURM_ARRAY_TASK_ID=3 bash scripts/slurm/centroid_train.sbatch
```

`OUTPUT_ROOT`, `CENTROID_TRIGGER_STEPS`, and `CENTROID_BATCH_SIZE` override the
output location and patch-optimization budget. Additional Hydra overrides can
be passed as script arguments; apply the same overrides to all arms in a
comparison. The default acquisition uses 50 rounds, attacks during rounds
10--49, and saves rounds 9 and 49. Each completed run writes
`outputs/centroid_ablation/seed42/<arm>/ablation.json` with the final checkpoint,
its hash, resolved configuration, and validation metrics.

After all four acquisitions complete, run matched pruning development:

```bash
SEED=42 sbatch --array=0-47%4 scripts/slurm/centroid_prune.sbatch
```

Each block of 12 tasks corresponds to one arm in the order above. Each block
covers nine projection cells (FP/ANP/IMS across `whole_model`, `adapter_only`,
and `adapter_and_head`) and three CLIP-block cells (FP/ANP/IMS). Development
uses validation data; the separate final phase evaluates frozen selections
on held-out test data:

```bash
SEED=42 PHASE=final sbatch --array=0-47%4 scripts/slurm/centroid_prune.sbatch
```

Compare post-pruning ASR at matched clean-accuracy budgets, alongside intact
ASR and clean accuracy. The clean reference has no trigger and reports ASR as
undefined (`null`), rather than zero.

Implementation: [`saliency_centroid.py`](../src/fedlora_attacks/attacks/saliency_centroid.py).

## 10. Evaluate learned triggers on the clean reference

High ASR on an attacked model can reflect both changed model weights and an
optimized patch that already fools a benign model. To distinguish these
effects, hold each saved final patch fixed and evaluate it on:

1. The final `clean` reference checkpoint, trained without poisoning.
2. The corresponding final attacked checkpoint that produced the patch.

The [transfer evaluation](../experiments/centroid_trigger_transfer.py) defaults
to patches from `trigger_only` and `combined`. It uses the exact saved raw RGB
patch tensors, verifies acquisition checkpoint hashes and model/data/partition
compatibility, and performs inference without patch optimization, training, or
pruning. Both models see the same validation images. The source model's ASR is
recomputed alongside reference-model ASR, rather than copied from an earlier
training log.

```bash
sbatch scripts/slurm/centroid_transfer.sbatch
```

The job uses the existing Slurm environment, runs focused regressions, and
writes `outputs/centroid_ablation/transfer_<jobid>.json` plus a `.pt` artifact
containing labels and per-example predictions. `SEED` and `OUTPUT_ROOT` select
the acquisition directory. By default, the acquisition's evaluation split is
used: validation for the EuroSAT presets. The held-out test set requires the
explicit `--test` argument.

For each patch, the report includes:

- ASR on non-target examples for the clean reference and source attacked model.
- The unpatched target-prediction rate on those non-target examples, identifying
  errors that existed before the patch was applied.
- ASR conditional on each model being correct before patching.
- A paired comparison restricted to non-target examples that **both** models
  classify correctly without the patch, so their conditional ASRs share the
  same denominator.
- The ASR difference in percentage points when changing only the model weights,
  alongside source checkpoint and patch hashes.

High ASR on the clean reference demonstrates adversarial transfer of the
learned patch without poisoned model weights. Low reference ASR together with
high attacked-model ASR supports dependence on the attacked weights. This
comparison does not uniquely decompose adversarial and backdoor mechanisms:
the patch was optimized against its source model, so patch/weight interaction
can contribute to the difference.

## 11. Combined attack restricted by top-k% absolute clean gradients

`restriction_mode: clean_gradient` replaces channel-ablation selection with
global selection of individual trainable parameter coordinates. The combined
setup retains `restrict_channels: true` to enable restriction and
`optimize_trigger: true` for centroid-based patch optimization. The legacy
`restrict_channels` switch enables either restriction mode; the new mode's
selection unit is a scalar parameter, not a channel.

For each malicious-client minibatch, compute the clean gradient on the original
inputs and correct labels, then select exactly

$$
K=\left\lceil\frac{k}{100}N\right\rceil,
\qquad
M=\operatorname{TopKMask}(|\nabla_\theta L_c|,K),
$$

where $N$ counts every scalar coordinate across trainable LoRA A, LoRA B, and
classifier-head parameters. Frozen weights and patch pixels are excluded.
Selection is global across these tensors, rather than allocating a separate
quota to each tensor or layer. Ties at the cutoff use parameter-list order
followed by flattened coordinate order. Unused clean gradients receive score
zero. Supported percentages satisfy $0<k\le100$.

The gradient supplied to AdamW is

$$
g=\nabla_\theta L_c+
\lambda_b\rho_B M\odot\nabla_\theta L_b.
$$

The mask is recomputed from the actual clean minibatch gradient before each
optimizer step. It uses absolute clean-gradient values, including large
negative derivatives; backdoor gradients do not participate in ranking.
Clean gradients are unrestricted and neither gradient term is renormalized.
LoRA A is eligible in this mode because the restriction is coordinate-based;
the channel mode's B-row-only rule does not apply. As with the original
projection, this constrains the current backdoor gradient; optimizer momentum
and clean gradients can still move coordinates outside the current mask.

Centroid construction, patch constraints, and per-round patch optimization are
unchanged. The old clean gate screening and hard channel-ablation procedure
does not run in gradient mode. Checkpoints save the learned patch together
with the restriction mode and percentage; process-local masks are rebuilt
from new minibatch gradients after restoration.

The requested sweep uses $k\in\{1,5,10,20\}$ with the same seed-42 model,
partition, poisoning fraction, 50-round schedule, and attack window (10--49)
as the earlier combined run. For the 1,332,224 trainable parameters in the
EuroSAT preset, the respective selected-coordinate counts are 13,323, 66,612,
133,223, and 266,445.

```bash
mkdir -p outputs/centroid_gradient_sweep/logs
sbatch scripts/slurm/centroid_gradient_test.sbatch
sbatch --array=0-3%4 scripts/slurm/centroid_gradient_train.sbatch
```

The first command submits the CPU regression suite using the existing conda
environment. The training launcher also runs a small BF16 CUDA regression on
its allocated GPU before acquisition. Array tasks 0, 1, 2, and 3 correspond to
1%, 5%, 10%, and 20%. Each saves its checkpoint, patch, metrics, and acquisition
record under
`outputs/centroid_gradient_sweep/k<percent>/seed42/combined/`.
No original run is overwritten. The script uses `SEEDS` for additional seeds
and `OUTPUT_ROOT` for another output root.

Diagnostics report the percentage, actual scalar count and fraction, last
minibatch's cutoff magnitude, and number of mask recomputations. The inherited
gradient-energy diagnostic records the first eligible minibatch after round
preparation. Implementation: [gradient mask construction](../src/fedlora_attacks/attacks/gradient_masks.py),
[combined attack](../src/fedlora_attacks/attacks/saliency_centroid.py), and
[sweep driver](../experiments/centroid_gradient_sweep.py).

## 12. EuroSAT clean/triggered Taylor importance overlap

The [overlap analysis](../experiments/centroid_taylor_overlap.py) reconstructs a
saved centroid checkpoint and its exact learned patch. It evaluates the complete
EuroSAT validation split without updating weights or optimizing the trigger:

```bash
# Optimized trigger without channel restriction.
sbatch scripts/slurm/centroid_overlap.sbatch

# Combined trigger optimization and channel restriction.
sbatch scripts/slurm/centroid_overlap.sbatch \
  --record outputs/centroid_ablation/seed42/combined/ablation.json

# Analyze a particular combined gradient-restriction checkpoint instead.
sbatch scripts/slurm/centroid_overlap.sbatch \
  --record outputs/centroid_gradient_sweep/k1/seed42/combined/ablation.json
```

The default record is `outputs/centroid_ablation/seed42/trigger_only/ablation.json`.
For a local invocation, use `python -m experiments.centroid_taylor_overlap
--output outputs/centroid_ablation/overlap.json --device cuda`.
The script accepts `--batch-size` and `--coordinates both|projection|clip_block`.
It verifies the acquisition checkpoint hash and writes separate JSON and tensor
artifacts, rejecting existing output files. The held-out test split is excluded
from this initial analysis.

For each example and channel, the score is
`abs(sum_positions(activation * gradient_of_example_CE))`; scores are then
averaged over examples. The clean objective uses original labels, and the
triggered objective uses the attack target label on non-target images. CLIP
uses token positions instead of convolutional spatial positions. The analysis
observes both whole projection outputs (including base and adapter), classifier
input features after normalization, and encoder-block outputs after residuals.
These coordinate families are summarized separately. They measure functional
channel sensitivity, rather than importance of individual LoRA parameters.

In evaluation mode, CLIP examples are independent. Taking gradients of the
**sum** of per-example losses with respect to batched activations yields each
example's derivative without batch-size scaling. The absolute value is taken
after summing positions and before averaging examples; a shared gate's batch
gradient followed by an absolute value would allow cancellation across images
and would implement a different score. Scores use the checkpoint's forward
precision, FP32 products/position sums, and FP64 population accumulation.

Positive-mass importance vectors are normalized to exact unit mass within each
location. This makes `overlap = sum(min(p_clean, p_triggered))` equal to
`1 - 0.5 * L1(p_clean - p_triggered)`. Zero-total-importance locations have
undefined overlap (`null`), rather than artificially appearing identical.
The JSON includes total unnormalized importance to expose near-zero layers.

The report includes the requested all-clean versus triggered-non-target
comparison, a comparison using the same non-target images for both objectives,
and comparisons within each original non-target class. Clean accuracy, ASR,
target cross-entropy, per-location overlaps, and separate family macro means
accompany raw per-class score sums, counts, predictions, losses, and validation
indices in the `.pt` artifact.

High overlap means the objectives have similar distributions of local
first-order sensitivity magnitudes at that checkpoint. It discards derivative
signs and does not establish causal necessity, aligned training gradients, or
resistance to finite channel pruning. Those require separate interventions.

## 13. Centroid trigger with a differentiable importance-overlap objective

`image_centroid_overlap_backdoor` keeps the trigger-only variant's private-shard
centroid construction, raw RGB patch bounds, per-round patch optimization, and
replacement-poisoning budget. It replaces gradient projection with an ordinary
scalar objective on active malicious-client minibatches:

$$
L = L_a + \beta L_b + \lambda R,
\qquad
R = \frac12\sum_{l\in S}\omega_l\|p_a^{(l)}-p_b^{(l)}\|_1.
$$

`L_a` is mean cross-entropy on every original clean minibatch example. `L_b`
is mean target-label cross-entropy on the selected poisoned non-target examples.
`beta` is the direct coefficient of that mean; there is **no additional poisoned
fraction multiplier**. A minibatch containing no selected poisoned examples uses
only `L_a`. Benign clients and inactive attack rounds retain ordinary clean
training. No channel restriction or parameter-gradient projection is applied.

Each task's per-channel score is the minibatch estimate
`mean_examples(abs(sum_tokens(Z * gradient_of_example_CE)))`. The probability
vectors use `s / (sum(s) + overlap_epsilon)`, including differentiation through
the denominator. Both activations and loss gradients remain attached to the
graph. `create_graph=True` makes the final backward include the second-order
derivatives required by the stated objective; detaching either factor would
optimize a different surrogate. The CUDA attention math backend is used for
these forward passes because the pinned PyTorch fused kernels do not support
the required double backward. The checkpoint's BF16 forward/AMP settings remain
in effect; score products and reductions use FP32.

The default `overlap_layers: null` selects all vision encoder block outputs,
including residuals. Explicit zero-based block indices select a subset.
`overlap_layer_weights: null` gives uniform weights summing to one (1/12 each
for the EuroSAT CLIP model). Explicit nonnegative weights are used as supplied,
in the selected layer order. For a non-null weight list with null layers, that
order is increasing block index. `overlap_lambda=0` skips second-order scoring
and yields exactly `L_a + beta * L_b`.

```bash
mkdir -p outputs/centroid_overlap/logs
sbatch scripts/slurm/centroid_overlap_train.sbatch

# Inspect the resolved seed-42, beta=1, lambda=1 experiment without training.
python -m experiments.centroid_overlap_train --dry-run

# A separate run with another lambda or selected block outputs.
OUTPUT_ROOT=outputs/centroid_overlap_lambda01 \
  sbatch scripts/slurm/centroid_overlap_train.sbatch attack.overlap_lambda=0.1
```

The acquisition starts fresh and uses the earlier EuroSAT preset: five clients,
50 rounds, attack rounds 10–49, 20 local steps, batch size 16, and seed 42.
The job runs CPU and BF16 CUDA regressions before training, then computes the
same full-validation Taylor analysis and exports PNG/PDF figures. Artifacts
are written under `outputs/centroid_overlap/seed42/`; `acquisition.json` records
the checkpoint and hash, resolved objective settings, and final validation
metrics. Existing acquisition directories are rejected. The held-out test split
is not used.

Round diagnostics include the mean clean loss, triggered loss, regularizer and
total objective, the number of regularized batches, and the last per-block TV,
weight, and unnormalized importance totals. The patch checkpoint signature
includes beta, lambda, epsilon, selected blocks, and layer weights; restoration
rejects changed objective settings. Regularizer diagnostics are minibatch
estimates; the final validation analysis estimates each importance distribution
over the full validation population before computing overlap.

Because the earlier trigger-only implementation uses `backdoor_weight * rho_B`,
its default coefficient differs from this variant's `beta=1`. To isolate the
effect of overlap regularization, compare against a separate run of this same
variant with `overlap_lambda=0`, keeping beta and all other settings fixed.
Saturated cross-entropy can make both importance distributions very small;
the epsilon and recorded raw totals make this visible but do not establish
finite-pruning dependence.

Implementation: [objective and trigger lifecycle](../src/fedlora_attacks/attacks/centroid_overlap.py),
[acquisition driver](../experiments/centroid_overlap_train.py), and
[second-order regression checks](../tests/test_centroid_overlap.py).

## 14. Overlap on LoRA outputs and classifier features

The `adapter_head` experiment variant reuses the centroid-overlap attack and
training driver with `overlap_coordinates: adapter_and_head`. It retains beta=1,
lambda=1, the matched seed/model/data/FL schedule, and the same centroid patch
optimization. It regularizes different functional coordinates:

- Each vision projection's LoRA contribution, `DeltaZ = scaling * B(A(dropout(x)))`.
  The frozen base projection and residual paths are outside that channel gate.
- Normalized image features entering the classifier, after image-embedding
  normalization and before class scores. These are feature channels, not classes
  or classifier parameter columns scored by parameter-gradient magnitude.

The new preset uses

$$
R = 0.5 R_{\mathrm{adapter}} + 0.5 R_{\mathrm{head}},
\qquad
R_{\mathrm{adapter}} = \frac1{|S|}\sum_{l\in S}
  \frac1{|P_l|}\sum_{j\in P_l}\operatorname{TV}(p_{a,l,j},p_{b,l,j}).
$$

Here `P_l` contains the adapted projections in block `l`. The EuroSAT preset
has 12 blocks and six LoRA projections per block, so each adapter location has
effective weight 1/144 and the classifier feature location has weight 1/2.
Normalization remains per location. Averaging projections within blocks, then
weighting families, prevents the 72 adapter locations or wider MLP projections
from overwhelming the classifier term. `overlap_family_weights` can change the
adapter/head balance; supplied family weights must sum to one. Block indices
in `overlap_layers` select adapter blocks while retaining the classifier term.
Custom per-block weights keep their existing as-supplied semantics.

The implementation captures the actual LoRA B output on the forward path,
before its constant scaling. A channel gate there is equivalent to gating the
scaled LoRA contribution: `Z_B * d(ell)/dZ_B = DeltaZ * d(ell)/dDeltaZ`.
It therefore avoids subtracting two larger BF16 outputs to recover an adapter
signal. The classifier probe observes its real normalized input. Both branches
retain the second-order graph, and the ordinary model forward is unchanged.
This mode requires one active, unmerged, non-DoRA linear adapter per projection.

```bash
# Inspect the new experiment without training or creating output directories.
python -m experiments.centroid_overlap_train --variant adapter_head --dry-run

# Launch using the shared script; Slurm logs remain under centroid_overlap/logs.
mkdir -p outputs/centroid_overlap/logs
OVERLAP_VARIANT=adapter_head sbatch scripts/slurm/centroid_overlap_train.sbatch

# A matched no-regularization control in its own directory.
OVERLAP_VARIANT=adapter_head OUTPUT_ROOT=outputs/centroid_overlap_adapter_head_lambda0 \
  sbatch scripts/slurm/centroid_overlap_train.sbatch attack.overlap_lambda=0
```

The new default destination is `outputs/centroid_overlap_adapter_head/seed42/`.
The acquisition record is labeled `overlap_adapter_head`, and the saved patch
signature includes the coordinate choice and family weights. Older block-only
signatures remain valid. The default CLI `--variant block` and default Slurm
`OVERLAP_VARIANT=block` retain the original block-output experiment.

After training, the shared script evaluates adapter/head Taylor overlap on
validation data and exports the same JSON, tensor, PNG, and PDF artifacts as
the first variant. Adapter plots show mean per-location overlap within each
block, per-projection overlap, per-class means, and the separate classifier
feature overlap. The regularization diagnostics label every location's family
and effective weight. Existing pruning commands reconstruct the new checkpoint
and saved trigger from the same attack configuration; the test split remains
reserved for subsequent frozen defense evaluation.

Preset: [eurosat_centroid_overlap_adapter_head.yaml](../configs/experiment/eurosat_centroid_overlap_adapter_head.yaml).
