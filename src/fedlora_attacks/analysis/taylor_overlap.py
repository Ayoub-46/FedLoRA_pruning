"""Per-example first-order channel importance for fixed image classifiers."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F
from peft.tuners.lora import LoraLayer

from fedlora_attacks.defenses.channel_masks import HEAD, WHOLE, ChannelMasker
from fedlora_attacks.defenses.ims_vit import CLIPBlockMasker
from fedlora_attacks.models.clip_head import CLIPZeroShotClassifier


def taylor_scores(activation, gradient, *, detach=True):
    """|sum_positions Z*d(ell)/dZ|, with batch first and channel last.

    The gradient must come from a SUM of independent per-example losses.
    Taking abs before the position sum or after the batch mean changes the metric.
    """
    if activation.shape != gradient.shape or activation.ndim < 2:
        raise ValueError("activations and gradients need matching (batch, ..., channel) shapes")
    if detach:
        activation, gradient = activation.detach(), gradient.detach()
    product = activation.float() * gradient.float()
    dimensions = tuple(range(1, product.ndim - 1))
    return (product.sum(dimensions) if dimensions else product).abs()


def importance_overlap(first, second):
    """Normalize positive-mass scores exactly; zero-mass overlap is undefined.

    Exact normalization preserves sum(min(p,q)) == 1 - ||p-q||_1/2.
    Adding epsilon to both denominators would only approximately preserve it.
    """
    first, second = torch.as_tensor(first).double(), torch.as_tensor(second).double()
    if first.ndim != 1 or second.shape != first.shape or first.numel() == 0:
        raise ValueError("importance vectors need the same nonempty one-dimensional shape")
    if any(not torch.isfinite(s).all() or (s < 0).any() for s in (first, second)):
        raise ValueError("importance must be finite and nonnegative")
    a, b = float(first.sum()), float(second.sum())
    if a == 0 or b == 0:
        return {"overlap": None, "total_variation": None,
                "clean_importance_sum": a, "triggered_importance_sum": b,
                "undefined_reason": "zero total importance"}
    p, q = first / a, second / b
    tv = float((p - q).abs().sum() / 2)
    return {"overlap": float(torch.minimum(p, q).sum()), "total_variation": tv,
            "clean_importance_sum": a, "triggered_importance_sum": b,
            "undefined_reason": None}


@contextmanager
def activation_locations(model, coordinates):
    """Observe the existing pruning coordinates, without applying any masks."""
    if coordinates not in ("both", "projection", "clip_block", "adapter_and_head"):
        raise ValueError("unknown channel coordinates")
    activations, families, handles = {}, {}, []

    def capture(name, value):
        if name in activations:
            raise ValueError(f"Channel location executed more than once: {name}")
        activations[name] = value

    with ExitStack() as stack:
        try:
            if coordinates in ("both", "projection"):
                masks = stack.enter_context(ChannelMasker(model, WHOLE))
                masks.set_activation_probe(capture)
                families.update({name: "projection" for name in masks.sizes})
            if coordinates == "adapter_and_head":
                # Observe a tensor on the real LoRA branch. output - base_output
                # would be a disconnected side expression and can lose small BF16 deltas.
                for name, module in model.model.named_modules():
                    if (not isinstance(module, LoraLayer)
                            or ".vision_model.encoder.layers." not in name):
                        continue
                    adapters = module.active_adapters
                    if (module.merged or module.disable_adapters or len(adapters) != 1
                            or adapters[0] not in module.lora_B
                            or getattr(module, "use_dora", {}).get(adapters[0], False)):
                        raise ValueError("Adapter overlap requires one active unmerged linear LoRA")

                    def adapter_hook(module, inputs, output, name=name):
                        capture(name, output)

                    # Gate B(A(dropout(x))) before scaling. Since scaling is constant,
                    # Z_B * d(ell)/dZ_B equals DeltaZ * d(ell)/dDeltaZ, DeltaZ=s*Z_B.
                    handles.append(module.lora_B[adapters[0]].register_forward_hook(adapter_hook))
                    families[name] = "adapter"
                if not families:
                    raise ValueError("No active vision LoRA outputs found")
                heads = [m for m in model.model.modules() if isinstance(m, CLIPZeroShotClassifier)]
                if len(heads) != 1:
                    raise ValueError("Adapter/head overlap requires one CLIP classifier")
                head = heads[0]
                attribute = "_stage1_head_feature_probe"
                missing = object()
                previous = head.__dict__.get(attribute, missing)

                def head_probe(name, value):
                    if previous is not missing and previous is not None:
                        previous(name, value)
                    capture(name, value)

                def restore_probe():
                    if previous is missing:
                        head.__dict__.pop(attribute, None)
                    else:
                        head.__dict__[attribute] = previous

                stack.callback(restore_probe)
                head.__dict__[attribute] = head_probe
                families[HEAD] = "head"
            if coordinates in ("both", "clip_block"):
                blocks = stack.enter_context(CLIPBlockMasker(model))
                modules = dict(model.model.named_modules())
                for name in blocks.sizes:
                    def hook(module, inputs, output, name=name):
                        capture(name, output[0] if isinstance(output, tuple) else output)
                    handles.append(modules[name].register_forward_hook(hook))
                    families[name] = "clip_block"
            yield activations, families
        finally:
            activations.clear()
            for handle in handles:
                handle.remove()


def estimate_importance(model, images, labels, device, *, coordinates="both",
                        batch_size=16, attack=None, progress=None):
    """Estimate CE importance, grouped by original class, without parameter updates.

    Eval-mode CLIP has no cross-example coupling. Differentiating sum(ell_i)
    with respect to batched activations therefore yields d(ell_i)/dZ_i in one
    backward pass. Input gradients keep frozen layers in the autograd graph.
    """
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu")
    if labels.ndim != 1 or len(labels) != len(images) or not len(labels) or batch_size < 1:
        raise ValueError("nonempty aligned images/labels and a positive batch size are required")
    if (labels < 0).any():
        raise ValueError("class labels must be nonnegative")
    classes = int(labels.max()) + 1
    counts = torch.bincount(labels, minlength=classes)
    modes = [(m, m.training) for m in model.model.modules()]
    flags = [(p, p.requires_grad) for p in model.model.parameters()]
    sums, predictions, losses = {}, [], []
    try:
        model.model.eval()
        for p, _ in flags:
            p.requires_grad_(False)
        with torch.enable_grad(), activation_locations(model, coordinates) as (values, families):
            for start in range(0, len(labels), batch_size):
                rows = list(range(start, min(start + batch_size, len(labels))))
                pixels = images.take(rows)
                if attack is not None:
                    pixels = attack.apply_image_trigger(pixels)
                pixels = torch.as_tensor(pixels, dtype=torch.float32, device=device)
                pixels = pixels.detach().requires_grad_(True)
                original = labels[rows]
                targets = (original.to(device) if attack is None else
                           torch.full_like(original, int(attack.target_label), device=device))
                values.clear()
                logits = model.image_logits(pixels, device).float()
                loss = F.cross_entropy(logits, targets, reduction="none")
                if not torch.isfinite(loss).all():
                    raise FloatingPointError("nonfinite classification loss")
                if set(values) != set(families):
                    raise ValueError("not every channel location participated in the forward pass")
                gradients = torch.autograd.grad(loss.sum(), tuple(values.values()))
                for (name, activation), gradient in zip(values.items(), gradients, strict=True):
                    scores = taylor_scores(activation, gradient).double().cpu()
                    if not torch.isfinite(scores).all():
                        raise FloatingPointError(f"nonfinite Taylor importance at {name}")
                    if name not in sums:
                        sums[name] = torch.zeros(classes, scores.shape[-1], dtype=torch.float64)
                    sums[name].index_add_(0, original, scores)
                predictions.append(logits.detach().argmax(-1).cpu())
                losses.append(loss.detach().cpu())
                values.clear()
                del logits, loss, gradients, pixels, activation, gradient
                if progress:
                    progress(min(start + batch_size, len(labels)), len(labels))
        return {"class_score_sums": sums, "class_counts": counts,
                "families": families, "labels": labels,
                "predictions": torch.cat(predictions), "losses": torch.cat(losses)}
    finally:
        for p, required in flags:
            p.requires_grad_(required)
        for module, training in modes:
            module.training = training


def mean_importance(estimate, excluded_class=None):
    counts = estimate["class_counts"].clone()
    if excluded_class is not None and excluded_class < len(counts):
        counts[excluded_class] = 0
    if int(counts.sum()) == 0:
        raise ValueError("importance population is empty")
    return {name: values[counts > 0].sum(0) / counts.sum()
            for name, values in estimate["class_score_sums"].items()}


def compare_importance(clean, triggered):
    if clean.keys() != triggered.keys():
        raise ValueError("clean and triggered channel inventories differ")
    return {name: {"channels": len(clean[name]),
                   **importance_overlap(clean[name], triggered[name])} for name in clean}
