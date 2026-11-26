"""Clean-data pruning baselines adapted to Stage 1's reversible gate coordinates.

The published methods were developed for different layer families. These
functions retain their mask-selection objectives while the caller specifies
the Stage 1 gate family (whole projection, adapter, or adapter plus head).
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from .channel_masks import HEAD, WHOLE, ChannelMasker, Component


def clean_batches(population, size: int, *, seed: int | None = None):
    rows = list(range(len(population)))
    if seed is not None:
        random.Random(seed).shuffle(rows)
    for start in range(0, len(rows), size):
        yield population.subset(rows[start:start + size])


def clean_logits(model, batch, device: str):
    if batch.modality == "image":
        return model.image_logits(batch.features.take(range(len(batch))), device).float()
    return model.logits(batch.features, device).float()


def clean_metrics(model, population, device: str, batch_size: int = 64) -> dict:
    loss_sum = 0.0
    correct = 0
    with torch.no_grad():
        for batch in clean_batches(population, batch_size):
            labels = torch.tensor(batch.labels, dtype=torch.long, device=device)
            logits = clean_logits(model, batch, device)
            if not torch.isfinite(logits).all():
                return {"clean_loss": None, "clean_accuracy": None,
                        "clean_count": len(population), "invalid_nonfinite": True}
            batch_loss = F.cross_entropy(logits, labels, reduction="sum")
            if not torch.isfinite(batch_loss):
                return {"clean_loss": None, "clean_accuracy": None,
                        "clean_count": len(population), "invalid_nonfinite": True}
            loss_sum += float(batch_loss)
            correct += int((logits.argmax(-1) == labels).sum())
    return {"clean_loss": loss_sum / len(population),
            "clean_accuracy": correct / len(population), "clean_count": len(population)}


def fine_pruning_ranking(model, masks: ChannelMasker, population, device: str,
                         batch_size: int = 32) -> list[Component]:
    """Rank ascending mean absolute clean activation at each Stage 1 gate.

    Fine-Pruning used mean activation of ReLU CNN channels. Absolute magnitude
    is the declared adaptation for signed transformer projection outputs.
    """
    sums = {name: torch.zeros(size, dtype=torch.float64)
            for name, size in masks.sizes.items()}
    counts = {name: 0 for name in masks.sizes}

    def probe(name, value):
        reduction = tuple(range(value.ndim - 1))
        sums[name] += value.detach().float().abs().sum(dim=reduction).cpu().double()
        counts[name] += value.numel() // value.shape[-1]

    masks.set_zeros([])
    masks.set_activation_probe(probe)
    try:
        with torch.no_grad():
            for batch in clean_batches(population, batch_size):
                clean_logits(model, batch, device)
    finally:
        masks.set_activation_probe(None)
    ranked = []
    for name in sums:
        if counts[name] == 0:
            raise ValueError(f"no clean activations captured for {name}")
        values = sums[name] / counts[name]
        ranked.extend((float(value), name, index)
                      for index, value in enumerate(values))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [Component(name, channel) for _, name, channel in ranked]


def _bias_vectors(masks: ChannelMasker, device: str) -> dict[str, torch.Tensor]:
    result = {}
    for name, size in masks.sizes.items():
        if name == HEAD or masks.setting != WHOLE:
            bias = None
        else:
            module = masks.modules[name]
            layer = module.get_base_layer() if hasattr(module, "get_base_layer") else module
            bias = getattr(layer, "bias", None)
        result[name] = (torch.zeros(size, device=device) if bias is None
                        else bias.detach().float().to(device))
    return result


def anp_ranking(model, masks: ChannelMasker, population, device: str, *,
                steps: int = 1000, batch_size: int = 32, alpha: float = 0.2,
                epsilon: float = 0.4, lr: float = 0.01, seed: int = 42) -> list[Component]:
    """ANP's clean/adversarial-neuron min-max mask optimization.

    One-step adversarial perturbations scale gate outputs. Where a frozen
    projection bias exists, an additional perturbation scales that bias.
    No model parameter is updated during mask discovery.
    """
    if steps <= 0 or not 0 <= alpha <= 1 or epsilon <= 0:
        raise ValueError("invalid ANP hyperparameters")
    params = {name: torch.nn.Parameter(torch.ones(size, device=device))
              for name, size in masks.sizes.items()}
    optimizer = torch.optim.Adam(params.values(), lr=lr)
    bias = _bias_vectors(masks, device)
    batches = list(clean_batches(population, batch_size, seed=seed))
    torch.manual_seed(seed)
    model.model.eval()
    for step in range(steps):
        model.model.zero_grad(set_to_none=True)
        batch = batches[step % len(batches)]
        labels = torch.tensor(batch.labels, dtype=torch.long, device=device)
        delta0 = {name: (torch.rand_like(value) * 2 - 1) * epsilon
                  for name, value in params.items()}
        xi0 = {name: (torch.rand_like(value) * 2 - 1) * epsilon
               for name, value in params.items()}
        for value in (*delta0.values(), *xi0.values()):
            value.requires_grad_(True)
        masks.set_soft_gates({name: params[name] + delta0[name] for name in params},
                             {name: xi0[name] * bias[name] for name in params})
        inner = F.cross_entropy(clean_logits(model, batch, device), labels)
        variables = list(delta0.values()) + list(xi0.values())
        gradients = torch.autograd.grad(inner, variables, allow_unused=True)
        adversarial_delta = {}
        adversarial_xi = {}
        for index, name in enumerate(params):
            grad = gradients[index]
            adversarial_delta[name] = (delta0[name].detach() + epsilon *
                                       (torch.zeros_like(delta0[name]) if grad is None
                                        else grad.sign())).clamp(-epsilon, epsilon)
            grad_xi = gradients[index + len(params)]
            adversarial_xi[name] = (xi0[name].detach() + epsilon *
                                    (torch.zeros_like(xi0[name]) if grad_xi is None
                                     else grad_xi.sign())).clamp(-epsilon, epsilon)
        optimizer.zero_grad(set_to_none=True)
        masks.set_soft_gates(dict(params))
        clean = F.cross_entropy(clean_logits(model, batch, device), labels)
        masks.set_soft_gates({name: params[name] + adversarial_delta[name]
                              for name in params},
                             {name: adversarial_xi[name] * bias[name] for name in params})
        robust = F.cross_entropy(clean_logits(model, batch, device), labels)
        (alpha * clean + (1 - alpha) * robust).backward()
        optimizer.step()
        with torch.no_grad():
            for value in params.values():
                value.clamp_(0, 1)
    masks.set_zeros([])
    ranked = [(float(value), name, index)
              for name, vector in params.items()
              for index, value in enumerate(vector.detach().cpu())]
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [Component(name, channel) for _, name, channel in ranked]


def ims_masks(a: dict[str, torch.Tensor], s: dict[str, torch.Tensor],
              sharpness: float) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    kept = {}
    inverse = {}
    for name in a:
        q = torch.sigmoid(sharpness * (a[name] - 0.5))
        kept[name] = q + s[name] * (1 - q)
        inverse[name] = (1 - q) + s[name] * q
    return kept, inverse


def _agreement(left: torch.Tensor, right: torch.Tensor, disagree: bool = False):
    dot = (left.softmax(-1) * right.softmax(-1)).sum(-1)
    return -(1 - dot if disagree else dot).clamp_min(1e-6).log().mean()


def ims_ranking(model, masks: ChannelMasker, population, device: str, *,
                init_steps: int = 100, outer_steps: int = 200, inner_steps: int = 3,
                batch_size: int = 16, lr: float = 0.01, epsilon: float = 1.0,
                sharpness: float = 20.0, sparsity: float = 10.0,
                seed: int = 42) -> tuple[list[Component], dict[str, torch.Tensor]]:
    """IMS bilevel selection/inverse-mask objective on clean EuroSAT images.

    The paper's CNN mask is applied to Stage 1 output gates here. Perturbation
    epsilon is measured in the cached CLIP input tensor's normalized units.
    The returned native soft mask is retained alongside a hard-mask ranking.
    """
    if population.modality != "image" or init_steps <= 0 or outer_steps <= 0:
        raise ValueError("IMS requires images and positive optimization steps")
    torch.manual_seed(seed)
    a = {name: torch.nn.Parameter(torch.full((size,), 0.5, device=device)
                                   + 0.01 * torch.randn(size, device=device))
         for name, size in masks.sizes.items()}
    s = {name: torch.nn.Parameter(torch.ones(size, device=device))
         for name, size in masks.sizes.items()}
    optimizer = torch.optim.AdamW([*a.values(), *s.values()], lr=lr, weight_decay=0)
    batches = list(clean_batches(population, batch_size, seed=seed))

    def clamp_parameters():
        with torch.no_grad():
            for value in (*a.values(), *s.values()):
                value.clamp_(0, 1)

    def image_logits(pixels, gates=None):
        if gates is None:
            masks.set_zeros([])
        else:
            masks.set_soft_gates(gates)
        return model.image_logits(pixels, device).float()

    def get_pixels(batch):
        return torch.as_tensor(batch.features.take(range(len(batch))),
                               dtype=torch.float32, device=device)

    model.model.eval()
    for step in range(init_steps):
        model.model.zero_grad(set_to_none=True)
        pixels = get_pixels(batches[step % len(batches)])
        with torch.no_grad():
            original = image_logits(pixels).detach()
        kept, inverse = ims_masks(a, s, sharpness)
        optimizer.zero_grad(set_to_none=True)
        objective = (_agreement(image_logits(pixels, kept), original)
                     + _agreement(image_logits(pixels, inverse), original, True))
        objective.backward()
        optimizer.step()
        clamp_parameters()

    for step in range(outer_steps):
        model.model.zero_grad(set_to_none=True)
        pixels = get_pixels(batches[step % len(batches)])
        with torch.no_grad():
            original = image_logits(pixels).detach()
        perturbation = torch.nn.Parameter(torch.zeros_like(pixels))
        inner_optimizer = torch.optim.AdamW([perturbation], lr=lr, weight_decay=0)
        for _ in range(inner_steps):
            inner_optimizer.zero_grad(set_to_none=True)
            _, inverse = ims_masks({n: v.detach() for n, v in a.items()},
                                   {n: v.detach() for n, v in s.items()}, sharpness)
            altered = pixels + perturbation
            unmasked = image_logits(altered)
            inverse_logits = image_logits(altered, inverse)
            inner_loss = (_agreement(unmasked, original, True)
                          + _agreement(unmasked, inverse_logits))
            (gradient,) = torch.autograd.grad(inner_loss, perturbation)
            perturbation.grad = gradient
            inner_optimizer.step()
            with torch.no_grad():
                perturbation.clamp_(-epsilon, epsilon)
        altered = (pixels + perturbation.detach()).detach()
        with torch.no_grad():
            altered_unmasked = image_logits(altered).detach()
        kept, inverse = ims_masks(a, s, sharpness)
        optimizer.zero_grad(set_to_none=True)
        penalty = sparsity * (step + 1) / outer_steps
        objective = (
            _agreement(image_logits(pixels, kept), original)
            + _agreement(image_logits(altered, kept), original)
            + _agreement(image_logits(altered, inverse), original, True)
            + _agreement(altered_unmasked, image_logits(altered, inverse))
            + _agreement(image_logits(pixels, inverse), original, True)
            + penalty * torch.cat(list(s.values())).mean()
        )
        objective.backward()
        optimizer.step()
        clamp_parameters()
    native, _ = ims_masks({n: v.detach() for n, v in a.items()},
                          {n: v.detach() for n, v in s.items()}, sharpness)
    masks.set_zeros([])
    ranked = [(float(value), name, index)
              for name, vector in native.items()
              for index, value in enumerate(vector.cpu())]
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [Component(name, channel) for _, name, channel in ranked], {
        name: value.detach().cpu() for name, value in native.items()}
