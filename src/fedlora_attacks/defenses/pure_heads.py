"""PURE defense: BERT head pruning hooks and clean [CLS] attention statistics."""

from __future__ import annotations

import torch
from transformers.models.bert.modeling_bert import BertSelfAttention


class BertHeadMasker:
    def __init__(self, model):
        modules = [(name, module) for name, module in model.model.named_modules()
                   if isinstance(module, BertSelfAttention)]
        modules.sort(key=lambda item: int(item[0].split(".layer.")[1].split(".")[0]))
        if not modules:
            raise ValueError("PURE requires a BERT self-attention stack")
        self.modules = modules
        self.counts = [module.num_attention_heads for _, module in modules]
        self.pruned: set[tuple[int, int]] = set()
        self.handles = [module.register_forward_hook(self._hook(layer))
                        for layer, (_, module) in enumerate(modules)]

    def _hook(self, layer):
        def hook(module, inputs, output):
            selected = [head for head in range(self.counts[layer])
                        if (layer, head) in self.pruned]
            if not selected:
                return output
            context = output[0]
            head_width = module.attention_head_size
            gate = torch.ones(context.shape[-1], device=context.device, dtype=context.dtype)
            for head in selected:
                gate[head * head_width:(head + 1) * head_width] = 0
            return (context * gate, *output[1:])
        return hook

    def set_pruned(self, heads):
        new = {(int(layer), int(head)) for layer, head in heads}
        for layer, head in new:
            if not 0 <= layer < len(self.counts) or not 0 <= head < self.counts[layer]:
                raise ValueError(f"ineligible attention head {(layer, head)}")
        self.pruned = new

    def close(self):
        self.pruned = set()
        for handle in self.handles:
            handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def attention_variances(model, population, device: str, batch_size: int = 16):
    """Mean within-example variance of valid [CLS] attention probabilities."""
    from .pruning_baselines import clean_batches

    sums = None
    count = 0
    model.model.eval()
    with torch.no_grad():
        for batch in clean_batches(population, batch_size):
            encoded = model.encode(batch.features, device)
            output = model.model(**encoded, output_attentions=True)
            if output.attentions is None:
                raise RuntimeError("BERT did not return attention probabilities")
            lengths = encoded["attention_mask"].sum(-1).tolist()
            layer_values = []
            for attention in output.attentions:
                values = attention.float()[:, :, 0, :]
                variances = torch.stack([
                    values[row, :, :int(length)].var(dim=-1, unbiased=False)
                    for row, length in enumerate(lengths)
                ])
                layer_values.append(variances.sum(0).cpu().double())
            if sums is None:
                sums = layer_values
            else:
                for layer in range(len(sums)):
                    sums[layer] += layer_values[layer]
            count += len(batch)
    return [vector / count for vector in sums]


def attention_norm_penalty(attentions, attention_mask, pruned, coefficients):
    """PURE's layer-weighted L2 norm over surviving [CLS] attention heads."""
    terms = []
    valid = attention_mask[:, None, :].to(dtype=torch.float32)
    for layer, attention in enumerate(attentions):
        cls_attention = attention.float()[:, :, 0, :] * valid
        norms = cls_attention.square().sum(-1).sqrt()
        kept = torch.tensor([head not in {h for l, h in pruned if l == layer}
                             for head in range(norms.shape[1])],
                            dtype=torch.bool, device=norms.device)
        if kept.any():
            terms.append(float(coefficients[layer]) * norms[:, kept].sum(-1).mean())
    return sum(terms) if terms else torch.zeros((), device=attention_mask.device)
