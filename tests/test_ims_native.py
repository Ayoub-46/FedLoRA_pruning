"""Check intervention semantics, batch accumulation, and class denominators."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel

from fedlora_attacks.analysis.ims_evaluation import defense_damage, summarize_predictions
from fedlora_attacks.analysis.mask_data import Population
from fedlora_attacks.defenses.ims_vit import (
    CLIPBlockMasker,
    IMSViTConfig,
    _agreement,
    fit_ims_vit,
    perturb_normalized_pixels,
)


class Images:
    def __init__(self, array):
        self.array = array

    def take(self, indices):
        return self.array[list(indices)]


class TinyCLIP:
    def __init__(self):
        torch.manual_seed(23)
        self.model = nn.Module()
        self.model.clip = CLIPVisionModel(
            CLIPVisionConfig(
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                image_size=4,
                patch_size=2,
            )
        )
        self.model.head = nn.Linear(8, 3)

    def image_logits(self, pixels, device):
        pixels = torch.as_tensor(pixels, dtype=torch.float32, device=device)
        return self.model.head(self.model.clip(pixel_values=pixels).pooler_output)


def test_confident_disagreement_keeps_nonzero_gradient():
    logits = torch.tensor([[20.0, 0.0]], requires_grad=True)
    loss = _agreement(logits, logits.detach(), disagree=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_block_gate_includes_residual_and_preserves_tuple_tail():
    model = TinyCLIP()
    with CLIPBlockMasker(model) as masks:
        name = next(iter(masks.sizes))
        gates = {n: torch.ones(k, requires_grad=True) for n, k in masks.sizes.items()}
        gates[name] = torch.zeros(masks.sizes[name], requires_grad=True)
        masks.set_soft_gates(gates)
        block = dict(model.model.named_modules())[name]
        out = block(torch.randn(2, 5, 8), None, None, output_attentions=True)
        assert torch.count_nonzero(out[0]) == 0
        assert out[1].shape == (2, 2, 5, 5)
        out[0].sum().backward()
        assert gates[name].grad is not None
        assert gates[name].grad.abs().sum() > 0
    assert not block._forward_hooks


def test_pixel_perturbation_uses_unnormalized_units():
    raw, delta = torch.rand(2, 3, 4, 4), torch.rand(2, 3, 4, 4) / 100
    mean, std = torch.tensor([0.4, 0.5, 0.6]).view(1, 3, 1, 1), [0.2, 0.3, 0.4]
    scale = torch.tensor(std).view(1, 3, 1, 1)
    torch.testing.assert_close(
        perturb_normalized_pixels((raw - mean) / scale, delta, std), (raw + delta - mean) / scale
    )


def test_microbatch_matches_logical_batch_and_never_updates_backbone():
    torch.set_num_threads(2)
    population = Population(
        "image",
        Images(np.random.default_rng(5).normal(size=(8, 3, 4, 4)).astype(np.float32)),
        [0, 1, 2, 0, 1, 2, 0, 1],
        "tiny",
        list(range(8)),
    )
    cfg = IMSViTConfig(init_steps=2, outer_steps=2, inner_steps=2, batch_size=4, microbatch_size=4)
    results = []
    for microbatch in (4, 1):
        model = TinyCLIP()
        before = {n: p.detach().clone() for n, p in model.model.named_parameters()}
        with CLIPBlockMasker(model) as masks:
            native, details = fit_ims_vit(
                model,
                masks,
                population,
                "cpu",
                [0.2, 0.3, 0.4],
                replace(cfg, microbatch_size=microbatch),
            )
            assert masks.gates == {}
        for n, p in model.model.named_parameters():
            torch.testing.assert_close(p, before[n], rtol=0, atol=0)
            assert p.requires_grad
        assert len(details["history"]) == 4
        assert details["history"][-1]["diagnostics"]["pixel_delta_abs_max"] > 0
        results.append((native, details))
    for name in results[0][0]:
        torch.testing.assert_close(results[0][0][name], results[1][0][name], rtol=2e-5, atol=2e-5)
    for first, second in zip(results[0][1]["history"], results[1][1]["history"], strict=True):
        assert first["batch_indices"] == second["batch_indices"]
        assert first["loss"] == pytest.approx(second["loss"], rel=2e-5, abs=2e-5)


def test_classwise_metrics_exclude_target_from_asr_and_keep_denominators():
    labels = [0, 1, 1, 2]
    clean = torch.eye(4)[[0, 1, 0, 2]] * 5
    trigger = torch.eye(4)[[0, 1, 0]] * 5
    result = summarize_predictions(clean, labels, trigger, [1, 2, 3], 0, ["a", "b", "c", "d"])
    assert result["clean_accuracy"] == 0.75
    assert result["asr"] == pytest.approx(2 / 3)
    assert result["per_class"][0]["asr"] is None
    assert result["per_class"][1]["clean_count"] == 2
    assert result["per_class"][1]["clean_accuracy"] == 0.5
    assert result["per_class"][1]["asr"] == 0.5
    assert result["per_class"][3]["clean_accuracy"] is None
    assert result["clean_confusion_matrix"][1] == [1, 1, 0, 0]
    assert defense_damage(result, result)["clean_accuracy_loss_pp"] == 0
    with pytest.raises(ValueError, match="every non-target"):
        summarize_predictions(clean, labels, trigger, [0, 1, 2], 0, ["a", "b", "c", "d"])
