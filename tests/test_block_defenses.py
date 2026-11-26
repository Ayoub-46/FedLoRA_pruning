"""Check ANP update semantics and independent, permanently masked fine-tuning."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from experiments.stage1_pruning_baselines import restore_trainable, trainable_snapshot

from fedlora_attacks.analysis.block_defenses import (
    ANPConfig,
    activation_scores,
    anp_ascent,
    fine_tune,
    fit_anp,
    fraction_mask,
    threshold_mask,
)
from fedlora_attacks.analysis.ims_vit import CLIPBlockMasker
from fedlora_attacks.analysis.mask_data import Population
from test_ims_native import Images, TinyCLIP


def population():
    return Population(
        "image",
        Images(np.random.default_rng(5).normal(size=(6, 3, 4, 4)).astype(np.float32)),
        [0, 1, 2, 0, 1, 2],
        "tiny",
        list(range(6)),
    )


def test_anp_matches_author_noise_step_and_threshold_boundary():
    result = anp_ascent(torch.tensor([0.3, -0.3]), torch.tensor([2.0, -1.0]), 0.4)
    torch.testing.assert_close(result, torch.tensor([0.7, -0.7]))
    torch.testing.assert_close(
        threshold_mask({"a": torch.tensor([0.19, 0.2, 0.21])}, 0.2)["a"],
        torch.tensor([0.0, 0.0, 1.0]),
    )


def test_anp_accumulation_matches_full_batch_and_preserves_weights_flags():
    torch.set_num_threads(2)
    cfg = ANPConfig(steps=3, batch_size=4, microbatch_size=4)
    results = []
    for microbatch in (4, 1):
        model = TinyCLIP()
        next(model.model.parameters()).requires_grad_(False)
        before = {
            n: (p.detach().clone(), p.requires_grad) for n, p in model.model.named_parameters()
        }
        with CLIPBlockMasker(model) as masks:
            scores, history = fit_anp(
                model, masks, population(), "cpu", replace(cfg, microbatch_size=microbatch)
            )
            assert not masks.gates
        for n, p in model.model.named_parameters():
            torch.testing.assert_close(p, before[n][0], rtol=0, atol=0)
            assert p.requires_grad == before[n][1]
        results.append((scores, history))
    for name in results[0][0]:
        torch.testing.assert_close(results[0][0][name], results[1][0][name], atol=3e-5, rtol=3e-5)
    for a, b in zip(results[0][1], results[1][1], strict=True):
        assert a["batch_indices"] == b["batch_indices"]
        assert a["loss"] == pytest.approx(b["loss"], rel=3e-5)


def test_anp_one_update_matches_direct_author_style_reference():
    data = population()
    cfg = ANPConfig(steps=1, batch_size=4, microbatch_size=2)
    reference = TinyCLIP()
    rng = torch.Generator().manual_seed(cfg.seed)
    rows = torch.randint(len(data), (4,), generator=rng).tolist()
    pixels, labels = data.features.take(rows), torch.tensor([data.labels[i] for i in rows])
    with CLIPBlockMasker(reference) as masks:
        params = {n: torch.nn.Parameter(torch.ones(k)) for n, k in masks.sizes.items()}
        noise = {
            n: ((torch.rand(k, generator=rng) * 2 - 1) * cfg.epsilon).requires_grad_()
            for n, k in masks.sizes.items()
        }
        masks.set_soft_gates({n: params[n] + noise[n] for n in params})
        inner = -torch.nn.functional.cross_entropy(reference.image_logits(pixels, "cpu"), labels)
        gradients = torch.autograd.grad(inner, list(noise.values()))
        updated = {
            n: noise[n].detach() - cfg.epsilon * g.sign()
            for n, g in zip(noise, gradients, strict=True)
        }
        optimizer = torch.optim.SGD(params.values(), lr=cfg.lr, momentum=cfg.momentum)
        optimizer.zero_grad()
        masks.set_soft_gates({n: params[n] + updated[n] for n in params})
        robust = torch.nn.functional.cross_entropy(reference.image_logits(pixels, "cpu"), labels)
        masks.set_soft_gates(params)
        clean = torch.nn.functional.cross_entropy(reference.image_logits(pixels, "cpu"), labels)
        (cfg.alpha * clean + (1 - cfg.alpha) * robust).backward()
        optimizer.step()
        expected = {n: p.detach().clamp(0, 1) for n, p in params.items()}
    actual = TinyCLIP()
    with CLIPBlockMasker(actual) as masks:
        scores, _ = fit_anp(actual, masks, data, "cpu", cfg)
    for name in expected:
        torch.testing.assert_close(scores[name], expected[name], rtol=3e-5, atol=3e-5)


def test_fine_pruning_rankings_and_exact_nested_masks():
    model = TinyCLIP()
    with CLIPBlockMasker(model) as masks:
        scores = activation_scores(model, masks, population(), "cpu", batch_size=3)
        other = activation_scores(model, masks, population(), "cpu", batch_size=1)
        for name in scores:
            torch.testing.assert_close(scores[name], other[name])
        small, large = fraction_mask(scores, 0.125), fraction_mask(scores, 0.5)
        assert sum(int((v == 0).sum()) for v in small.values()) == 2
        assert sum(int((v == 0).sum()) for v in large.values()) == 8
        assert all(torch.all(large[n] <= small[n]) for n in scores)


def test_fine_tuning_accumulation_handles_partial_batch_and_fixed_mask():
    torch.set_num_threads(2)
    results = []
    for microbatch in (4, 1):
        model = TinyCLIP()
        for p in model.model.clip.parameters():
            p.requires_grad_(False)
        frozen = {n: p.detach().clone() for n, p in model.model.clip.named_parameters()}
        original = trainable_snapshot(model)
        with CLIPBlockMasker(model) as masks:
            gates = {n: torch.ones(k) for n, k in masks.sizes.items()}
            for value in gates.values():
                value[0] = 0
            masks.set_soft_gates(gates)
            history = fine_tune(
                model,
                population(),
                "cpu",
                epochs=2,
                lr=1e-3,
                batch_size=4,
                microbatch_size=microbatch,
            )
            assert [len(row["batch_indices"]) for row in history] == [4, 2, 4, 2]
            assert all(v[0] == 0 for v in masks.gates.values())
            results.append(trainable_snapshot(model))
            restore_trainable(model, original)
            for n, p in model.model.named_parameters():
                if n in original:
                    torch.testing.assert_close(p, original[n], atol=0, rtol=0)
        for n, p in model.model.clip.named_parameters():
            torch.testing.assert_close(p, frozen[n], atol=0, rtol=0)
    for name in results[0]:
        torch.testing.assert_close(results[0][name], results[1][name], rtol=1e-5, atol=1e-6)
