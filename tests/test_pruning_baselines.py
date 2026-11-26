"""Checks for the new transformer pruning adaptations and clean-only selection."""

import torch
from experiments.stage1_pruning_baselines import choose_by_clean_budget

from fedlora_attacks.analysis.mask_data import Population
from fedlora_attacks.data.tokenization import SimpleTokenizer
from fedlora_attacks.defenses.channel_masks import HEAD, WHOLE, ChannelMasker
from fedlora_attacks.defenses.pruning_baselines import (
    anp_ranking,
    clean_metrics,
    fine_pruning_ranking,
    ims_masks,
)
from fedlora_attacks.defenses.pure_heads import BertHeadMasker, attention_variances
from fedlora_attacks.models.lora_wrapper import ModelSpec, build_lora_model


def _tiny_model():
    torch.manual_seed(9)
    tokenizer = SimpleTokenizer(["[PAD]", "[UNK]", "red", "blue", "green"])
    spec = ModelSpec(kind="tiny_bert", hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32,
                     lora_r=2, lora_alpha=4, target_modules=("query", "value"))
    model = build_lora_model(spec, tokenizer, 2, max_length=12)
    model.model.eval()
    population = Population("text", ["red blue", "green blue", "red green", "blue red"],
                            [0, 1, 0, 1], "tiny", [0, 1, 2, 3])
    return model, population


def test_clean_budget_selection_never_reads_asr():
    baseline = {"clean_accuracy": 0.9}
    points = [
        {"masked_count": 0, "components": [],
         "clean": {"clean_accuracy": 0.9, "clean_loss": 0.5}, "asr": 0.1},
        {"masked_count": 2, "components": [1, 2],
         "clean": {"clean_accuracy": 0.895, "clean_loss": 0.6}, "asr": 1.0},
        {"masked_count": 3, "components": [1, 2, 3],
         "clean": {"clean_accuracy": 0.87, "clean_loss": 0.4}, "asr": 0.0},
    ]
    assert choose_by_clean_budget(points, baseline)["1"] == [1, 2]


def test_nonfinite_candidate_is_ineligible():
    class BrokenModel:
        def logits(self, texts, device):
            return torch.full((len(texts), 2), float("nan"))

    population = Population("text", ["red"], [0], "tiny", [0])
    invalid = clean_metrics(BrokenModel(), population, "cpu")
    assert invalid["clean_accuracy"] is None
    points = [{"masked_count": 0, "components": [],
               "clean": {"clean_accuracy": 1.0, "clean_loss": 0.1}},
              {"masked_count": 1, "components": [1], "clean": invalid}]
    assert choose_by_clean_budget(points, {"clean_accuracy": 1.0})["5"] == []


def test_fp_and_anp_rank_same_eligible_gate_inventory_without_weight_updates():
    torch.set_num_threads(2)
    model, population = _tiny_model()
    before = {n: p.detach().clone() for n, p in model.model.named_parameters()}
    with ChannelMasker(model, WHOLE) as masks:
        expected = set(masks.all_components())
        fp = fine_pruning_ranking(model, masks, population, "cpu", batch_size=2)
        anp = anp_ranking(model, masks, population, "cpu", steps=2, batch_size=2)
        assert set(fp) == expected == set(anp)
    for name, parameter in model.model.named_parameters():
        torch.testing.assert_close(parameter, before[name])


def test_ims_shared_components_survive_both_masks():
    a = {"x": torch.tensor([0.1, 0.9])}
    selected = {"x": torch.zeros(2)}
    shared = {"x": torch.ones(2)}
    kept, inverse = ims_masks(a, selected, 20)
    torch.testing.assert_close(kept["x"] + inverse["x"], torch.ones(2))
    kept, inverse = ims_masks(a, shared, 20)
    torch.testing.assert_close(kept["x"], torch.ones(2))
    torch.testing.assert_close(inverse["x"], torch.ones(2))


def test_clip_transient_gate_can_switch_from_parameter_to_tensor():
    masker = object.__new__(ChannelMasker)
    masker.clip_classifier = torch.nn.Module()
    masker.activation_probe = None
    masker.soft_shifts = {}
    masker.soft_gates = {HEAD: torch.nn.Parameter(torch.ones(2))}
    masker.zeros = {}
    masker.head_size = 2
    masker._sync_clip_gate()
    assert "_stage1_head_feature_gate" not in masker.clip_classifier._parameters
    masker.soft_gates = {HEAD: torch.ones(2) * 0.5}
    masker._sync_clip_gate()
    torch.testing.assert_close(masker.clip_classifier._stage1_head_feature_gate,
                               torch.full((2,), 0.5))
    assert not list(masker.clip_classifier.parameters())


def test_pure_head_hook_and_clean_attention_variance():
    torch.set_num_threads(2)
    model, population = _tiny_model()
    baseline = model.logits(population.features, "cpu").detach()
    with BertHeadMasker(model) as heads:
        variance = attention_variances(model, population, "cpu", batch_size=2)
        assert len(variance) == 1 and variance[0].shape == (2,)
        heads.set_pruned([[0, 0]])
        changed = model.logits(population.features, "cpu").detach()
        assert not torch.allclose(changed, baseline)
    torch.testing.assert_close(model.logits(population.features, "cpu"), baseline)
