"""Reversible output-channel gates for checkpoint defenses and attack diagnostics.

Whole-model gates multiply an eligible projection's entire output, including
its bias. Adapter gates multiply only the LoRA contribution. Classifier gates
multiply the input features to the final class scores, preserving all classes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn
from peft.tuners.lora import LoraLayer

from fedlora_attacks.models.clip_head import CLIPZeroShotClassifier


WHOLE = "whole_model"
ADAPTER = "adapter_only"
ADAPTER_HEAD = "adapter_and_head"
SETTINGS = (WHOLE, ADAPTER, ADAPTER_HEAD)
HEAD = "__classifier_input__"


@dataclass(frozen=True, order=True)
class Component:
    module: str
    channel: int

    def to_json(self) -> dict:
        return {"module": self.module, "channel": self.channel}


def _is_backbone_projection(name: str) -> bool:
    return (
        ".bert.encoder.layer." in name
        or ".bert.pooler.dense" in name
        or ".vision_model.encoder.layers." in name
        or name.endswith(".visual_projection")
    ) and ".text_model." not in name


class ChannelMasker:
    """Install reversible diagnostic hooks without modifying model parameters."""

    def __init__(self, model, setting: str):
        if setting not in SETTINGS:
            raise ValueError(f"unknown mask setting: {setting}")
        self.model = model
        self.setting = setting
        self.handles = []
        self.zeros: dict[str, set[int]] = {}
        self.soft_gates: dict[str, torch.Tensor] = {}
        self.soft_shifts: dict[str, torch.Tensor] = {}
        self.activation_probe = None
        self.modules: dict[str, nn.Module] = {}
        self.sizes: dict[str, int] = {}
        self.head_size = 0
        self.head_module = None
        self.clip_classifier = None
        named = dict(model.model.named_modules())
        lora_names = {
            name for name, module in named.items() if isinstance(module, LoraLayer)
            and _is_backbone_projection(name)
        }
        if not lora_names:
            raise ValueError("no LoRA backbone projections found")
        for name in sorted(lora_names):
            layer = named[name]
            self.modules[name] = layer
            self.sizes[name] = int(layer.get_base_layer().out_features)
            self.handles.append(layer.register_forward_hook(self._projection_hook(name, True)))
        if setting == WHOLE:
            for name, module in named.items():
                if (
                    name not in lora_names
                    and isinstance(module, nn.Linear)
                    and _is_backbone_projection(name)
                    and not any(name.startswith(parent + ".") for parent in lora_names)
                ):
                    self.modules[name] = module
                    self.sizes[name] = int(module.out_features)
                    self.handles.append(module.register_forward_hook(
                        self._projection_hook(name, False)))
        if setting in (WHOLE, ADAPTER_HEAD):
            self._install_head(named)

    def _install_head(self, named: dict[str, nn.Module]) -> None:
        clip_heads = [module for module in named.values()
                      if isinstance(module, CLIPZeroShotClassifier)]
        if len(clip_heads) == 1:
            self.clip_classifier = clip_heads[0]
            self.head_size = int(self.clip_classifier.head.shape[1])
        elif len(clip_heads) > 1:
            raise ValueError("ambiguous CLIP classifier modules")
        else:
            head_parameters = set(self.model.get_head_state())
            candidates = [(name, module) for name, module in named.items()
                          if isinstance(module, nn.Linear)
                          and name + ".weight" in head_parameters
                          and "classifier" in name]
            if len(candidates) != 1:
                raise ValueError(f"expected one active affine classifier, got {candidates}")
            _, self.head_module = candidates[0]
            self.head_size = int(self.head_module.in_features)
            self.handles.append(self.head_module.register_forward_pre_hook(self._head_hook))
        self.sizes[HEAD] = self.head_size

    def _gate(self, name: str, size: int, reference: torch.Tensor) -> torch.Tensor | None:
        if name in self.soft_gates:
            return self.soft_gates[name].to(device=reference.device, dtype=reference.dtype)
        zeros = self.zeros.get(name)
        if not zeros:
            return None
        gate = torch.ones(size, dtype=reference.dtype, device=reference.device)
        gate[list(zeros)] = 0
        return gate

    def _projection_hook(self, name: str, adapted: bool):
        def hook(module, inputs, output):
            if self.activation_probe is not None:
                value = output if self.setting == WHOLE else output - module.get_base_layer()(inputs[0])
                self.activation_probe(name, value)
            gate = self._gate(name, self.sizes[name], output)
            if gate is None:
                return output
            shift = self.soft_shifts.get(name)
            if shift is not None:
                shift = shift.to(device=output.device, dtype=output.dtype)
            if self.setting == WHOLE:
                return output * gate if shift is None else output * gate + shift
            if not adapted:
                raise RuntimeError("nonadapted module in adapter-only setting")
            base = module.get_base_layer()(inputs[0])
            result = base + (output - base) * gate
            return result if shift is None else result + shift
        return hook

    def _head_hook(self, module, inputs):
        if self.activation_probe is not None:
            self.activation_probe(HEAD, inputs[0])
        gate = self._gate(HEAD, self.head_size, inputs[0])
        if gate is None:
            return None
        result = inputs[0] * gate
        shift = self.soft_shifts.get(HEAD)
        if shift is not None:
            result = result + shift.to(device=result.device, dtype=result.dtype)
        return (result, *inputs[1:])

    def set_zeros(self, components: Iterable[Component]) -> None:
        self.soft_gates = {}
        self.soft_shifts = {}
        zeros: dict[str, set[int]] = {}
        for component in components:
            size = self.sizes.get(component.module)
            if size is None or not 0 <= component.channel < size:
                raise ValueError(f"ineligible component: {component}")
            zeros.setdefault(component.module, set()).add(component.channel)
        self.zeros = zeros
        self._sync_clip_gate()

    def set_soft_ones(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        """Differentiable all-one gates for a bounded first-order screen."""
        self.zeros = {}
        self.soft_shifts = {}
        self.soft_gates = {
            name: torch.ones(size, dtype=torch.float32, device=device,
                             requires_grad=True)
            for name, size in self.sizes.items()
        }
        self._sync_clip_gate()
        return self.soft_gates

    def set_soft_gates(self, gates: dict[str, torch.Tensor],
                       shifts: dict[str, torch.Tensor] | None = None) -> None:
        if set(gates) != set(self.sizes):
            raise ValueError("soft gates must cover every eligible location")
        if shifts is not None and set(shifts) != set(self.sizes):
            raise ValueError("soft shifts must cover every eligible location")
        for name, gate in gates.items():
            if gate.ndim != 1 or gate.numel() != self.sizes[name]:
                raise ValueError(f"invalid soft gate shape at {name}")
        self.zeros = {}
        self.soft_gates = gates
        self.soft_shifts = shifts or {}
        self._sync_clip_gate()

    def _sync_clip_gate(self) -> None:
        if self.clip_classifier is not None:
            # These are transient tensors owned by the masker, not trainable
            # classifier parameters. Assigning a Parameter through nn.Module's
            # normal __setattr__ would register it, then reject a later Tensor.
            def transient(name, value):
                self.clip_classifier._parameters.pop(name, None)
                self.clip_classifier.__dict__[name] = value

            transient("_stage1_head_feature_probe", self.activation_probe)
            if HEAD in self.soft_gates:
                transient("_stage1_head_feature_gate", self.soft_gates[HEAD])
                transient("_stage1_head_feature_shift", self.soft_shifts.get(HEAD))
            elif HEAD in self.zeros:
                gate = torch.ones(self.head_size)
                gate[list(self.zeros[HEAD])] = 0
                transient("_stage1_head_feature_gate", gate)
                transient("_stage1_head_feature_shift", None)
            else:
                transient("_stage1_head_feature_gate", None)
                transient("_stage1_head_feature_shift", None)

    def set_activation_probe(self, probe) -> None:
        self.activation_probe = probe
        self._sync_clip_gate()

    def all_components(self) -> list[Component]:
        return [Component(name, i) for name, size in sorted(self.sizes.items())
                for i in range(size)]

    def describe(self) -> dict:
        return {
            "setting": self.setting,
            "gate_locations": dict(sorted(self.sizes.items())),
            "bias_rule": "whole-model projection bias gated; adapter-only base bias retained; final classifier bias retained",
            "excluded": ["embeddings", "normalization", "residual identity", "CLIP text tower"],
        }

    def close(self) -> None:
        self.set_zeros([])
        self.set_activation_probe(None)
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
