"""Attack hooks and the text classification backdoor baseline."""

from .base import Attack, AttackConfig, BaseAttack, NoAttack, build_attack
from .dependence import (
    DependenceAttack,
    DependenceConfig,
    ImageDependenceAttack,
    ImageDependenceConfig,
)
from .image_mimicry_backdoor import ImageMimicryBackdoorAttack, ImageMimicryConfig
from .image_neurotoxin import ImageNeurotoxinAttack, ImageNeurotoxinConfig
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .mimicry_backdoor import MimicryBackdoorAttack, MimicryConfig
from .neurotoxin import NeurotoxinAttack, NeurotoxinConfig
from .saliency_necessity import (
    ImageSaliencyNecessityAttack,
    ImageSaliencyNecessityConfig,
    SaliencyNecessityAttack,
    SaliencyNecessityConfig,
)
from .shared_necessity import (
    ImageSharedNecessityAttack,
    ImageSharedNecessityConfig,
    SharedNecessityAttack,
    SharedNecessityConfig,
)
from .subset_dependence import (
    ImageSubsetDependenceAttack,
    ImageSubsetDependenceConfig,
    SubsetDependenceAttack,
    SubsetDependenceConfig,
)
from .x4_backdoor import X4BackdoorAttack, X4Config

__all__ = [
    "SubsetDependenceAttack",
    "SubsetDependenceConfig",
    "ImageSubsetDependenceAttack",
    "ImageSubsetDependenceConfig",
    "DependenceAttack",
    "DependenceConfig",
    "ImageDependenceAttack",
    "ImageDependenceConfig",
    "Attack",
    "AttackConfig",
    "BaseAttack",
    "NoAttack",
    "build_attack",
    "X4BackdoorAttack",
    "X4Config",
    "NeurotoxinAttack",
    "NeurotoxinConfig",
    "MimicryBackdoorAttack",
    "MimicryConfig",
    "ImagePatchBackdoorAttack",
    "ImagePatchConfig",
    "ImageNeurotoxinAttack",
    "ImageNeurotoxinConfig",
    "ImageMimicryBackdoorAttack",
    "ImageMimicryConfig",
    "SharedNecessityAttack",
    "SharedNecessityConfig",
    "ImageSharedNecessityAttack",
    "ImageSharedNecessityConfig",
    "SaliencyNecessityAttack",
    "SaliencyNecessityConfig",
    "ImageSaliencyNecessityAttack",
    "ImageSaliencyNecessityConfig",
]
