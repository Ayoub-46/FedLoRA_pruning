"""Attack hooks and the text classification backdoor baseline."""

from .a3fl import ImageA3FLAttack, ImageA3FLConfig
from .base import Attack, AttackConfig, BaseAttack, NoAttack, build_attack
from .centroid_overlap import ImageCentroidOverlapAttack, ImageCentroidOverlapConfig
from .dependence import (
    DependenceAttack,
    DependenceConfig,
    ImageDependenceAttack,
    ImageDependenceConfig,
)
from .image_neurotoxin import ImageNeurotoxinAttack, ImageNeurotoxinConfig
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .neurotoxin import NeurotoxinAttack, NeurotoxinConfig
from .saliency_centroid import ImageSaliencyCentroidAttack, ImageSaliencyCentroidConfig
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
    "ImageCentroidOverlapAttack",
    "ImageCentroidOverlapConfig",
    "ImageSaliencyCentroidAttack",
    "ImageSaliencyCentroidConfig",
    "ImageA3FLAttack",
    "ImageA3FLConfig",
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
    "ImagePatchBackdoorAttack",
    "ImagePatchConfig",
    "ImageNeurotoxinAttack",
    "ImageNeurotoxinConfig",
    "SharedNecessityAttack",
    "SharedNecessityConfig",
    "ImageSharedNecessityAttack",
    "ImageSharedNecessityConfig",
    "SaliencyNecessityAttack",
    "SaliencyNecessityConfig",
    "ImageSaliencyNecessityAttack",
    "ImageSaliencyNecessityConfig",
]
