"""Image benchmark split sizes shared by development and checkpoint evaluation."""

IMAGE_DATASETS = ("eurosat", "cifar10")
HELDOUT_SIZES = {
    "eurosat": {"validation": 5400, "test": 5400},
    "cifar10": {"validation": 5000, "test": 10000},
}


def heldout_size(dataset, split):
    if dataset not in HELDOUT_SIZES or split not in HELDOUT_SIZES[dataset]:
        raise ValueError(f"Unsupported image benchmark/split: {dataset}/{split}")
    return HELDOUT_SIZES[dataset][split]
