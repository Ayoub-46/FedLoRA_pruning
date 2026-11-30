"""Official CIFAR-10 with fixed stratified validation and reusable CLIP pixel caches."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eurosat import (
    CLIP_MODEL,
    IMAGE_SIZE,
    PixelView,
    build_pixel_cache,
    cache_key,
    cache_paths,
    clip_pixel_fn,
    load_pixel_cache,
    subsample_order,
)

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
)
CIFAR10_SPLIT_SIZES = {"train": 45000, "validation": 5000, "test": 10000}
CIFAR10_SPLIT_SEED = 12345
CIFAR10_ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR10_PROTOCOL = "official-cifar10-stratified-45000-5000-v1"


def train_validation_indices(labels, *, seed=CIFAR10_SPLIT_SEED, per_class=500):
    """Split official training rows independently of run/client/subsample seeds."""
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    training, validation = [], []
    if labels.ndim != 1 or set(labels.tolist()) != set(range(10)) or per_class < 1:
        raise ValueError("CIFAR-10 splitting requires all ten labels and positive per_class")
    for cls in range(10):
        rows = np.flatnonzero(labels == cls)
        if len(rows) <= per_class:
            raise ValueError(f"Not enough training examples for CIFAR-10 class {cls}")
        rng.shuffle(rows)
        validation.extend(rows[:per_class].tolist())
        training.extend(rows[per_class:].tolist())
    return np.asarray(sorted(training)), np.asarray(sorted(validation))


def verify_dataset(dataset, *, training):
    expected_size = 50000 if training else 10000
    per_class = 5000 if training else 1000
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if tuple(dataset.classes) != CIFAR10_CLASSES:
        raise ValueError("CIFAR-10 class order differs from the official vocabulary")
    if (len(dataset) != expected_size or labels.shape != (expected_size,)
            or (labels < 0).any() or (labels >= 10).any()
            or not np.array_equal(np.bincount(labels, minlength=10), [per_class] * 10)):
        raise ValueError("CIFAR-10 split size or class counts differ from the official dataset")


@dataclass(frozen=True, eq=False)
class CIFAR10Splits:
    train_pixels: PixelView
    train_labels: list[int]
    test_pixels: PixelView
    test_labels: list[int]
    class_names: tuple[str, ...] = CIFAR10_CLASSES
    cache_key_train: str = ""
    cache_key_test: str = ""
    heldout_split: str = "test"
    split_protocol: str = CIFAR10_PROTOCOL

    def __post_init__(self):
        if (len(self.train_pixels) != len(self.train_labels)
                or len(self.test_pixels) != len(self.test_labels)):
            raise ValueError("CIFAR-10 pixel views and labels must have matching lengths")
        if self.heldout_split not in ("validation", "test"):
            raise ValueError("CIFAR-10 heldout_split must be validation or test")


def default_cache_root():
    return Path(os.environ.get("CIFAR10_CACHE_DIR", ".cifar10_cache"))


def _pixel_cache(dataset, source_split, processor, root, image_size):
    from transformers import __version__ as transformers_version

    configuration = processor.to_dict() if hasattr(processor, "to_dict") else repr(processor)
    processor_digest = hashlib.sha256(json.dumps(
        configuration, sort_keys=True, default=str).encode()).hexdigest()[:16]
    key = cache_key(
        dataset="torchvision/CIFAR10", revision=CIFAR10_ARCHIVE_MD5,
        split=source_split, image_size=image_size,
        processor_revision=f"transformers-{transformers_version}-{processor_digest}",
    )
    binary, metadata = cache_paths(root, key, source_split)
    root.mkdir(parents=True, exist_ok=True)
    # Several experiment seeds may share these large preprocessing artifacts.
    with metadata.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        array = load_pixel_cache(binary, metadata, len(dataset))
        if array is not None and array.shape != (len(dataset), 3, image_size, image_size):
            raise ValueError("CIFAR-10 cache shape differs from the configured CLIP input")
        if array is None:
            array = build_pixel_cache(
                lambda a, b: [dataset[i][0] for i in range(a, b)], len(dataset),
                clip_pixel_fn(processor), binary, metadata, image_size=image_size, key=key,
            )
    return array, key


def load_cifar10(num_train, num_test, seed, *, heldout_split="test", cache_root=None,
                 processor=None, image_size=IMAGE_SIZE, download=None, dataset_factory=None):
    """Use official train/test files; validation never reads the official test split.

    Torchvision verifies archive/file checksums. Downloads default off when the
    common Slurm HF_HUB_OFFLINE setting is enabled. Set CIFAR10_DOWNLOAD=1 or
    pass download=True explicitly during setup. All triggers are stamped later,
    in the already resized and normalized image coordinates.
    """
    if heldout_split not in ("validation", "test"):
        raise ValueError("CIFAR-10 heldout_split must be validation or test")
    for name, limit, maximum in (("num_train", num_train, 45000),
                                 ("num_test", num_test, CIFAR10_SPLIT_SIZES[heldout_split])):
        if limit is not None and (isinstance(limit, bool)
                                  or not isinstance(limit, int | np.integer)
                                  or not 1 <= limit <= maximum):
            raise ValueError(f"{name} must be positive and at most {maximum}")
    root = Path(cache_root) if cache_root is not None else default_cache_root()
    if dataset_factory is None:
        from torchvision.datasets import CIFAR10

        dataset_factory = CIFAR10
    if download is None:
        default = "0" if os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("1", "true") else "1"
        download = os.environ.get("CIFAR10_DOWNLOAD", default).lower() in ("1", "true")
    training = dataset_factory(root=str(root / "raw"), train=True, download=download)
    verify_dataset(training, training=True)
    train_rows, validation_rows = train_validation_indices(training.targets)
    if processor is None:
        from transformers import CLIPImageProcessor

        processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
    train_array, train_key = _pixel_cache(training, "official_train", processor, root, image_size)
    selected_train = train_rows[subsample_order(len(train_rows), num_train, seed)]
    if heldout_split == "validation":
        selected_test = validation_rows[subsample_order(len(validation_rows), num_test, seed)]
        heldout_array, test_key, labels = train_array, train_key, training.targets
    else:
        test = dataset_factory(root=str(root / "raw"), train=False, download=download)
        verify_dataset(test, training=False)
        heldout_array, test_key = _pixel_cache(test, "official_test", processor, root, image_size)
        selected_test = subsample_order(len(test), num_test, seed)
        labels = test.targets
    return CIFAR10Splits(
        PixelView(train_array, selected_train), [int(training.targets[i]) for i in selected_train],
        PixelView(heldout_array, selected_test), [int(labels[i]) for i in selected_test],
        cache_key_train=train_key, cache_key_test=test_key, heldout_split=heldout_split,
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true",
                        help="Allow the official dataset download")
    parser.add_argument("--include-test", action="store_true",
                        help="Also preprocess official test images")
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args()
    for split in (("validation", "test") if args.include_test else ("validation",)):
        data = load_cifar10(None, None, 12345, heldout_split=split,
                            cache_root=args.cache_root, download=args.download)
        print(json.dumps({"heldout_split": split, "train_count": len(data.train_pixels),
                          "heldout_count": len(data.test_pixels), "protocol": data.split_protocol}))


if __name__ == "__main__":
    main()
