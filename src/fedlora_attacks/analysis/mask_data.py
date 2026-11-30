"""Disjoint fitting and selection populations for fixed-checkpoint masks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from ..data.image_protocol import IMAGE_DATASETS, heldout_size


class IndexedImages:
    def __init__(self, source, indices):
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def take(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        return self.source.take(self.indices[rows])


@dataclass(frozen=True)
class Population:
    modality: str
    features: object
    labels: list[int]
    source: str
    indices: list[int]

    def __len__(self):
        return len(self.labels)

    def subset(self, rows: list[int]) -> Population:
        if self.modality == "image":
            features = IndexedImages(self.features, rows)
        else:
            features = [self.features[i] for i in rows]
        return Population(self.modality, features, [self.labels[i] for i in rows],
                          self.source, [self.indices[i] for i in rows])

    def record(self) -> dict:
        payload = json.dumps({"source": self.source, "indices": self.indices,
                              "labels": self.labels}, separators=(",", ":"))
        return {"source": self.source, "count": len(self),
                "sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "indices": self.indices}


def stratified_halves(labels: list[int], seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    first, second = [], []
    class_counts = {cls: sum(label == cls for label in labels)
                    for cls in sorted(set(labels))}
    extras = len(labels) // 2 - sum(n // 2 for n in class_counts.values())
    for cls in sorted(set(labels)):
        rows = np.asarray([i for i, label in enumerate(labels) if label == cls])
        rng.shuffle(rows)
        n = len(rows) // 2 + int(len(rows) % 2 == 1 and extras > 0)
        extras -= n - len(rows) // 2
        first.extend(int(x) for x in rows[:n])
        second.extend(int(x) for x in rows[n:])
    first.sort()
    second.sort()
    if set(first) & set(second) or len(first) + len(second) != len(labels):
        raise AssertionError("stratified split lost or duplicated examples")
    return first, second


def approved_populations(data, *, seed: int = 42) -> tuple[Population, Population]:
    if data.modality == "text":
        if (data.server_clean_texts is None or data.server_clean_labels is None
                or data.validation_texts is None or data.validation_labels is None):
            raise ValueError("AG News needs separate server-clean and validation populations")
        fitting = Population("text", data.server_clean_texts,
                             [int(x) for x in data.server_clean_labels],
                             "ag_news_reserved_server_clean",
                             list(range(len(data.server_clean_labels))))
        selection = Population("text", data.validation_texts,
                               [int(x) for x in data.validation_labels],
                               "ag_news_reserved_validation",
                               list(range(len(data.validation_labels))))
        if len(fitting) != 500 or len(selection) != 500:
            raise ValueError("AG News population sizes differ from the approved protocol")
        return fitting, selection
    if data.modality == "image":
        if data.info.get("heldout_split") != "validation":
            raise ValueError("Pruning development requires validation images, not the test split")
        dataset = data.info.get("dataset", "eurosat")
        expected = heldout_size(dataset, "validation")
        if data.test_images is None or len(data.test_labels) != expected:
            raise ValueError(f"{dataset} needs its {expected:,}-image validation split")
        labels = [int(x) for x in data.test_labels]
        first, second = stratified_halves(labels, seed)
        if len(first) != expected // 2 or len(second) != expected // 2:
            raise ValueError(f"{dataset} stratified halves have unexpected sizes")
        return (
            Population("image", IndexedImages(data.test_images, first),
                       [labels[i] for i in first], f"{dataset}_validation", first),
            Population("image", IndexedImages(data.test_images, second),
                       [labels[i] for i in second], f"{dataset}_validation", second),
        )
    raise ValueError(f"unsupported data modality: {data.modality}")


def image_test_population(data, dataset):
    """A full benchmark test population, never a validation split or truncated test set."""
    if dataset not in IMAGE_DATASETS or data.info.get("heldout_split") != "test":
        raise ValueError("Final image evaluation requires a supported official test split")
    expected = heldout_size(dataset, "test")
    if len(data.test_labels) != expected or len(data.test_images) != expected:
        raise ValueError(f"{dataset} test split must have {expected:,} images")
    return Population("image", data.test_images, [int(x) for x in data.test_labels],
                      f"{dataset}_test", list(range(expected)))
