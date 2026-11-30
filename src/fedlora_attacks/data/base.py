"""Text/image classification splits, tokenizer construction, and federated shards."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .ag_news import load_ag_news
from .banking77 import BANKING77_REPO, BANKING77_REVISION, load_banking77
from .cifar10 import CIFAR10_SPLIT_SEED, load_cifar10
from .eurosat import EUROSAT_CLASSES, PixelView, load_eurosat
from .partition import Partition, dirichlet_partition, disjoint_label_partition
from .sst2 import load_sst2
from .synthetic import SyntheticSpec, make_synthetic
from .tokenization import SimpleTokenizer, build_hf_tokenizer

SEQ_CLS = "seq_cls"
IMAGE_CLS = "image_cls"
TASKS = (SEQ_CLS, IMAGE_CLS)


@dataclass
class TaskData:
    """Classification data with disjoint client, clean-fitting, validation, and test splits."""

    train_texts: list[str]
    train_labels: list[int]
    test_texts: list[str]
    test_labels: list[int]
    num_labels: int
    vocab: list[str] | None = None
    task: str = SEQ_CLS
    label_names: tuple[str, ...] | None = None
    train_images: object | None = None
    test_images: object | None = None
    info: dict = field(default_factory=dict)
    server_clean_texts: list[str] | None = None
    server_clean_labels: list[int] | None = None
    validation_texts: list[str] | None = None
    validation_labels: list[int] | None = None
    server_clean_images: object | None = None
    validation_images: object | None = None

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError(f"Unsupported classification task: {self.task!r}")

    @property
    def modality(self) -> str:
        return "image" if self.task == IMAGE_CLS else "text"

    @property
    def num_train(self) -> int:
        return len(self.train_images) if self.modality == "image" else len(self.train_texts)

    @property
    def num_test(self) -> int:
        return len(self.test_images) if self.modality == "image" else len(self.test_texts)


TextClassificationData = TaskData


@dataclass
class FederatedData:
    data: TaskData
    partition: Partition

    def client_data(self, client_id: int) -> tuple[list[str], list[int]]:
        if self.data.modality != "text":
            raise NotImplementedError("Use client_images() for image classification")
        rows = self.partition.client_indices[client_id]
        return ([self.data.train_texts[i] for i in rows],
                [self.data.train_labels[i] for i in rows])

    def client_images(self, client_id: int) -> tuple[object, list[int]]:
        if self.data.modality != "image":
            raise NotImplementedError("Use client_data() for text classification")
        rows = self.partition.client_indices[client_id]
        return (self.data.train_images.subset(rows),
                [int(self.data.train_labels[i]) for i in rows])

    @property
    def num_clients(self) -> int:
        return self.partition.num_clients


def build_dataset(
    name: str,
    num_train: int | None,
    num_test: int | None,
    seed: int,
    num_labels: int = 2,
    subsample_seed: int | None = None,
    heldout_split: str = "test",
    server_clean_size: int = 0,
    validation_size: int = 0,
) -> TaskData:
    """Build the standardized splits.

    ``subsample_seed`` decides WHICH examples the subset contains; ``seed`` is the run
    seed. Keeping them separate is what makes a sweep comparable: across cells and
    across run seeds every cell must train on the IDENTICAL subsample (CLAUDE.md
    "Compute & hardware"), while the run seed still varies the partition, the init and
    the batch order. Defaults to ``seed`` for backward compatibility with single runs.

    """
    subsample_seed = seed if subsample_seed is None else subsample_seed
    if name == "synthetic":
        spec = SyntheticSpec(num_labels=num_labels)
        tr_x, tr_y, te_x, te_y, vocab, _ = make_synthetic(
            num_train or 512, num_test or 128, subsample_seed, spec
        )
        return TextClassificationData(tr_x, tr_y, te_x, te_y, num_labels, vocab=vocab)
    if name == "synthetic_image":
        # An offline fixture for the actual image client/model/server path. Its two
        # class names use the EuroSAT prompt mapping, so the CLIP head is exercised too.
        if num_labels != 2:
            raise ValueError("synthetic_image has exactly two classes")
        rng = np.random.default_rng(subsample_seed)
        n_train, n_test = num_train or 64, num_test or 24
        if n_train < 1 or n_test < 1:
            raise ValueError("synthetic_image split sizes must be positive")
        labels = rng.integers(0, 2, size=n_train + n_test).tolist()
        pixels = rng.normal(0, 0.1, size=(n_train + n_test, 3, 32, 32)).astype(np.float16)
        for i, label in enumerate(labels):
            pixels[i, label] += 0.5
        train_pixels = PixelView(pixels, np.arange(n_train))
        test_pixels = PixelView(pixels, np.arange(n_train, n_train + n_test))
        return TaskData(
            train_texts=[], train_labels=labels[:n_train],
            test_texts=[], test_labels=labels[n_train:],
            num_labels=2,
            vocab=["a", "centered", "satellite", "photo", "of", "annual", "crop", "land", "forest"],
            task=IMAGE_CLS, label_names=EUROSAT_CLASSES[:2],
            train_images=train_pixels, test_images=test_pixels,
            info={"heldout_split": "test", "synthetic": True},
        )
    if name == "sst2":
        tr_x, tr_y, te_x, te_y = load_sst2(num_train, num_test, subsample_seed)
        return TextClassificationData(tr_x, tr_y, te_x, te_y, num_labels=2, vocab=None)
    if name == "ag_news":
        # num_labels is PINNED to 4 rather than taken from the config, exactly as sst2
        # pins 2: the label count is a property of the dataset, and a config that
        # disagreed would silently build a head with the wrong width.
        if server_clean_size < 0 or validation_size < 0:
            raise ValueError("reserved clean split sizes must be non-negative")
        reserve = server_clean_size + validation_size
        requested = None if num_train is None else num_train + reserve
        tr_x, tr_y, te_x, te_y = load_ag_news(requested, num_test, subsample_seed)
        if reserve >= len(tr_x) and reserve:
            raise ValueError("reserved clean splits must leave AG News client examples")
        server_x = tr_x[:server_clean_size] if server_clean_size else None
        server_y = tr_y[:server_clean_size] if server_clean_size else None
        val_x = tr_x[server_clean_size:reserve] if validation_size else None
        val_y = tr_y[server_clean_size:reserve] if validation_size else None
        if reserve:
            tr_x, tr_y = tr_x[reserve:], tr_y[reserve:]
        return TextClassificationData(
            tr_x, tr_y, te_x, te_y, num_labels=4, vocab=None,
            server_clean_texts=server_x, server_clean_labels=server_y,
            validation_texts=val_x, validation_labels=val_y,
            info={
                "server_clean_size": server_clean_size,
                "validation_size": validation_size,
                "heldout_split": "test",
            },
        )
    if name == "banking77":
        # The label count and names belong to the pinned dataset, not the config.  Keeping
        # the official test split global matches this framework's classification metric
        # convention; only the training split is partitioned among clients.
        splits = load_banking77(num_train, num_test, subsample_seed)
        return TextClassificationData(
            splits.train_texts,
            splits.train_labels,
            splits.test_texts,
            splits.test_labels,
            num_labels=77,
            vocab=None,
            label_names=splits.class_names,
            info={
                "dataset_repo": BANKING77_REPO,
                "dataset_revision": BANKING77_REVISION,
                "official_train_size": 10_003,
                "official_test_size": 3_080,
            },
        )
    if name in ("eurosat", "cifar10"):
        # Verified label order sizes the classifier and defines the partition axis.
        if server_clean_size < 0 or validation_size < 0:
            raise ValueError("reserved image split sizes must be non-negative")
        reserve = server_clean_size + validation_size
        requested = None if num_train is None else num_train + reserve
        loader = load_eurosat if name == "eurosat" else load_cifar10
        splits = loader(requested, num_test, subsample_seed, heldout_split=heldout_split)
        if reserve >= len(splits.train_labels) and reserve:
            raise ValueError("reserved image splits must leave client examples")
        server_rows = list(range(server_clean_size))
        validation_rows = list(range(server_clean_size, reserve))
        client_rows = list(range(reserve, len(splits.train_labels)))
        return TaskData(
            # The text fields are EMPTY, not a stand-in: see the module docstring on why
            # pixels never travel in train_texts.
            train_texts=[],
            train_labels=[splits.train_labels[i] for i in client_rows],
            test_texts=[],
            test_labels=splits.test_labels,
            num_labels=len(splits.class_names),
            vocab=None,
            task=IMAGE_CLS,
            label_names=splits.class_names,
            train_images=splits.train_pixels.subset(client_rows),
            test_images=splits.test_pixels,
            server_clean_images=(splits.train_pixels.subset(server_rows)
                                 if server_clean_size else None),
            server_clean_labels=(splits.train_labels[:server_clean_size]
                                 if server_clean_size else None),
            validation_images=(splits.train_pixels.subset(validation_rows)
                               if validation_size else None),
            validation_labels=(splits.train_labels[server_clean_size:reserve]
                               if validation_size else None),
            info={
                **({"dataset": "cifar10", "split_protocol": splits.split_protocol,
                    "split_seed": CIFAR10_SPLIT_SEED,
                    "train_source_indices_sha256": hashlib.sha256(
                        splits.train_pixels.indices[client_rows].astype("<i8").tobytes()).hexdigest()}
                   if name == "cifar10" else {}),
                "pixel_cache_key_train": splits.cache_key_train,
                "pixel_cache_key_test": splits.cache_key_test,
                # Which split every held-out number in this run was computed on. Reaches
                # summary.json, so a rank/lr/budget chosen on `validation` can never be
                # quoted as if it had been measured on `test`.
                "heldout_split": splits.heldout_split,
                "server_clean_size": server_clean_size,
                "validation_size": validation_size,
                "server_clean_indices": (
                    splits.train_pixels.indices[:server_clean_size].tolist()),
                "validation_indices": (
                    splits.train_pixels.indices[server_clean_size:reserve].tolist()),
            },
        )
    raise KeyError(
        f"unknown dataset '{name}' (expected 'synthetic', 'sst2', 'ag_news', 'banking77', "
        "'eurosat', or 'cifar10')"
    )


def build_federated_data(
    name: str,
    num_train: int | None,
    num_test: int | None,
    num_clients: int,
    alpha: float,
    seed: int,
    num_labels: int = 2,
    subsample_seed: int | None = None,
    partition_scheme: str = "dirichlet",
    server_clean_size: int = 0,
    validation_size: int = 0,
    heldout_split: str = "test",
) -> FederatedData:
    """Build the splits and the client partition.

    ``partition_scheme`` selects HOW clients are carved out, and the two are not variants
    of one axis:

    * ``dirichlet`` — split each label's examples across clients by a Dirichlet(alpha).
      Every client can see every label; alpha controls how unevenly.
    * ``disjoint_labels`` — give each label WHOLE to one client. Ownership, not
      proportion: a client has never seen the labels it does not own, and ``alpha`` is
      meaningless (recorded as -1.0).
    """
    data = build_dataset(
        name, num_train, num_test, seed, num_labels, subsample_seed,
        server_clean_size=server_clean_size, validation_size=validation_size,
        heldout_split=heldout_split,
    )
    if partition_scheme == "disjoint_labels":
        partition = disjoint_label_partition(data.train_labels, num_clients, seed)
    elif partition_scheme == "dirichlet":
        partition = dirichlet_partition(data.train_labels, num_clients, alpha, seed)
    else:
        raise KeyError(
            f"unknown partition scheme {partition_scheme!r}; "
            "expected 'dirichlet' or 'disjoint_labels'"
        )
    return FederatedData(data, partition)


def build_tokenizer(kind: str, data: TaskData, model_name: str | None = None):
    """Factory: 'simple' (hermetic, needs data.vocab) or 'hf' (needs model_name)."""
    if kind == "simple":
        if data.vocab is None:
            raise ValueError("SimpleTokenizer requires a dataset with a vocab (synthetic)")
        return SimpleTokenizer(data.vocab)
    if kind == "hf":
        if not model_name:
            raise ValueError("HF tokenizer requires model_name")
        return build_hf_tokenizer(model_name)
    raise KeyError(f"unknown tokenizer kind '{kind}' (expected 'simple' or 'hf')")
