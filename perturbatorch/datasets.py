# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Data loading for Fashion-MNIST and CIFAR-10: the 80/20 validation split, and an optional
GPU-resident loader."""

from __future__ import annotations

import contextlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import v2
import numpy as np

# ======================================================================================
# Constants
# ======================================================================================

SUPPORTED_DATASETS: set[str] = {
    "fmnist",
    "cifar10",
}

CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2023, 0.1994, 0.2010)

FMNIST_MEAN: tuple[float] = (0.2860,)
FMNIST_STD: tuple[float] = (0.3530,)


# ======================================================================================
# Dataset wrappers
# ======================================================================================


class DatasetSubset(Dataset):
    """
    Thin subset wrapper that preserves class metadata (``torch.utils.data.Subset`` has no ``classes``).
    """

    def __init__(self, dataset: Dataset, indices: list[int], classes: list | tuple) -> None:
        self.dataset = dataset
        self.indices = indices
        self.classes = classes

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]


# ======================================================================================
# Small config container
# ======================================================================================


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = False
    persistent_workers: bool = False
    seed: int = 42


# ======================================================================================
# Utility helpers
# ======================================================================================


def _ensure_supported_dataset(dataset_name: str) -> str:
    normalized = dataset_name.lower()
    if normalized not in SUPPORTED_DATASETS:
        supported = ", ".join(sorted(SUPPORTED_DATASETS))
        raise ValueError(f"Dataset {dataset_name!r} not supported. Use one of: {supported}")
    return normalized


def _make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _split_indices(
    dataset_length: int,
    val_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")

    val_size = int(round(val_fraction * dataset_length))
    val_size = max(1, min(val_size, dataset_length - 1))
    train_size = dataset_length - val_size

    perm = torch.randperm(dataset_length, generator=_make_generator(seed)).tolist()
    train_indices = perm[:train_size]
    val_indices = perm[train_size:]
    return train_indices, val_indices


def _seed_worker(worker_id: int) -> None:
    """Seed numpy/random in DataLoader workers from the torch worker seed."""
    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@contextlib.contextmanager
def clean_train_transform(train_loader: DataLoader):
    """Evaluate the train split with the eval (unaugmented) transform.

    Temporarily swaps the train dataset's transform for the clean one carried
    by the paired eval dataset (stashed as ``clean_transform`` by
    :func:`construct_dataloaders`; no-op when absent). Note: only takes effect
    with ``persistent_workers=False`` (the default), since already-forked
    workers hold a copy of the dataset object.
    """
    if isinstance(train_loader, GPUResidentLoader):
        augment, train_loader.augment = train_loader.augment, False
        try:
            yield
        finally:
            train_loader.augment = augment
        return
    target = train_loader.dataset
    seen = 0
    while not hasattr(target, "transform") and hasattr(target, "dataset") and seen < 8:
        target = target.dataset
        seen += 1
    clean = getattr(train_loader, "clean_transform", None)
    if clean is None or not hasattr(target, "transform"):
        yield
        return
    original = target.transform
    target.transform = clean
    try:
        yield
    finally:
        target.transform = original


#: Datasets small enough to hold on the GPU as uint8 (data.gpu_resident=auto): mean / std per channel and
#: whether the training split is augmented (RandomCrop(32, padding=4) + horizontal flip, as in the CPU path).
GPU_RESIDENT = {
    "fmnist": (FMNIST_MEAN, FMNIST_STD, False),
    "cifar10": (CIFAR10_MEAN, CIFAR10_STD, True),
}


def _raw_uint8(dataset: Dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, C, H, W) uint8 images and (N,) labels behind a torchvision dataset or a DatasetSubset of one."""
    indices = None
    while isinstance(dataset, (DatasetSubset, Subset)):
        idx = torch.as_tensor(list(dataset.indices), dtype=torch.long)
        indices = idx if indices is None else idx[indices]
        dataset = dataset.dataset
    data = torch.as_tensor(np.asarray(dataset.data))
    data = data.unsqueeze(1) if data.dim() == 3 else data.permute(0, 3, 1, 2)  # (N, H, W) or (N, H, W, C)
    targets = torch.as_tensor(np.asarray(dataset.targets), dtype=torch.long)
    if indices is not None:
        data, targets = data[indices], targets[indices]
    return data.contiguous(), targets


class GPUResidentLoader:
    """A DataLoader replacement for small image datasets kept on the GPU as uint8.

    Each batch is converted to float, normalised and (training split) randomly cropped from a 4-pixel
    zero-padded image and flipped on the GPU, which is what the CPU pipeline does per image (ToImage,
    ToDtype(scale=True), Normalize, RandomCrop(32, padding=4), RandomHorizontalFlip). The epoch's order and
    the augmentation draws come from ``generator`` (a CPU torch.Generator), so checkpoints save and restore
    it as for a DataLoader. ``dataset`` is the original CPU dataset, for code that builds its own loader.
    """

    persistent_workers = False
    num_workers = 0

    def __init__(self, dataset, *, device, batch_size, shuffle, mean, std, augment, seed=None,
                 data=None, targets=None):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.augment = augment  # switched off by clean_train_transform for the train-set evaluation
        self.device = torch.device(device)
        if data is None:
            data, targets = _raw_uint8(dataset)
        self.data, self.targets = data.to(self.device), targets.to(self.device)
        self.mean = torch.tensor(mean, device=self.device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, -1, 1, 1)
        self.generator = _make_generator(seed) if seed is not None else torch.Generator()
        self._args = dict(device=device, batch_size=batch_size, shuffle=shuffle, mean=mean, std=std, augment=augment)

    def __len__(self) -> int:
        return (len(self.data) + self.batch_size - 1) // self.batch_size

    def limited(self, limit: int) -> "GPUResidentLoader":
        """The first ``limit`` examples (training.train_limit / eval_limit), sharing this generator."""
        n = min(int(limit), len(self.data))
        result = GPUResidentLoader(torch.utils.data.Subset(self.dataset, range(n)), data=self.data[:n],
                                   targets=self.targets[:n], **self._args)
        result.generator = self.generator
        return result

    def _batch(self, index, augment):
        x = self.data[index].float().div_(255)
        if augment:
            B, _, H, W = x.shape
            offsets = torch.randint(0, 9, (B, 2), generator=self.generator).to(self.device)
            flips = (torch.rand(B, generator=self.generator) < 0.5).to(self.device)
            padded = torch.nn.functional.pad(x, (4, 4, 4, 4))  # zero fill, as RandomCrop on the uint8 image
            rows = offsets[:, :1] + torch.arange(H, device=self.device)  # (B, H)
            cols = offsets[:, 1:] + torch.arange(W, device=self.device)  # (B, W)
            batch = torch.arange(B, device=self.device)[:, None, None]
            x = padded.permute(0, 2, 3, 1)[batch, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
            x = torch.where(flips[:, None, None, None], x.flip(-1), x)
        return (x - self.mean) / self.std, self.targets[index]

    def __iter__(self):
        n = len(self.data)
        order = torch.randperm(n, generator=self.generator).to(self.device) if self.shuffle else \
            torch.arange(n, device=self.device)
        augment = self.augment
        for start in range(0, n, self.batch_size):
            yield self._batch(order[start:start + self.batch_size], augment)


def _build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    seed: int | None = None,
) -> DataLoader:
    effective_persistent_workers = persistent_workers and num_workers > 0

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=effective_persistent_workers,
        generator=_make_generator(seed) if seed is not None else None,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
    )


def _get_classes(dataset: Dataset) -> list:
    if hasattr(dataset, "classes"):
        return list(dataset.classes)

    if isinstance(dataset, Subset) and hasattr(dataset.dataset, "classes"):
        return list(dataset.dataset.classes)

    if hasattr(dataset, "dataset") and hasattr(dataset.dataset, "classes"):
        return list(dataset.dataset.classes)

    raise AttributeError("Could not infer dataset classes.")


def _infer_in_shape(dataset: Dataset):
    """
    Infer the model input shape from the first sample.
    """
    sample_x, _ = dataset[0]
    return tuple(sample_x.shape)


def _infer_out_shape(dataset: Dataset) -> int:
    return len(_get_classes(dataset))


def _print_dataset_summary(
    dataset_name: str,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    in_shape,
    out_shape: int,
) -> None:
    print(
        f"Dataset {dataset_name} loaded with "
        f"{len(train_dataset)} training samples and {len(eval_dataset)} evaluation samples"
    )
    print(f"Input shape: {in_shape}")
    print(f"Output shape: {out_shape}")
    classes = list(_get_classes(train_dataset))
    if len(classes) <= 20:
        print(f"Classes ({len(classes)}): {classes}")
    else:
        print(f"Classes ({len(classes)}): {classes[:10]} ... {classes[-3:]}")


# ======================================================================================
# Transform builders
# ======================================================================================


def build_fmnist_transforms() -> tuple[v2.Compose, v2.Compose]:
    train_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(FMNIST_MEAN, FMNIST_STD),
        ]
    )

    eval_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(FMNIST_MEAN, FMNIST_STD),
        ]
    )

    return train_transform, eval_transform


def build_cifar_transforms() -> tuple[v2.Compose, v2.Compose]:
    train_transform = v2.Compose(
        [
            v2.RandomCrop(32, padding=4),
            v2.RandomHorizontalFlip(),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    eval_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    return train_transform, eval_transform


# ======================================================================================
# Dataset builders
# ======================================================================================


def _build_split_pair_from_single_train_dataset(
    dataset_factory: Callable[..., Dataset],
    *,
    root: str | Path,
    train_transform: Callable,
    eval_transform: Callable,
    seed: int,
    val_fraction: float,
    download: bool,
) -> tuple[Dataset, Dataset]:
    """
    Build train/validation datasets by applying identical index splits to two separately
    constructed datasets with different transforms.
    """
    train_full = dataset_factory(
        root=str(root),
        train=True,
        download=download,
        transform=train_transform,
    )
    eval_full = dataset_factory(
        root=str(root),
        train=True,
        download=download,
        transform=eval_transform,
    )

    classes = list(train_full.classes)
    train_indices, val_indices = _split_indices(
        dataset_length=len(train_full),
        val_fraction=val_fraction,
        seed=seed,
    )

    train_dataset = DatasetSubset(train_full, train_indices, classes=classes)
    eval_dataset = DatasetSubset(eval_full, val_indices, classes=classes)
    return train_dataset, eval_dataset


def build_torchvision_dataset_pair(
    dataset_name: str,
    *,
    dataset_root: str | Path,
    validation: bool,
    seed: int,
    val_fraction: float = 0.2,
) -> tuple[Dataset, Dataset]:
    normalized = dataset_name.lower()

    if normalized == "fmnist":
        dataset_factory = torchvision.datasets.FashionMNIST
        train_transform, eval_transform = build_fmnist_transforms()
    elif normalized == "cifar10":
        dataset_factory = torchvision.datasets.CIFAR10
        train_transform, eval_transform = build_cifar_transforms()
    else:
        raise ValueError(f"Unsupported torchvision dataset: {dataset_name}")

    if validation:
        return _build_split_pair_from_single_train_dataset(
            dataset_factory=dataset_factory,
            root=dataset_root,
            train_transform=train_transform,
            eval_transform=eval_transform,
            seed=seed,
            val_fraction=val_fraction,
            download=True,
        )

    train_dataset = dataset_factory(
        root=str(dataset_root),
        train=True,
        download=True,
        transform=train_transform,
    )
    eval_dataset = dataset_factory(
        root=str(dataset_root),
        train=False,
        download=True,
        transform=eval_transform,
    )
    return train_dataset, eval_dataset


# ======================================================================================
# Public API
# ======================================================================================


def construct_dataloaders(
    dataset_name: str,
    batch_size: int = 64,
    validation: bool = False,
    device: str | torch.device = "cpu",
    *,
    dataset_root: str | Path = "./datasets",
    num_workers: int = 4,
    pin_memory: Optional[bool] = None,
    persistent_workers: Optional[bool] = None,
    seed: int = 42,
    val_fraction: float = 0.2,
    split_seed: int | None = None,
    gpu_resident: bool | str = False,
    eval_batch_size: int | None = None,
) -> tuple[DataLoader, DataLoader, int | tuple[int, ...], int]:
    """
    Construct train/eval dataloaders for supported datasets.

    Parameters
    ----------
    dataset_name:
        One of: "fmnist" (Fashion-MNIST), "cifar10".
    batch_size:
        Batch size of the training loader (and of the evaluation loader unless eval_batch_size is set).
    validation:
        If True, create a validation split from the training set instead of using the
        official test/validation split.
    device:
        Chooses the default for pin_memory and whether gpu_resident="auto" applies. Otherwise the
        datasets remain on CPU and batches are moved to the device inside the training loop.
    dataset_root:
        Root directory for torchvision datasets.
    num_workers:
        Number of dataloader workers.
    pin_memory:
        If None, enabled when device is CUDA.
    persistent_workers:
        If None, defaults to True when num_workers > 0.
    seed:
        Seed for shuffle and data-loader worker streams; also the split seed
        when split_seed is omitted.
    split_seed:
        Optional independent validation split seed. Changing the run/loader
        seed then preserves the train/validation partition.
    val_fraction:
        Fraction of the training set to use as validation when `validation=True`.
    gpu_resident:
        True / "auto": hold Fashion-MNIST and CIFAR-10 on the GPU as uint8 and normalise and augment each
        batch there (:class:`GPUResidentLoader`); "auto" does so only on CUDA.
    eval_batch_size:
        Batch size of the evaluation loader (default: ``batch_size``); with GPU-resident data the default
        is 1024, since evaluation is a pure forward pass.
    """
    normalized_name = _ensure_supported_dataset(dataset_name)
    dataset_seed = seed if split_seed is None else int(split_seed)

    if pin_memory is None:
        pin_memory = str(device)[:4] == "cuda"

    if persistent_workers is None:
        persistent_workers = num_workers > 0

    loader_config = LoaderConfig(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        seed=seed,
    )

    if normalized_name in {"fmnist", "cifar10"}:
        train_dataset, eval_dataset = build_torchvision_dataset_pair(
            dataset_name=normalized_name,
            dataset_root=dataset_root,
            validation=validation,
            seed=dataset_seed,
            val_fraction=val_fraction,
        )
    else:
        raise ValueError(f"Unhandled dataset: {dataset_name}")

    resident = gpu_resident is True or (gpu_resident == "auto" and str(device)[:4] == "cuda")
    if resident and normalized_name in GPU_RESIDENT:
        mean, std, augment = GPU_RESIDENT[normalized_name]
        train_loader = GPUResidentLoader(train_dataset, device=device, batch_size=batch_size, shuffle=True,
                                         mean=mean, std=std, augment=augment, seed=seed)
        eval_loader = GPUResidentLoader(eval_dataset, device=device, batch_size=eval_batch_size or 1024,
                                        shuffle=False, mean=mean, std=std, augment=False, seed=seed)
        in_shape = _infer_in_shape(train_dataset)
        out_shape = _infer_out_shape(train_dataset)
        _print_dataset_summary(dataset_name=normalized_name, train_dataset=train_dataset, eval_dataset=eval_dataset,
                               in_shape=in_shape, out_shape=out_shape)
        print(f"Data held on {device} (data.gpu_resident): batches normalised and augmented there")
        return train_loader, eval_loader, in_shape, out_shape

    train_loader = _build_dataloader(
        train_dataset,
        batch_size=loader_config.batch_size,
        shuffle=True,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        persistent_workers=loader_config.persistent_workers,
        seed=loader_config.seed,
    )
    eval_loader = _build_dataloader(
        eval_dataset,
        batch_size=eval_batch_size or loader_config.batch_size,
        shuffle=False,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        persistent_workers=loader_config.persistent_workers,
        seed=loader_config.seed,
    )

    in_shape = _infer_in_shape(train_dataset)
    out_shape = _infer_out_shape(train_dataset)

    # Stash the eval (unaugmented) transform on the train loader so train-phase
    # eval can run clean via clean_train_transform(). Walks Subset wrappers.
    eval_target = eval_dataset
    _seen = 0
    while not hasattr(eval_target, "transform") and hasattr(eval_target, "dataset") and _seen < 8:
        eval_target = eval_target.dataset
        _seen += 1
    train_loader.clean_transform = getattr(eval_target, "transform", None)

    _print_dataset_summary(
        dataset_name=normalized_name,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        in_shape=in_shape,
        out_shape=out_shape,
    )

    return train_loader, eval_loader, in_shape, out_shape
