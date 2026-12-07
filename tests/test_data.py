# Copyright (c) 2026 Justus F. Hübotter, Serge Thill, Marcel van Gerven and Nasir Ahmad
# SPDX-License-Identifier: MIT
"""Data loading: the validation split seed and the GPU-resident loaders."""
import numpy as np
import torch
from PIL import Image

from perturbatorch import datasets


def test_validation_split_seed_is_independent_of_the_shuffle_seed(monkeypatch):
    seen = []

    def pair(**kwargs):
        seen.append(kwargs["seed"])
        dataset = torch.utils.data.TensorDataset(torch.zeros(4, 3, 32, 32), torch.tensor([0, 1, 0, 1]))
        dataset.classes = ["a", "b"]
        return dataset, dataset

    monkeypatch.setattr(datasets, "build_torchvision_dataset_pair", pair)
    first = datasets.construct_dataloaders("CIFAR10", 2, True, "cpu", num_workers=0, seed=11, split_seed=42)[0]
    second = datasets.construct_dataloaders("CIFAR10", 2, True, "cpu", num_workers=0, seed=22, split_seed=42)[0]
    assert seen == [42, 42] and first.generator.initial_seed() == 11 and second.generator.initial_seed() == 22


class _FakeTorchvision(torch.utils.data.Dataset):
    """A torchvision-style dataset: uint8 ``data`` and ``targets``, each item converted through PIL."""

    def __init__(self, data, transform):
        self.data, self.targets, self.transform, self.classes = data, list(range(len(data))), transform, list("ab")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        item = self.data[i]
        image = Image.fromarray(item.numpy() if torch.is_tensor(item) else item)
        return self.transform(image), self.targets[i]


def _rgb(n=12):
    return np.random.default_rng(0).integers(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)


def test_gpu_resident_batches_equal_the_cpu_transforms():
    """Without augmentation a GPU-resident batch is exactly what the torchvision eval transforms produce."""
    for name, raw, transforms in (("cifar10", _rgb(), datasets.build_cifar_transforms()),
                                  ("fmnist", torch.as_tensor(_rgb()[..., 0]), datasets.build_fmnist_transforms())):
        mean, std, _ = datasets.GPU_RESIDENT[name]
        cpu = datasets.DatasetSubset(_FakeTorchvision(raw, transforms[1]), [5, 0, 7, 3, 11], classes=list("ab"))
        loader = datasets.GPUResidentLoader(cpu, device="cpu", batch_size=2, shuffle=False, mean=mean, std=std,
                                            augment=False, seed=0)
        images = torch.cat([x for x, _ in loader])
        labels = torch.cat([y for _, y in loader])
        assert len(loader) == 3 and labels.tolist() == [5, 0, 7, 3, 11]
        torch.testing.assert_close(images, torch.stack([cpu[i][0] for i in range(len(cpu))]))


def test_gpu_resident_augmentation_is_a_padded_crop_and_flip_with_a_reproducible_order():
    """Each augmented image is one of the 9 x 9 crops of the 4-pixel zero-padded image, possibly flipped; every
    example appears once per epoch; a restored generator replays the epoch; the train-set evaluation is clean."""
    mean, std, augment = datasets.GPU_RESIDENT["cifar10"]
    m, s = torch.tensor(mean).view(1, 3, 1, 1), torch.tensor(std).view(1, 3, 1, 1)
    raw = torch.as_tensor(_rgb(40))
    loader = datasets.GPUResidentLoader(_FakeTorchvision(raw, None), device="cpu", batch_size=16, shuffle=True,
                                        mean=mean, std=std, augment=augment, seed=3)
    image01 = raw.permute(0, 3, 1, 2).float() / 255
    padded = torch.nn.functional.pad(image01, (4, 4, 4, 4))
    state = loader.generator.get_state()
    epoch = [(x * s + m, y) for x, y in loader]
    offsets, labels = set(), []
    for images, ys in epoch:
        for img, label in zip(images, ys.tolist()):
            crops = [(dy, dx) for dy in range(9) for dx in range(9) for flip in (False, True)
                     if torch.allclose((lambda c: c.flip(-1) if flip else c)(padded[label, :, dy:dy + 32, dx:dx + 32]),
                                       img, atol=1e-5)]
            assert crops, label
            offsets.add(crops[0])
            labels.append(label)
    assert sorted(labels) == list(range(40)) and len(offsets) > 20
    loader.generator.set_state(state)
    assert all(torch.equal(x * s + m, a) and torch.equal(y, b) for (x, y), (a, b) in zip(loader, epoch))
    with datasets.clean_train_transform(loader):
        for x, y in loader:
            torch.testing.assert_close(x, (image01[y] - m) / s)
    assert loader.augment
    small = loader.limited(10)
    assert len(small) == 1 and sorted(torch.cat([y for _, y in small]).tolist()) == list(range(10))
