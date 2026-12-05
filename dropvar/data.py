"""CIFAR-10 loading straight from the original python pickle files.

The dataset shipped with the paper (`cifar-10-python/cifar-10-batches-py`) is
used directly, so no download is needed.  Images are returned as float tensors
in [0, 1] with shape (3, 32, 32); the network input is rescaled to [-1, 1] by
`normalize` right before the forward pass (Methods 4.1).
"""
from __future__ import annotations

import os
import pickle
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:  # torchvision is only needed for the data augmentation
    from torchvision import transforms
except Exception:  # pragma: no cover
    transforms = None


from .utils import PROJECT_ROOT

CIFAR_MEAN, CIFAR_STD = 0.5, 0.5  # rescale [0,1] -> [-1,1]


def _read_pickle(path: str):
    with open(path, "rb") as fh:
        return pickle.load(fh, encoding="bytes")


def _resolve_base(root: str) -> str:
    """Find the folder that actually contains `test_batch`.

    Relative paths are interpreted w.r.t. the project root (not the current
    working directory), so `data/cifar-10-python` works no matter where the
    pipeline is launched from.  `data/` next to the package is used as a
    fallback, which is where the bundled copy lives.
    """
    roots = [root]
    if not os.path.isabs(root):
        roots.append(os.path.join(PROJECT_ROOT, root))
    roots += [os.path.join(PROJECT_ROOT, "data", "cifar-10-python"),
              os.path.join(PROJECT_ROOT, "data")]
    tried = []
    for base in roots:
        for cand in (os.path.join(base, "cifar-10-batches-py"), base):
            tried.append(cand)
            if os.path.isfile(os.path.join(cand, "test_batch")):
                return cand
    raise FileNotFoundError(
        "could not find the CIFAR-10 pickle files ('test_batch'); tried:\n  "
        + "\n  ".join(dict.fromkeys(tried))
        + f"\nThe dataset is expected under {os.path.join(PROJECT_ROOT, 'data', 'cifar-10-python', 'cifar-10-batches-py')}"
    )


class CIFAR10Pickle(Dataset):
    """Minimal CIFAR-10 reader (no download, no torchvision dependency)."""

    def __init__(self, root: str, train: bool = True, transform=None,
                 indices: Optional[Sequence[int]] = None):
        base = _resolve_base(root)
        files = ([f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"])
        data, labels = [], []
        for name in files:
            blob = _read_pickle(os.path.join(base, name))
            data.append(blob[b"data"])
            labels.extend(blob[b"labels"])
        data = np.concatenate(data, axis=0).reshape(-1, 3, 32, 32)
        labels = np.asarray(labels, dtype=np.int64)
        if indices is not None:
            idx = np.asarray(list(indices), dtype=np.int64)
            data, labels = data[idx], labels[idx]
        self.data = data
        self.labels = labels
        # The same images are visited many times during training. Cache the
        # inexpensive uint8 -> float conversion once so Windows does not redo
        # it inside __getitem__ for every sample of every epoch.
        self.data_float = torch.from_numpy(self.data).float().div_(255.0)
        self.transform = transform

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, index: int):
        img = self.data_float[index]  # (3,32,32) in [0,1]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index])


def build_transform(augment: bool, fill: float = 0.5):
    """15 degree rotation, 10% translation and horizontal flip (Methods 4.1).

    `fill` is the value used for the borders introduced by the rotation/shift,
    expressed in the [0, 1] space the loader works in.  The paper rescales the
    images to [-1, 1] and does not say what it pads with; 0 in that space is
    mid-grey, i.e. 0.5 here.  Using 0.0 (black) instead is a distribution shift.
    """
    if not augment:
        return None
    if transforms is None:
        raise RuntimeError("augmentation requested but torchvision is unavailable; install it or explicitly use gpu_augment")
    return transforms.Compose([
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), fill=float(fill)),
        transforms.RandomHorizontalFlip(p=0.5),
    ])


def normalize(x: torch.Tensor) -> torch.Tensor:
    """[0,1] -> [-1,1] as in the paper."""
    return x.mul(2.0).sub(1.0)


def augment_batch(x: torch.Tensor, degrees: float = 15.0,
                  translate_frac: float = 0.1, fill: float = 0.5) -> torch.Tensor:
    """Apply the paper-style affine augmentation to a GPU batch.

    This is an optional fast path for optimization experiments. It keeps the
    same broad augmentation distribution as ``RandomAffine`` plus horizontal
    flip, while avoiding a Python/CPU transform call for every image.
    """
    if x.ndim != 4:
        raise ValueError(f"expected BCHW batch, got shape {tuple(x.shape)}")
    b, _c, h, w = x.shape
    device, dtype = x.device, x.dtype
    angle = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0)
    angle = angle * (float(degrees) * torch.pi / 180.0)
    cos_a, sin_a = angle.cos(), angle.sin()
    theta = torch.zeros((b, 2, 3), device=device, dtype=dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    tx = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0)
    ty = (torch.rand(b, device=device, dtype=dtype) * 2.0 - 1.0)
    theta[:, 0, 2] = 2 * tx * float(translate_frac)
    theta[:, 1, 2] = 2 * ty * float(translate_frac)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    y = F.grid_sample(x - fill, grid, mode="bilinear", padding_mode="zeros",
                      align_corners=False) + fill
    flip = torch.rand(b, device=device) < 0.5
    y[flip] = y[flip].flip(-1)
    return y


def denormalize(x: torch.Tensor) -> torch.Tensor:
    return x.add(1.0).div(2.0).clamp(0.0, 1.0)


def build_datasets(cfg, train: bool = True, subset: Optional[int] = None):
    n_max = cfg.data.max_train if train else cfg.data.max_test
    indices = None
    if subset is not None:
        n_max = subset
    if n_max:
        indices = list(range(int(n_max)))
    return CIFAR10Pickle(cfg.data.root, train=train,
                         transform=build_transform(
                             cfg.data.augment and train
                             and not bool(cfg.data.get("gpu_augment", False)),
                                                   cfg.data.get("fill", 0.5)),
                         indices=indices)


def development_indices(seed: int = 20261126):
    """Single common split for every optimiser seed and every keep probability."""
    indices = np.random.default_rng(seed).permutation(50000)
    return indices[5000:], indices[:5000]


def development_datasets(cfg):
    train, val = development_indices()
    if cfg.data.max_train:
        train = train[:int(cfg.data.max_train)]
    if cfg.data.max_test:
        val = val[:int(cfg.data.max_test)]
    transform = build_transform(cfg.data.augment and not cfg.data.get("gpu_augment", False),
                                cfg.data.get("fill", 0.5))
    return (CIFAR10Pickle(cfg.data.root, train=True, indices=train, transform=transform),
            CIFAR10Pickle(cfg.data.root, train=True, indices=val))


def build_loader(cfg, train: bool = True, shuffle: Optional[bool] = None,
                 batch_size: Optional[int] = None, epoch: Optional[int] = None,
                 dataset: Optional[Dataset] = None):
    """DataLoader.

    When `epoch` is given the shuffling order is derived from (seed, epoch)
    instead of the global RNG, so an interrupted+resumed run visits the data in
    exactly the same order as an uninterrupted one.
    """
    ds = dataset if dataset is not None else build_datasets(cfg, train=train)
    if shuffle is None:
        shuffle = train
    n_workers = int(cfg.data.num_workers)
    if epoch is not None and shuffle:
        gen = torch.Generator()
        gen.manual_seed(int(cfg.seed) * 1_000_003 + int(epoch))
        sampler = torch.utils.data.RandomSampler(ds, generator=gen)
        return DataLoader(
            ds,
            batch_size=batch_size or int(cfg.data.batch_size),
            sampler=sampler,
            num_workers=n_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            persistent_workers=False,
        )
    return DataLoader(
        ds,
        batch_size=batch_size or int(cfg.data.batch_size),
        shuffle=shuffle,
        num_workers=n_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=bool(n_workers > 0),
    )


def test_images(cfg, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """First `n` images of the test set, normalised to [-1,1] (no augmentation)."""
    ds = CIFAR10Pickle(cfg.data.root, train=False, transform=None)
    n = min(int(n), len(ds))
    x = torch.from_numpy(ds.data[:n]).float().div_(255.0)
    y = torch.from_numpy(ds.labels[:n])
    return normalize(x), y
