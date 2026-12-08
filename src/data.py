
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def cifar10_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
        ),
    ])


def build_datasets(
    data_dir="data",
    download=True,
    train_limit=None,
    test_limit=None,
):
    root = Path(data_dir)

    transform = cifar10_transform()

    train_dataset = datasets.CIFAR10(
        root=root,
        train=True,
        download=download,
        transform=transform,
    )

    test_dataset = datasets.CIFAR10(
        root=root,
        train=False,
        download=download,
        transform=transform,
    )

    if train_limit is not None:
        train_dataset = Subset(
            train_dataset,
            range(min(train_limit, len(train_dataset))),
        )

    if test_limit is not None:
        test_dataset = Subset(
            test_dataset,
            range(min(test_limit, len(test_dataset))),
        )

    return train_dataset, test_dataset


def build_loaders(
    data_dir="data",
    batch_size=128,
    num_workers=0,
    seed=42,
    download=True,
    train_limit=None,
    test_limit=None,
):
    train_dataset, test_dataset = build_datasets(
        data_dir=data_dir,
        download=download,
        train_limit=train_limit,
        test_limit=test_limit,
    )

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader
