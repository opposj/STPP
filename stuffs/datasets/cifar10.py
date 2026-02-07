import math

import torch.distributed as dist
import torch.nn.functional as F
from torchvision.datasets import CIFAR10
from torchvision.transforms import transforms

from config import cfg


def _get_transforms():
    if (
        cfg.model.startswith("mobilenet_v3")
        or cfg.model.startswith("resnet_50")
        or cfg.model.startswith("resnet_34")
        or cfg.epochs == 500
    ):
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        transform_train = transforms.Compose(
            [
                transforms.RandomResizedCrop(size=(160, 160), scale=(0.08, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                transforms.ToTensor(),
                normalize,
            ]
        )

        transform_test = transforms.Compose(
            [
                transforms.Resize(int(math.ceil(160 / 0.875))),
                transforms.CenterCrop(160),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        normalize = transforms.Normalize(
            mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
            std=[x / 255.0 for x in [63.0, 62.1, 66.7]],
        )

        transform_train = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Lambda(lambda x: F.pad(x.unsqueeze(0), (4, 4, 4, 4), mode="reflect").squeeze()),
                transforms.ToPILImage(),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )

        transform_test = transforms.Compose([transforms.ToTensor(), normalize])

    return transform_train, transform_test


class Cifar10WithIndex(CIFAR10):
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index


__all__ = ["cifar10"]


def cifar10(**kwargs):
    assert cfg.dataset == "cifar10"

    transform_train, transform_test = _get_transforms()

    if cfg.local_rank == 0:
        Cifar10WithIndex(cfg.data_path, train=True, download=True, transform=transform_train)
    dist.barrier()

    train_dataset = Cifar10WithIndex(cfg.data_path, train=True, transform=transform_train)
    val_dataset = CIFAR10(cfg.data_path, train=False, transform=transform_test)

    return train_dataset, val_dataset
