import io
import os
import pickle
import time
import weakref
from collections import defaultdict
from multiprocessing.shared_memory import SharedMemory
from random import randint
from typing import ClassVar

import numpy as np
import torch.distributed as dict
import torch.utils.data
from PIL import Image
from torchvision.datasets import ImageFolder
from torchvision.transforms import transforms
from UltraDict import UltraDict

from config import cfg

imagenet_pca = {
    "eigval": np.asarray([0.2175, 0.0188, 0.0045]),
    "eigvec": np.asarray(
        [
            [-0.5675, 0.7192, 0.4009],
            [-0.5808, -0.0045, -0.8140],
            [-0.5836, -0.6948, 0.4203],
        ]
    ),
}


class Lighting(object):
    def __init__(self, alphastd, eigval=imagenet_pca["eigval"], eigvec=imagenet_pca["eigvec"]):
        self.alphastd = alphastd
        assert eigval.shape == (3,)
        assert eigvec.shape == (3, 3)
        self.eigval = eigval
        self.eigvec = eigvec

    def __call__(self, img):
        if self.alphastd == 0.0:
            return img
        rnd = np.random.randn(3) * self.alphastd
        rnd = rnd.astype("float32")
        v = rnd
        old_dtype = np.asarray(img).dtype
        v = v * self.eigval
        v = v.reshape((3, 1))
        inc = np.dot(self.eigvec, v).reshape((3,))
        img = np.add(img, inc)
        if old_dtype == np.uint8:
            img = np.clip(img, 0, 255)
        img = Image.fromarray(img.astype(old_dtype), "RGB")
        return img

    def __repr__(self):
        return self.__class__.__name__ + "()"


def _get_transforms():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    transform_train = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            Lighting(alphastd=0.1),
            transforms.ToTensor(),
            normalize,
        ]
    )

    transform_test = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return transform_train, transform_test


class timer:
    name: str
    data_idx: int
    padding: int
    enter_time: float
    worker_id: int
    statistics: ClassVar[defaultdict[str, tuple[int, float]]] = defaultdict(lambda: (0, 0.0))
    local_rank: int = cfg.local_rank

    def __init__(self, name: str, data_idx: int, padding: int = 0):
        self.name = name
        self.data_idx = data_idx
        self.padding = padding
        self.worker_id = torch.utils.data.get_worker_info().id

    def __enter__(self):
        self.enter_time = time.time()
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        consumed_time = time.time() - self.enter_time
        stat = type(self).statistics[self.name]
        norm_coef_ori = stat[0] / (stat[0] + 1)
        norm_coef_new = 1 / (stat[0] + 1)
        new_stat = stat[0] + 1, stat[1] * norm_coef_ori + consumed_time * norm_coef_new
        type(self).statistics[self.name] = new_stat
        print(
            f"<Rank: {self.local_rank}, Worker: {self.worker_id:02d}, Data: {self.data_idx:07d}> "
            f"{'':{self.padding}}{self.name.capitalize()}: {consumed_time:.8f} "
            f"(Avg[{new_stat[0]:07d}]: {new_stat[1]:.8f})",
            flush=True,
        )


# TODO: Merge index and cache into one class. Implement other dict methods. How about multi-node cases?
#  Add a option avoiding deleting the cache.
class DatasetMemCache:
    # noinspection PyMissingConstructor
    def __init__(self, name: str, size: int, max_count: int):
        self._data_name = f"{name}_data"
        self._index_name = f"{name}_index"

        if not cfg.is_ddp or cfg.local_rank == 0:
            # Ensure that the cache does not exist when creating a new one.
            self.clean_up()

            # Creating the in-memory-shared data cache.
            SharedMemory(name=self._data_name, create=True, size=size)

            # Creating the in-memory-shared index cache,
            # including the mapping of data index to its memory positions,
            # the current inserting position, the cached data count, and a flag indicating whether all data is cached.
            # The buffer size depends on a pseudo full index cache (without `position`, `count`, and `all_cached`).
            # We double the size of the pseudo cache in order to make sure that the full dump would not happen.
            # NOTE: The `UltraDict` utilizes `self.serializer.dumps((not delete, key, item))` as the dump format.
            buffer_size = (
                2
                * max_count
                * len(
                    pickle.dumps(
                        (
                            True,
                            randint(0, max_count),
                            (randint(0, size), randint(0, size)),
                        )
                    )
                )
            )
            #  We have to keep the reference of the initially created index cache via `auto_unlink=False`,
            #  or it would be deleted due to the `__del__` method of `UltraDict`.
            #  We use `shared_lock=True` to synchronize processes on all ranks.
            index_cache = UltraDict(
                name=self._index_name,
                create=True,
                buffer_size=buffer_size,
                auto_unlink=False,
                shared_lock=True,
            )
            index_cache["position"] = 0
            index_cache["count"] = 0
            index_cache["all_cached"] = False

        dict.barrier()

        self._data_cache = SharedMemory(name=self._data_name, create=False)
        self._index_cache = UltraDict(name=self._index_name, create=False)
        self._max_count = max_count

        # TODO: Currently, such clean up is buggy due to `self` reference. We need to fix it.
        weakref.finalize(self, self.clean_up)

    def clean_up(self):
        UltraDict.unlink_by_name(self._data_name, ignore_errors=True)
        UltraDict.unlink_by_name(self._index_name, ignore_errors=True)
        UltraDict.unlink_by_name(f"{self._index_name}_memory", ignore_errors=True)
        UltraDict.unlink_by_name(f"{self._index_name}_full", ignore_errors=True)

    def __setitem__(self, key: int, value: bytes) -> None:
        with self._index_cache.lock:
            if key in self._index_cache:
                raise KeyError(
                    f"Key {key} already exists in the index cache, which is not expected. "
                    f"We just need to cache each data once."
                )

            cur_position = self._index_cache["position"]
            new_position = cur_position + len(value)
            new_count = self._index_cache["count"] + 1

            self._data_cache.buf[cur_position:new_position] = value

            self._index_cache["position"] = new_position
            self._index_cache["count"] = new_count
            self._index_cache[key] = (cur_position, new_position)

            if new_count >= self._max_count:
                assert (
                    self._index_cache["all_cached"] is False
                ), "The `all_cached` flag has already been set, which is not expected."
                assert len(self._index_cache) == self._max_count + 3, (
                    f"The length of the full index cache is {len(self._index_cache)}, "
                    f"which is not equal to the max size {self._max_count + 3}."
                )
                self._index_cache["all_cached"] = True

    def __getitem__(self, key: int):
        # TODO: Exclusive lock w.r.t. `__setitem__`?
        start, end = self._index_cache[key]
        return self._data_cache.buf[start:end]

    def __del__(self):
        self.clean_up()

    @property
    def all_cached(self) -> bool:
        return self._index_cache["all_cached"]


def timer_image_folder_getitem(self: ImageFolder, index: int):
    path, target = self.samples[index]

    with timer("read_file", index, 4):
        with open(path, "rb") as f:
            img = f.read()

    with timer("image_convert", index):
        img = Image.open(io.BytesIO(img)).convert("RGB")

    if self.transform is not None:
        with timer("transform", index, 4):
            img = self.transform(img)

    if self.target_transform is not None:
        target = self.target_transform(target)

    return img, target


if cfg.load_to_mem:

    class ImagenetWithoutIndex(ImageFolder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

            self.split = os.path.basename(self.root)
            self.mem_name = kwargs.get("mem_name", "imagenet") + f"_{self.split}"

            # We allocate 200GB for the train split and 10GB for the val split.
            if self.split == "train":
                self.mem_size = 200 * 1024 * 1024 * 1024
            else:
                assert self.split == "val"
                self.mem_size = 10 * 1024 * 1024 * 1024

            self.mem_cache = DatasetMemCache(self.mem_name, self.mem_size, len(self.samples))

        def __getitem__(self, index):
            path, target = self.samples[index]

            if self.mem_cache.all_cached:
                img = self.mem_cache[index]
            else:
                with open(path, "rb") as f:
                    img = f.read()

                self.mem_cache[index] = img

            img = Image.open(io.BytesIO(img)).convert("RGB")

            if self.transform is not None:
                img = self.transform(img)

            if self.target_transform is not None:
                target = self.target_transform(target)

            return img, target

        if cfg.enable_loader_timer:
            __getitem__ = timer_image_folder_getitem

else:

    class ImagenetWithoutIndex(ImageFolder):
        if cfg.enable_loader_timer:
            __getitem__ = timer_image_folder_getitem


class ImagenetWithIndex(ImagenetWithoutIndex):
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index


__all__ = ["imagenet"]


def imagenet(**kwargs):
    assert cfg.dataset == "imagenet"

    transform_train, transform_test = _get_transforms()

    train_dataset = ImagenetWithIndex(os.path.join(cfg.data_path, "train"), transform=transform_train)
    val_dataset = ImagenetWithoutIndex(os.path.join(cfg.data_path, "val"), transform=transform_test)

    return train_dataset, val_dataset
