import argparse
import os

import torch
import torch.cuda.amp
import torchcompat.core as accelerator
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data.distributed import DistributedSampler


def generate_tensors(batch_size, shapes, device):
    """
    Examples
    --------

    >>> generate_tensors(128, [(3, 224, 224), (1000)], "cuda")
    [Tensor((128, 3, 224, 223)), Tensor(128, 1000)]

    >>> generate_tensors(128, [("x", (3, 224, 224)), ("y", (1000,))], "cuda")
    {"x": Tensor((128, 3, 224, 223))  "y": Tensor(128, 1000)}
    """
    tensors = []
    if len(shapes[0]) == 2:
        tensors = dict()

    for kshape in shapes:
        if len(kshape) == 2:
            key, shape = kshape
            tensors[key] = torch.randn((batch_size, *shape), device=device)
        else:
            tensors.append(torch.randn((batch_size, *kshape), device=device))

    return tensors


def generate_tensor_classification(original_model, batch_size, in_shape, device):
    # torchvision --optim inductor hands over a plain function (already on the device)
    model = original_model.to(device=device) if hasattr(original_model, "to") else original_model
    inp = torch.randn((batch_size, *in_shape), device=device)
    out = torch.rand_like(model(inp))
    return inp, out


class FakeInMemoryDataset:
    def __init__(self, producer, batch_size, batch_count):
        self.data = [producer(i) for i in range(batch_size * batch_count)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]


class FakeImageClassification(FakeInMemoryDataset):
    def __init__(self, shape, batch_size, batch_count):
        def producer(i):
            return (torch.randn(shape), i % 1000)

        super().__init__(producer, batch_size, batch_count)


class SyntheticData:
    def __init__(self, tensors, n, fixed_batch):
        self.n = n
        self.tensors = tensors
        self.fixed_batch = fixed_batch

    def __iter__(self):
        if self.fixed_batch:
            for _ in range(self.n):
                yield self.tensors

        else:
            for _ in range(self.n):
                yield [torch.rand_like(t) for t in self.tensors]

    def __len__(self):
        return self.n


def dali(folder, batch_size, num_workers, rank=0, world_size=1):
    import nvidia.dali.fn as fn
    import nvidia.dali.types as types
    from nvidia.dali.pipeline import pipeline_def
    from nvidia.dali.plugin.pytorch import DALIGenericIterator

    @pipeline_def(num_threads=num_workers, device_id=0)
    def get_dali_pipeline():
        images, labels = fn.readers.file(
            file_root=folder,
            random_shuffle=True,
            name="Reader",
            shard_id=rank,
            num_shards=world_size,
        )

        # decode data on the GPU
        images = fn.decoders.image_random_crop(
            images,
            device="mixed",
            output_type=types.RGB,
        )
        # the rest of processing happens on the GPU as well
        images = fn.resize(images, resize_x=256, resize_y=256)
        images = fn.crop_mirror_normalize(
            images,
            crop_h=224,
            crop_w=224,
            mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
            std=[0.229 * 255, 0.224 * 255, 0.225 * 255],
            mirror=fn.random.coin_flip(),
        )
        return images, labels

    train_data = DALIGenericIterator(
        [get_dali_pipeline(batch_size=batch_size)],
        ["data", "label"],
        reader_name="Reader",
    )

    class Adapter:
        def __init__(self, iter):
            self.iter = iter

        class sampler:
            @staticmethod
            def set_epoch(epoch):
                pass

        def __len__(self):
            return len(self.iter)

        def __iter__(self):
            for data in self.iter:
                x, y = data[0]["data"], data[0]["label"]
                yield x, torch.squeeze(y, dim=1).type(torch.LongTensor)

    return Adapter(train_data)


def pytorch_fakedataset(folder, batch_size, num_workers):
    train = FakeImageClassification((3, 224, 224), batch_size, 60)

    return torch.utils.data.DataLoader(
        train,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=True,
    )


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def image_transforms_uint8():
    """Same augmentation as image_transforms, without ToTensor + Normalize.

    The workers return uint8 CHW tensors: 4x less to pin and copy to the GPU, and the float
    conversion + normalization (2 full passes over the image on the CPU) run on the GPU
    instead, see GPUNormalize.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.PILToTensor(),
        ]
    )


class GPUNormalize:
    """uint8 NCHW batch (from image_transforms_uint8) -> normalized float batch on the device.

    Equivalent to ToTensor + Normalize, applied to the whole batch in a few fused kernels.
    """

    def __init__(self, device, dtype=torch.float, memory_format=torch.contiguous_format):
        self.device = device
        self.dtype = dtype
        self.memory_format = memory_format
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1) * 255
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1) * 255
        self.scale = (1.0 / std)
        self.shift = (-mean / std)

    def __call__(self, batch):
        batch = batch.to(self.device, non_blocking=True)
        if batch.dtype == torch.uint8:
            batch = torch.addcmul(self.shift, batch.float(), self.scale)
        return batch.to(dtype=self.dtype, memory_format=self.memory_format)


def image_transforms():
    normalize = transforms.Normalize(
        mean=IMAGENET_MEAN, std=IMAGENET_STD
    )
    data_transforms = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return data_transforms


class CyclingShuffleSampler(torch.utils.data.Sampler):
    """Shuffle without replacement; start a fresh permutation when exhausted.

    Unlike ``RandomSampler(replacement=True)``, each pass visits every index
    exactly once before any repeat, which keeps disk reads as diverse as
    possible. Unlike ``RandomSampler(replacement=False)``, iteration continues
    across multiple passes until ``num_samples`` indices are yielded.
    """

    def __init__(self, data_source, num_samples=None, seed=0):
        self.data_source = data_source
        self.num_samples = num_samples if num_samples is not None else len(data_source)
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        n = len(self.data_source)
        if n == 0:
            return iter([])

        yielded = 0
        while yielded < self.num_samples:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self._epoch)
            self._epoch += 1
            for idx in torch.randperm(n, generator=generator).tolist():
                yield idx
                yielded += 1
                if yielded >= self.num_samples:
                    return

    def __len__(self):
        return self.num_samples


def pytorch(folder, batch_size, num_workers, distributed=False, epochs=60, rank=None, world_size=None, uint8=False):
    train = datasets.ImageFolder(folder, image_transforms_uint8() if uint8 else image_transforms())

    kwargs = {"shuffle": True}
    if distributed:
        kwargs["sampler"] = DistributedSampler(train, rank=rank, num_replicas=world_size)
        kwargs["shuffle"] = False

    # Cycle full shuffled passes (no replacement within a pass) so we touch
    # the most unique samples before repeating — better for disk/IO realism
    # than RandomSampler(replacement=True), while still covering many epochs.
    if not distributed:
        kwargs["sampler"] = CyclingShuffleSampler(
            train, num_samples=len(train) * epochs
        )
        kwargs["shuffle"] = False

    return torch.utils.data.DataLoader(
        train,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        **kwargs,
    )


def synthetic(model, batch_size, fixed_batch):
    return SyntheticData(
        tensors=generate_tensor_classification(
            model, batch_size, (3, 244, 244), device=accelerator.fetch_device(0)
        ),
        n=1000,
        fixed_batch=fixed_batch,
    )


def synthetic_fixed(*args):
    return synthetic(*args, fixed_batch=True)


def synthetic_random(*args):
    return synthetic(*args, fixed_batch=False)


def dataloader_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="input batch size for training (default: 16)",
    )
    parser.add_argument(
        "--loader",
        type=str,
        help="Dataloader implementation (dali, pytorch, synthetic_fixed, synthetic_random)",
        default="pytorch",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="number of workers for data loading",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=os.environ.get("MILABENCH_DIR_DATA", None),
        help="data directory",
    )


def data_folder(args):
    if not args.data:
        data_directory = os.environ.get("MILABENCH_DIR_DATA", None)
        if data_directory:
            args.data = os.path.join(data_directory, "FakeImageNet")
    return args.data


def imagenet_dataloader(args, model, rank=0, world_size=1, uint8=False):
    """uint8=True: the "pytorch" loader yields uint8 images, normalize them with GPUNormalize"""
    if args.loader == "synthetic_random":
        return synthetic(model=model, batch_size=args.batch_size, fixed_batch=False)

    if args.loader == "synthetic_fixed":
        return synthetic(model=model, batch_size=args.batch_size, fixed_batch=True)

    if args.loader == "pytorch_fakedataset":
        return pytorch_fakedataset(
            None, batch_size=args.batch_size, num_workers=args.num_workers
        )

    folder = os.path.join(data_folder(args), "train")

    if args.loader == "dali":
        return dali(folder, args.batch_size, args.num_workers, rank, world_size)

    return pytorch(folder, args.batch_size, args.num_workers,
                   distributed=world_size > 1, rank=rank, world_size=world_size, uint8=uint8)



from dataclasses import dataclass, asdict
from copy import deepcopy

@dataclass
class Dataloader:
    """
    
    Specify the common configuration of the dataloader
    >>> helper = LazyDataLoader(num_workers=8, pin_memory=True, collate_fn)

    Instantiate the loader for each split
    >>> train = helper.dataloader(train, batch_size=128, shuffle=True)

    >>> vali = helper.dataloader(validation, batch_size=1024, shuffle=False)

    """
    @dataclass
    class Arguments:
        batch_size: int = 1
        shuffle: bool = False
        num_workers: int = 0
        pin_memory: bool = False
        drop_last: bool = False
        timeout: float = 0
        prefetch_factor: int = None
        persistent_workers: bool = False
        pin_memory_device: str = ''

    argparse_arguments = Arguments()

    def __init__(self, 
            dataset: 'Dataset',
            sampler: 'Sampler' = None,
            batch_sampler: 'BatchSampler' = None,
            generator=None,
            worker_init_fn=None,
            multiprocessing_context=None,
            collate_fn=None,
            **kwargs
        ):
        self.base_args = {
            "dataset": dataset,
            "sampler": sampler,
            "batch_sampler": batch_sampler,
            "generator": generator,
            "worker_init_fn": worker_init_fn,
            "multiprocessing_context": multiprocessing_context,
            "collate_fn": collate_fn,
            **kwargs
        }

        defaults = asdict(Dataloader.Arguments())
        argparse = asdict(self.argparse_arguments)

        for k in defaults.keys():
            vdef = defaults.get(k)
            vset = argparse.get(k)
            vcode = self.base_args.get(k)

            if vcode is None:
                self.base_args[k] = vset
            else:
                # code set the arguments and it is different from the default
                if vcode != vdef and vset == vdef:
                    self.base_args[k] = vcode

                # code set the arguments but it is the default 
                if vcode == vdef and vset != vdef:
                    self.base_args[k] = vset

                if vcode != vdef and vset != vdef:
                    print(f"ambiguous value for {k} code set {vcode} argparse set {vset} default is {vdef}")
                    self.base_args[k] = vset

    def dataloader(self, **kwargs):
        from torch.utils.data import DataLoader
        args = deepcopy(self.base_args)
        args.update(kwargs)
        return DataLoader(**args)

    def train(self, **kwargs):
        kwargs.setdefault("shuffle", True)
        return self.dataloader(**kwargs)

    def validation(self, **kwargs):
        kwargs.setdefault("shuffle", False)
        return self.dataloader(**kwargs)
    
    def test(self, **kwargs):
        kwargs.setdefault("shuffle", False)
        return self.dataloader(**kwargs)