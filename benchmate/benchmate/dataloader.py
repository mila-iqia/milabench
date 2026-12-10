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


class _EncodedImageFolder(datasets.ImageFolder):
    """ImageFolder returning the encoded file (uint8 1D tensor) instead of a decoded image"""

    def __getitem__(self, index):
        from torchvision.io import read_file

        path, target = self.samples[index]
        return read_file(path), target


def _cpu_decode_fraction():
    import os
    return float(os.environ.get("BENCHMATE_CPU_DECODE_FRACTION", "0.4"))


def _cpu_decode_augment(data, size=224):
    """Same augmentation as GPUDecodeAugment, done in the worker: -> uint8 [3, size, size]"""
    from torchvision.io import decode_jpeg, ImageReadMode
    import torchvision.transforms.v2.functional as F

    img = decode_jpeg(data, mode=ImageReadMode.RGB)
    top, left, h, w = transforms.RandomResizedCrop.get_params(img, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3))
    img = F.resized_crop(img, top, left, h, w, [size, size], antialias=True)
    if torch.rand(1).item() < 0.5:
        img = F.horizontal_flip(img)
    return img


def _collate_encoded(batch):
    """-> (flat encoded, lengths, (heights, widths), cpu images), targets

    nvjpeg on the GPU caps at ~4500 img/s per process (host side Huffman decoding, serialized),
    the CPU workers have spare cores: the workers decode + augment the first part of the batch
    (BENCHMATE_CPU_DECODE_FRACTION), the GPU decodes the rest. Targets keep the batch order.
    """
    images, targets = zip(*batch)
    k = int(round(len(images) * _cpu_decode_fraction()))
    if k > 0:
        cpu = torch.stack([_cpu_decode_augment(img) for img in images[:k]])
    else:
        cpu = torch.empty(0, 3, 224, 224, dtype=torch.uint8)
    rest = images[k:]
    sizes = [GPUDecodeAugment._jpeg_size(img) for img in rest]
    # one flat buffer: a list of tensors costs one shared-memory fd per image between the
    # worker and the main process, enough to run out of fds (EBADF) at a large batch size
    lengths = torch.tensor([len(img) for img in rest], dtype=torch.long)
    flat = torch.cat(rest) if rest else torch.empty(0, dtype=torch.uint8)
    return (flat, lengths, sizes, cpu), torch.tensor(targets)


class GPUDecodeAugment:
    """Decode a batch of JPEG on the GPU (nvjpeg) and apply the train augmentation there.

    Same augmentation as image_transforms: RandomResizedCrop(224) (scale 0.08-1, ratio 3/4-4/3,
    bilinear) + RandomHorizontalFlip + Normalize; the crops of the whole batch are resampled in one
    roi_align kernel instead of one resize per image on the CPU.
    """

    def __init__(self, device, dtype=torch.float, memory_format=torch.contiguous_format, size=224):
        self.device = device
        self.size = size
        self.normalize = GPUNormalize(device, dtype=dtype, memory_format=memory_format)

    def crop_boxes(self, heights, widths, tries=10):
        """RandomResizedCrop.get_params for a whole batch, vectorized (same distribution)

        Returns [n, 5] boxes (batch index, x1, y1, x2, y2) for roi_align.
        """
        import math

        n = len(heights)
        h = torch.tensor(heights, dtype=torch.float).view(n, 1)
        w = torch.tensor(widths, dtype=torch.float).view(n, 1)
        area = h * w

        scale = torch.empty(n, tries).uniform_(0.08, 1.0)
        log_ratio = torch.empty(n, tries).uniform_(math.log(3 / 4), math.log(4 / 3))
        target_area = area * scale
        ratio = torch.exp(log_ratio)
        cw = torch.round(torch.sqrt(target_area * ratio))
        ch = torch.round(torch.sqrt(target_area / ratio))
        valid = (cw > 0) & (ch > 0) & (cw <= w) & (ch <= h)

        # first valid try, like the loop of get_params
        first = torch.argmax(valid.int(), dim=1, keepdim=True)
        any_valid = valid.any(dim=1)
        cw = cw.gather(1, first).squeeze(1)
        ch = ch.gather(1, first).squeeze(1)
        h, w = h.squeeze(1), w.squeeze(1)

        # fallback: central crop (ratio clamped to [3/4, 4/3])
        in_ratio = w / h
        fb_w = torch.where(in_ratio < 3 / 4, w, torch.where(in_ratio > 4 / 3, torch.round(h * 4 / 3), w))
        fb_h = torch.where(in_ratio < 3 / 4, torch.round(w / (3 / 4)), h)
        cw = torch.where(any_valid, cw, fb_w)
        ch = torch.where(any_valid, ch, fb_h)

        top = torch.where(any_valid, torch.floor(torch.rand(n) * (h - ch + 1)), torch.round((h - ch) / 2))
        left = torch.where(any_valid, torch.floor(torch.rand(n) * (w - cw + 1)), torch.round((w - cw) / 2))

        idx = torch.arange(n, dtype=torch.float)
        return torch.stack([idx, left, top, left + cw, top + ch], dim=1)

    def __call__(self, batch, chunk=512):
        """batch: (encoded images, sizes) from _collate_encoded"""
        from torchvision.io import decode_jpeg, ImageReadMode
        from torchvision.ops import roi_align

        flat, lengths, sizes, cpu = batch
        cpu = cpu.to(self.device, non_blocking=True).float()
        if len(lengths) == 0:
            n = self.normalize
            return torch.addcmul(n.shift, cpu, n.scale).to(dtype=n.dtype, memory_format=n.memory_format)
        encoded = list(torch.split(flat, lengths.tolist()))
        boxes = self.crop_boxes(*zip(*sizes)).to(self.device, non_blocking=True)

        outs = []
        # chunks: the decoded images are bigger than the crops, keep the extra memory small
        for start in range(0, len(encoded), chunk):
            images = decode_jpeg(encoded[start:start + chunk], device=self.device, mode=ImageReadMode.RGB)
            b = boxes[start:start + chunk].clone()
            b[:, 0] -= start
            if len({tuple(img.shape) for img in images}) == 1:
                # one kernel for the chunk (FakeImageNet: every image has the same size)
                outs.append(roi_align(torch.stack(images).float(), b, output_size=self.size,
                                      spatial_scale=1.0, sampling_ratio=2, aligned=True))
            else:
                b[:, 0] = 0
                outs.extend(
                    roi_align(img.unsqueeze(0).float(), b[k:k + 1], output_size=self.size,
                              spatial_scale=1.0, sampling_ratio=2, aligned=True)
                    for k, img in enumerate(images)
                )
            del images
        out = torch.cat(outs)

        flip = torch.rand(out.shape[0], device=self.device) < 0.5
        out = torch.where(flip.view(-1, 1, 1, 1), out.flip(3), out)
        # images decoded + augmented by the workers first: same order as the targets
        out = torch.cat([cpu, out])

        # out holds float values in [0, 255]: same normalization as the uint8 path
        n = self.normalize
        out = torch.addcmul(n.shift, out, n.scale)
        return out.to(dtype=n.dtype, memory_format=n.memory_format)

    def prefetch(self, loader, threads=3):
        """Yield (images, targets) on the device, `threads` batches decoded ahead.

        nvjpeg does the Huffman decoding on the host, ~0.2 ms per image on one thread: in the
        main thread it caps a GPU at ~5000 img/s. The torch ops release the GIL, so a few
        threads decode several batches at once, each on its own stream, while the GPU trains.
        """
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        streams = [torch.cuda.Stream(self.device) for _ in range(threads)]

        def work(k, batch):
            inp, target = batch
            stream = streams[k % threads]
            with torch.cuda.stream(stream):
                out = self(inp)
                target = target.to(self.device, non_blocking=True)
                done = torch.cuda.Event()
                done.record(stream)
            return out, target, done, stream

        pending = deque()
        with ThreadPoolExecutor(threads) as pool:
            for k, batch in enumerate(loader):
                pending.append(pool.submit(work, k, batch))
                if len(pending) < threads:
                    continue
                yield self._take(pending.popleft())
            while pending:
                yield self._take(pending.popleft())

    @staticmethod
    def _take(future):
        out, target, done, stream = future.result()
        main = torch.cuda.current_stream()
        main.wait_event(done)
        # allocated on the side stream, used on the main one: keep the memory until it is done
        out.record_stream(main)
        target.record_stream(main)
        return out, target

    @staticmethod
    def _jpeg_size(data):
        """(height, width) from the JPEG header (SOFn marker), without decoding"""
        buf = data[:4096].numpy().tobytes() if hasattr(data, "numpy") else bytes(data[:4096])
        i = 2
        while i < len(buf):
            if buf[i] != 0xFF:
                i += 1
                continue
            marker = buf[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h = (buf[i + 5] << 8) | buf[i + 6]
                w = (buf[i + 7] << 8) | buf[i + 8]
                return h, w
            seg = (buf[i + 2] << 8) | buf[i + 3]
            i += 2 + seg
        raise ValueError("not a JPEG")


def pytorch_gpu_decode(folder, batch_size, num_workers, epochs=60):
    """The workers only read the files, decoding + augmentation run on the GPU (GPUDecodeAugment)"""
    train = _EncodedImageFolder(folder)
    sampler = CyclingShuffleSampler(train, num_samples=len(train) * epochs)
    return torch.utils.data.DataLoader(
        train,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler=sampler,
        collate_fn=_collate_encoded,
        prefetch_factor=4 if num_workers > 0 else None,
    )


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
        # One iterator for all the epochs: restarting it at each epoch boundary stalls the
        # first steps of the next epoch while the workers refill (see benchmate.samplers)
        from benchmate.samplers import RepeatSampler
        kwargs["sampler"] = RepeatSampler(
            DistributedSampler(train, rank=rank, num_replicas=world_size), repeats=epochs
        )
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
        # the epochs loops (DDP) would restart the workers otherwise
        persistent_workers=num_workers > 0,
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
        help="Dataloader implementation (dali, pytorch, pytorch_gpu_decode, synthetic_fixed, synthetic_random)",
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

    if args.loader == "pytorch_gpu_decode":
        # batches of (encoded images, sizes): decode + augment them with GPUDecodeAugment
        assert world_size == 1, "pytorch_gpu_decode: single process only"
        return pytorch_gpu_decode(folder, args.batch_size, args.num_workers)

    if args.loader == "dali":
        return dali(folder, args.batch_size, args.num_workers, rank, world_size)

    return pytorch(folder, args.batch_size, args.num_workers,
                   distributed=world_size > 1, rank=rank, world_size=world_size, uint8=uint8,
                   epochs=getattr(args, "epochs", 60) or 60)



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