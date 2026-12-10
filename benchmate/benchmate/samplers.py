"""Samplers that keep one DataLoader iterator alive for the whole measured run.

Restarting a DataLoader iterator at every epoch drains the batches the workers loaded ahead:
the first steps of the next epoch then wait for the workers, which shows up as a periodic stall
in the measured rates (vjepa-gpus had one every 5 steps with 1000 clips over 8 GPUs).
"""
import torch


class RepeatSampler(torch.utils.data.Sampler):
    """Chain ``repeats`` passes of ``sampler`` into one, calling ``set_epoch`` before each pass.

    Wrap a ``DistributedSampler`` with it: every pass is still a fresh shuffled split of the
    dataset across ranks, but the loader iterator only ends after ``repeats`` passes.

    >>> sampler = RepeatSampler(DistributedSampler(dataset), repeats=epochs)
    >>> loader = DataLoader(dataset, sampler=sampler, ...)
    """

    def __init__(self, sampler, repeats=1000):
        self.sampler = sampler
        self.repeats = max(1, int(repeats))
        self.epoch = 0

    def set_epoch(self, epoch):
        # Base epoch: pass k of this iterator uses epoch (base * repeats + k)
        self.epoch = epoch

    def __iter__(self):
        for k in range(self.repeats):
            if hasattr(self.sampler, "set_epoch"):
                self.sampler.set_epoch(self.epoch * self.repeats + k)
            yield from self.sampler

    def __len__(self):
        return len(self.sampler) * self.repeats


def repeat_loader(loader, repeats=1000):
    """Rebuild ``loader`` (a plain sampler-based DataLoader) with its sampler wrapped in
    a RepeatSampler. Returns ``(new_loader, repeat_sampler)``."""
    sampler = RepeatSampler(loader.sampler, repeats)
    kwargs = dict(
        batch_size=loader.batch_size,
        drop_last=loader.drop_last,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        worker_init_fn=loader.worker_init_fn,
        timeout=loader.timeout,
    )
    if loader.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = loader.prefetch_factor
    return torch.utils.data.DataLoader(loader.dataset, sampler=sampler, **kwargs), sampler
