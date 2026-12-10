import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
import torchcompat.core as accelerator
from bench.models import models
from pcqm4m_subset import PCQM4Mv2Subset
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_max_pool

from benchmate.dataset import RepeatDataset
from benchmate.observer import BenchObserver


def parser():
    parser = argparse.ArgumentParser(description="Geometric GNN")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        metavar="N",
        help="input batch size for training (default: 16)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        metavar="N",
        help="Number of epochs to train (default: 20)",
    )
    parser.add_argument("--model", type=str, help="GNN name", required=True)
    parser.add_argument(
        "--num-samples",
        type=int,
        help="Number of samples to process in the dataset",
        default=10000,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        metavar="LR",
        help="learning rate (default: 0.0001)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        metavar="S",
        help="random seed (default: 1234)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="number of workers for data loading",
    )
    parser.add_argument(
        "--use3d",
        action="store_true",
        default=False,
        help="Use 3D coordinates with data",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=os.getenv("MILABENCH_DIR_DATA", None),
        help="Dataset path",
    )
    return parser


def train_degree(train_dataset, max_samples=2000):
    from torch_geometric.utils import degree

    # Degree stats only need a subset; scanning the full set blocks GPU for minutes.
    n = min(len(train_dataset), max_samples)

    # Compute the maximum in-degree in the training data.
    max_degree = -1
    for i in range(n):
        data = train_dataset[i]
        try:
            if data is None or data.edge_index is None:
                continue
            d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
            max_degree = max(max_degree, int(d.max()))
        except (TypeError, IndexError):
            pass

    if max_degree < 0:
        raise RuntimeError(
            "Could not compute degree from training data. "
            "All samples may be corrupted — try re-running prepare."
        )

    # Compute the in-degree histogram tensor
    deg = torch.zeros(max_degree + 1, dtype=torch.long)
    for i in range(n):
        data = train_dataset[i]
        try:
            if data is None or data.edge_index is None:
                continue
            d = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
            deg += torch.bincount(d, minlength=deg.numel())
        except (TypeError, IndexError):
            pass

    return deg


def mean(self):
    import numpy as np
    return np.mean([self.get(i).y for i in range(len(self))])

def std(self):
    import numpy as np
    return np.std([self.get(i).y for i in range(len(self))])


def main():
    args = parser().parse_args()

    def batch_size(x):
        # assert len(x.batch.unique()) == int(x.batch[-1] - x.batch[0] + 1)
        return int(x.batch[-1] - x.batch[0] + 1)

    observer = BenchObserver(batch_size_fn=batch_size)

    base_dataset = PCQM4Mv2Subset(args.num_samples, args.root)
    if len(base_dataset) < args.num_samples * 0.5:
        print(
            f"WARNING: requested --num-samples={args.num_samples} but the prepared "
            f"dataset at {args.root} only has {len(base_dataset)} usable entries — "
            "training will run through far fewer real batches than expected "
            "(RepeatDataset just cycles the same small set). Delete the 'processed' "
            "folder there to force a rebuild at the requested size."
        )
    train_dataset = RepeatDataset(base_dataset)
    degree = train_degree(base_dataset)

    sample = next(iter(base_dataset))

    info = models[args.model](
        args,
        sample=sample,
        degree=lambda: degree,
    )

    TRAIN_mean, TRAIN_std = (
        mean(base_dataset).item(),
        std(base_dataset).item(),
    )

    dataloader_kwargs = {}
    if args.num_workers > 0:
        # Collating 4096 graphs takes longer than a PNA step: with no workers it ran in the
        # main process and the steps alternated fast/slow on every platform
        dataloader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        **dataloader_kwargs,
    )

    device = accelerator.fetch_device(0)
    model = info.model.to(device)

    criterion = nn.L1Loss()

    # set up optimizer
    # different learning rate for different part of GNN
    model_param_group = [{"params": model.parameters(), "lr": args.lr}]
    # fused: one kernel for the whole update (the steps are tiny, launch bound)
    optimizer = optim.Adam(model_param_group, lr=args.lr, weight_decay=0, fused=torch.cuda.is_available())

    lr_scheduler = None
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    num_batches = len(train_loader)
    loader = observer.loader(train_loader)

    model.train()  # No eval ever.
    for epoch in range(1, args.epochs + 1):
        for step, batch in enumerate(loader):
            # graph count read on the CPU copy: int() of a device tensor syncs every step
            bs = batch_size(batch)
            batch = batch.to(device, non_blocking=True)

            if args.use3d:
                molecule_repr = model(z=batch.z, pos=batch.pos, batch=batch.batch)
            else:
                molecule_repr = model(
                    x=batch.x.type(torch.float),
                    batch=batch.batch,
                    edge_index=batch.edge_index,
                    batch_size=bs,
                )
                molecule_repr = global_max_pool(molecule_repr, batch.batch)

            pred = molecule_repr.squeeze()

            B = pred.size()[0]
            y = batch.y.view(B, -1)
            # normalize
            y = (y - TRAIN_mean) / TRAIN_std

            loss = criterion(pred, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            lr_scheduler.step(epoch - 1 + step / num_batches)

            observer.record_loss(loss)

        lr_scheduler.step()

        if loader.is_done():
            break


if __name__ == "__main__":
    main()
