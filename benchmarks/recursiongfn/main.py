# This is the script run by milabench run (by default)
# It is possible to use a script from a GitHub repo if it is cloned using
# clone_subtree in the benchfile.py, in which case this file can simply
# be deleted.

import json
import os
import tempfile
from pathlib import Path
from typing import Callable

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "gflownet", "src"))

import numpy as np
import torch.nn as nn
import torchcompat.core as accelerator
from gflownet.config import Config, init_empty
from gflownet.models import bengio2021flow
from gflownet.tasks.seh_frag import SEHFragTrainer, SEHTask
from gflownet.utils.conditioning import TemperatureConditional
from gflownet.utils.misc import get_worker_device
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from benchmate.metrics import StopProgram
from benchmate.observer import BenchObserver


# The rate is nodes per second. The molecules grow as the policy learns, so the rate rises
# for about the first 35 steps (+25% on B200, +66% on MI355X) before it levels off: without a
# warmup the score depended on where the run stopped. 35 warmup steps, then 60 measured.
WARMUP_STEPS = 35
MEASURED_STEPS = 60


class SEHFragTrainerMonkeyPatch(SEHFragTrainer):
    def __init__(self, data, *args, **kwargs):
        self.data = data
        super().__init__(*args, **kwargs)
        self.dl = None
        self._resolved = None

        def batch_size(x):
            """Measures the batch size as the sum of all nodes in the batch.

            Called by the TimedIterator right after it gets the batch, before the loop body
            resolves it: resolve it here and hand that to _maybe_resolve_shared_buffer, so the
            count belongs to this batch (it was the previous batch's, and 0 for the first one).
            """
            batch = SEHFragTrainer._maybe_resolve_shared_buffer(self, x, self.dl)
            self._resolved = (x, batch)
            # total node count of the batched graph (no per-graph indexing, no device sync)
            return int(batch.x.shape[0])

        self.observer = BenchObserver(
            accelerator.Event,
            earlystop=WARMUP_STEPS + MEASURED_STEPS,
            warmup=WARMUP_STEPS,
            batch_size_fn=batch_size,
            # Stop the run when the observer has its measures. gflownet's run loop cycles the
            # loader, and restarting it after the early stop deadlocks: each worker locks its
            # shared buffer (mp_buffer_size) when it writes a batch and only the main process
            # unlocks it when it reads that batch, so the batches prefetched by the first loader
            # leave their buffers locked and the workers of the second one block on them forever.
            # (Before the warmup this was hidden: 65 logged rates went past voir's stop=60 and
            # milabench ended the process; 60 measured rates do not.)
            raise_stop_program=True,
            stdout=False,
        )

    def _maybe_resolve_shared_buffer(self, batch, dl):
        if self._resolved is not None and self._resolved[0] is batch:
            resolved = self._resolved[1]
            self._resolved = None
            return resolved
        return super()._maybe_resolve_shared_buffer(batch, dl)

    def step(self, loss: Tensor):
        original_output = super().step(loss)
        self.observer.record_loss(loss)
        return original_output

    def build_training_data_loader(self) -> DataLoader:
        original_output = super().build_training_data_loader()
        self.dl = original_output
        return self.observer.loader(original_output)

    def setup_task(self):
        self.task = SEHTaskMonkeyPatch(
            data=self.data,
            dataset=self.training_data,
            cfg=self.cfg,
            rng=self.rng,
            wrap_model=self._wrap_for_mp,
        )


class SEHTaskMonkeyPatch(SEHTask):
    """Allows us to specify the location of the original model download."""

    def __init__(
        self,
        data: str,
        dataset: Dataset,
        cfg: Config,
        rng: np.random.Generator = None,
        wrap_model: Callable[[nn.Module], nn.Module] = None,
    ):
        self._wrap_model = wrap_model
        self.rng = rng
        self.models = self._load_task_models(data)
        self.dataset = dataset
        self.temperature_conditional = TemperatureConditional(cfg, rng)
        self.num_cond_dim = self.temperature_conditional.encoding_size()

    def _load_task_models(self, data):
        model = bengio2021flow.load_original_model(
            cache=True,
            location=Path(os.path.join(data, "bengio2021flow_proxy.pkl.gz")),
        )
        model.to(get_worker_device())
        model = self._wrap_model(model)
        return {"seh": model}


def _instance_log_dir() -> str:
    """Private sqlite/log dir for this process.

    gflownet always writes ``{log_dir}/generated_mols_{worker}.db`` and
    ``CREATE TABLE results``. Parallel ``per_gpu`` jobs must not share that
    path; we do not patch the third-party logger.
    """
    extra = os.getenv("MILABENCH_DIR_EXTRA") or tempfile.gettempdir()
    tag = "run"
    raw = os.environ.get("MILABENCH_CONFIG")
    if raw:
        try:
            tag = ".".join(json.loads(raw).get("tag") or ["run"])
        except (json.JSONDecodeError, TypeError):
            pass
    root = os.path.join(extra, "recursiongfn")
    os.makedirs(root, exist_ok=True)
    return tempfile.mkdtemp(prefix=f"{tag}.", dir=root)


def main(
    data:str, batch_size: int, num_workers: int, num_steps: int, layer_width: int, num_layers: int
):
    # This script runs on an A100 with 8 cpus and 32Gb memory, but the A100 is probably
    # overkill here. VRAM peaks at 6Gb and GPU usage peaks at 25%.

    config = init_empty(Config())
    config.print_every = 1
    config.log_dir = _instance_log_dir()
    config.device = accelerator.fetch_device(0)  # This is your CUDA device.
    config.overwrite_existing_exp = True

    config.num_training_steps = num_steps  # Change this to train for longer.
    config.checkpoint_every = 0
    config.validate_every = 0
    config.num_final_gen_steps = 0
    config.opt.lr_decay = 20_000
    config.opt.clip_grad_type = "total_norm"
    config.algo.sampling_tau = 0.9
    config.cond.temperature.sample_dist = "constant"
    config.cond.temperature.dist_params = [64.0]
    config.replay.use = False

    # Things it may be fun to play with.
    config.num_workers = num_workers
    config.model.num_emb = layer_width
    config.model.num_layers = num_layers
    batch_size = batch_size

    if config.replay.use:
        config.algo.num_from_policy = 0
        config.replay.num_new_samples = batch_size
        config.replay.num_from_replay = batch_size
    else:
        config.algo.num_from_policy = batch_size

    # 32Mb was sized for the default batch (128); a batch of 256 needs just over 32Mb,
    # so grow it with the batch (with headroom) for the resized runs
    config.mp_buffer_size = max(32, 64 * int(batch_size) // 128 + 8) * 1024**2
    trial = SEHFragTrainerMonkeyPatch(data, config, print_config=False)
    try:
        trial.run()
    except StopProgram:
        pass
    finally:
        # stops the sampling workers: left running, they keep the process from exiting
        trial.terminate()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Description of your program")
    parser.add_argument("-b", "--batch_size", help="Batch Size", default=128)
    parser.add_argument("-n", "--num_workers", help="Number of Workers", default=8)
    parser.add_argument(
        "-s", "--num_steps", help="Number of Training Steps", default=100
    )
    parser.add_argument(
        "-w", "--layer_width", help="Width of each policy hidden layer", default=128
    )
    parser.add_argument("-l", "--num_layers", help="Number of hidden layers", default=4)
    parser.add_argument(
        "--data",
        type=str,
        default=os.getenv("MILABENCH_DIR_DATA", None),
        help="Dataset path",
    )
    args = parser.parse_args()

    main(
        args.data,
        args.batch_size,
        args.num_workers,
        args.num_steps,
        args.layer_width,
        args.num_layers,
    )
