"""Image / video generation and image editing on vLLM-Omni (pass kind ``images``, benchserve.kinds): milabench runs
``vllm serve <model> --omni`` (milabench.commands.serving, backend vllm-omni), this client sends the requests and
pushes their timings to its own voir observer.

Tasks (``--task``):
  t2i   POST /v1/images/generations (JSON)
  t2v   POST /v1/videos/sync (multipart, answers the video bytes)
  edit  POST /v1/images/edits (multipart: the input image, the instruction, steps, guidance, seed)

Generation i uses the shared prompt i (t2i, t2v: benchmate.prompts.image_prompt) or the shared edit i (edit:
benchmate.prompts.edit), with seed benchmate.prompts.generation_seed(i): the same requests in every model and
engine (the ComfyUI pack uses the same ones), so the outputs each benchmark keeps compare request by request.

One step = ``--concurrency`` requests in flight; every generation is timed on its own. The metrics are the ComfyUI
pack's (``gen_seconds``, ``img_per_s`` = generations / s, images or clips), so the two engines compare on the same
settings (model, resolution, steps, guidance). The first outputs go to <bench>.outputs/ with prompts.json
(file -> prompt or instruction).
"""

import base64
import itertools
import json
import os
import sys
import threading
import time
import urllib.request
import uuid
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor


def post_json(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def post_multipart(url, fields, timeout, files=()):
    """fields: form values (None: left out); files: (field, path) pairs, sent as PNG uploads."""
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
             for key, value in fields.items() if value is not None]
    for field, path in files:
        with open(path, "rb") as f:
            data = f.read()
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
                     f'filename="{os.path.basename(path)}"\r\nContent-Type: image/png\r\n\r\n'.encode() + data + b"\r\n")
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


_state = {"index": 0, "kept": 0, "lock": threading.Lock()}


def keep_output(args, prompt, body):
    """The first ``--keep`` generations next to the run's results, <bench>.outputs/, with their prompts
    (prompts.json): the report shows what the model made, not only how fast."""
    from benchmate.benchserve import _milabench_config

    run_dir = os.environ.get("MILABENCH_DIR_RUN")
    if not run_dir:
        return
    with _state["lock"]:
        if _state["kept"] >= args.keep:
            return
        _state["kept"] += 1
        index = _state["kept"]
    if args.task == "t2v":  # /v1/videos/sync answers the MP4 itself
        data, filename = body, f"omni_{index:03d}.mp4"
    else:  # OpenAI images API: {"data": [{"b64_json": ...}]}
        item = (json.loads(body).get("data") or [{}])[0]
        if not item.get("b64_json"):
            return
        prefix = "omni_edit" if args.task == "edit" else "omni"
        data, filename = base64.b64decode(item["b64_json"]), f"{prefix}_{index:03d}.png"
    dest = os.path.join(run_dir, f"{_milabench_config().get('name') or 'omni'}.outputs")
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, filename), "wb") as f:
        f.write(data)
    with _state["lock"]:
        index_file = os.path.join(dest, "prompts.json")
        prompts = json.load(open(index_file)) if os.path.exists(index_file) else {}
        prompts[filename] = prompt
        json.dump(prompts, open(index_file, "w"), indent=1)


def next_index():
    with _state["lock"]:
        index = _state["index"]
        _state["index"] += 1
    return index


def request(args):
    """One generation; returns its wall time (s)."""
    from benchmate.prompts import edit, edit_input, generation_seed, image_prompt

    index = next_index()
    base = f"http://{args.host}:{args.port}"
    params = {"num_inference_steps": args.steps, "seed": generation_seed(index), "guidance_scale": args.guidance,
              "negative_prompt": args.negative_prompt}
    start = time.perf_counter()
    if args.task == "t2i":
        prompt = image_prompt(index)
        params = {k: v for k, v in params.items() if v is not None}
        out = post_json(f"{base}/v1/images/generations",
                        {"prompt": prompt, "size": f"{args.width}x{args.height}", "n": 1, **params}, args.timeout)
    elif args.task == "t2v":
        prompt = image_prompt(index)
        out = post_multipart(f"{base}/v1/videos/sync", {
            "prompt": prompt, "width": args.width, "height": args.height,
            "num_frames": args.num_frames, "fps": args.fps, **params,
        }, args.timeout)
    else:
        item = edit(index)
        prompt = item["instruction"]
        out = post_multipart(f"{base}/v1/images/edits", {
            "prompt": prompt, "n": 1, "size": f"{args.width}x{args.height}", "response_format": "b64_json",
            "true_cfg_scale": args.true_cfg, **params,
        }, args.timeout, files=[("image", edit_input(item["image"]))])
    elapsed = time.perf_counter() - start
    try:
        keep_output(args, prompt, out)
    except (OSError, ValueError) as exc:  # a sample is nice to have, never worth failing the benchmark
        print(f"could not keep the output: {exc}", flush=True)
    return elapsed


def prepare_voir():
    import torchcompat.core as accelerator
    from benchmate.monitor import bench_monitor
    from benchmate.observer import BenchObserver
    from benchmate.toggles import get_observation_count

    observer = BenchObserver(
        accelerator.Event,
        earlystop=get_observation_count(30),
        batch_size_fn=lambda x: 1,
        raise_stop_program=False,
        stdout=True,
    )
    return observer, bench_monitor


def arguments(argv):
    from benchmate.prompts import EDITS

    parser = ArgumentParser()
    parser.add_argument("--task", choices=["t2i", "t2v", "edit"], default="t2i")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MILABENCH_SERVE_PORT") or 8000))
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=None,
                        help="guidance_scale (distilled guidance for FLUX, CFG for the others)")
    parser.add_argument("--true-cfg", type=float, default=None, help="true_cfg_scale (edit: Qwen-Image-Edit's CFG)")
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=1, help="generations in flight per step")
    parser.add_argument("--warmup", type=int, default=1, help="untimed steps first (compile, graphs)")
    parser.add_argument("--max-steps", type=int, default=0, help="stop after N steps (0 = voir decides)")
    parser.add_argument("--keep", type=int, default=None,
                        help="outputs kept for the report (default: 4, edit: one per edit)")
    parser.add_argument("--timeout", type=float, default=3600)
    # the server side's, ignored here
    parser.add_argument("--ready-check-timeout-sec", type=float, default=None)
    args, _ = parser.parse_known_args(argv)
    if args.keep is None:
        default = len(EDITS) if args.task == "edit" else 4
        args.keep = int(os.environ.get("MILABENCH_KEEP_OUTPUTS", default))
    return args


def main(argv=None):
    args = arguments(sys.argv[1:] if argv is None else argv)
    label = {"t2v": "video", "edit": "edit"}.get(args.task, "image")

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        def step():
            return [job.result() for job in [pool.submit(request, args) for _ in range(args.concurrency)]]

        for _ in range(args.warmup):
            for dur in step():
                print(f"warmup {label}: {dur:.2f}s", flush=True)

        observer, monitor = prepare_voir()
        dataset = observer.loader(itertools.repeat(None), custom_step=False)
        with monitor():
            for i, _ in enumerate(dataset):
                t0 = time.perf_counter()
                durs = step()
                wall = time.perf_counter() - t0
                for dur in durs:
                    observer.record_metric(gen_seconds=dur, img_per_s=1.0 / dur, batch_size=1, task=args.task)
                if len(durs) > 1:
                    observer.record_metric(
                        step_images=len(durs),
                        step_wall_seconds=wall,
                        step_imgs_per_s=len(durs) / wall,
                        concurrency=args.concurrency,
                        batch_size=len(durs),
                    )
                if args.max_steps and i + 1 >= args.max_steps:
                    break
    return 0


# ---------------------------------------------------------------------------
# Pass kind ``images`` (benchserve.kinds)
# ---------------------------------------------------------------------------


def run_pass(bench_argv, spec, ctx):
    from benchmate.benchserve import _options

    return main([*bench_argv, *_options(spec.get("argv")), *_options(spec.get("images"))])


def prepare_passes(specs, ctx):
    """Nothing beyond the model (the serving prepare downloads it): the prompts and edit inputs ship with benchmate."""


if __name__ == "__main__":
    sys.exit(main())
