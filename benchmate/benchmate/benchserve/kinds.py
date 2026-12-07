"""Client pass kinds: what a ``client.passes`` entry runs against the served model.

A pass names its kind by a key of its spec, the kind's options as the value::

    client:
      kind: speech              # optional: the kind of the passes without a kind key (and of an entry
                                # without passes); unset: vLLM's serving benchmark (a throughput pass)
      passes:
        - {name: c8, argv: {--max-concurrency: 8}}                    # throughput (vllm bench serve)
        - {name: gsm8k, eval: {tasks: [gsm8k]}}                       # lm-eval
        - {name: ocr-quick, docparse: {mode: quality, tier: quick}}   # document parsing
        - ...

Every kind is a module of benchmate.benchserve with two functions, imported only when a pass of that kind runs
or is prepared (the milabench process reads this table without vLLM or the clients' dependencies):

    run_pass(bench_argv, spec, ctx)     one pass; bench_argv is the client argv (--host, --port, --model,
                                        ...), spec the pass entry, ctx a `PassContext`
    prepare_passes(specs, ctx)          everything the offline runs of these passes need (datasets, tools,
                                        models); ctx a `PrepareContext`

score: the pass reports scores (accuracy, solve rate), not a rate: its benchmark is tagged nolog, or the report
counts it as a failed run. own_monitor: the pass runs its own voir observer (step loop, early stop), not the
serving benchmark's.
"""

from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class PassKind:
    key: str
    module: str
    score: bool | Callable[[dict], bool] = False
    own_monitor: bool = False
    run: str = "run_pass"
    prepare: str | None = "prepare_passes"

    def is_score(self, spec: dict) -> bool:
        return self.score(spec.get(self.key) or {}) if callable(self.score) else bool(self.score)

    def load(self):
        return importlib.import_module(self.module)

    def run_pass(self, bench_argv, spec, ctx):
        return getattr(self.load(), self.run)(bench_argv, spec, ctx)

    def prepare_passes(self, specs, ctx):
        if self.prepare is not None:
            getattr(self.load(), self.prepare)(specs, ctx)


@dataclass
class PassContext:
    """What a pass runner gets besides its argv and spec."""

    # several passes in one process, each recorded to its own .data file (benchserve.PassRecorder)
    record: bool = False
    # lm-eval include path (the pack's eval_tasks folder)
    eval_tasks: str | None = None
    # vLLM serving benchmark hooks (samples_hook, parser_hook), for throughput passes
    hooks: dict = field(default_factory=dict)


@dataclass
class PrepareContext:
    """What a kind's prepare gets: the argv of the server and the client (as the run's) and the config."""

    server_argv: list[str] = field(default_factory=list)
    client_argv: list[str] = field(default_factory=list)
    config: dict = field(default_factory=dict)

    @property
    def model(self) -> str | None:
        """The served model: the server argv's first positional (``vllm serve <model>``), else --model."""
        from benchmate.benchserve import _flag

        for i, arg in enumerate(self.server_argv):
            if arg.startswith("-"):
                continue
            previous = self.server_argv[i - 1] if i else ""
            if previous.startswith("-") and "=" not in previous:
                continue  # a flag's value
            return arg
        return _flag(self.client_argv, "--model")


_KINDS = [
    # lm-eval (benchserve.run_eval)
    PassKind("eval", "benchmate.benchserve.kinds", score=True, run="_run_eval", prepare=None),
    # QualityBench, SWE-bench agent, Terminal-Bench, BFCL
    PassKind("quality", "benchmate.benchserve.kinds", score=True, run="_run_quality", prepare="_prepare_quality"),
    PassKind("swebench", "benchmate.benchserve.kinds", score=True, run="_run_swebench", prepare="_prepare_swebench"),
    PassKind("terminalbench", "benchmate.benchserve.kinds", score=True, run="_run_terminalbench",
             prepare="_prepare_terminalbench"),
    PassKind("bfcl", "benchmate.benchserve.kinds", score=True, run="_run_bfcl", prepare="_prepare_bfcl"),
    # document parsing on a served VLM: speed passes report pages/s, quality passes scores
    PassKind("docparse", "benchmate.benchserve.docparse", score=lambda o: o.get("mode", "quality") == "quality"),
    # visual question answering accuracy (DocVQA, ChartQA, OCRBench, MMMU slices)
    PassKind("vqa", "benchmate.benchserve.vqa", score=True),
    # retrieval quality of an embedding / reranking server
    PassKind("retrieval", "benchmate.benchserve.retrieval", score=True),
    # decision models (POST /v1/systemone): Decision Index accuracy, and load under concurrency
    PassKind("decision", "benchmate.benchserve.decision", score=True),
    PassKind("load", "benchmate.benchserve.decision", run="run_load", prepare=None),
    # text to speech / voice assistant (vLLM-Omni): audio throughput, time to first audio, round-trip WER
    PassKind("speech", "benchmate.benchserve.speech", own_monitor=True),
    # image / video generation and image editing (vLLM-Omni images and videos API)
    PassKind("images", "benchmate.benchserve.images", own_monitor=True),
]

KINDS = {kind.key: kind for kind in _KINDS}


def _config() -> dict:
    try:
        return json.loads(os.environ.get("MILABENCH_CONFIG", "{}"))
    except json.JSONDecodeError:
        return {}


def default_kind(config: dict | None = None) -> str | None:
    """``client.kind`` of the config (shared section, then the arch variant): the kind of the passes that do not
    name one. None: vLLM's serving benchmark."""
    cfg = _config() if config is None else config
    arch = (cfg.get("system") or {}).get("arch", "cuda")
    variant = ((cfg.get("variants") or {}).get(arch) or {}).get("client") or {}
    return variant.get("kind") or (cfg.get("client") or {}).get("kind")


def kind_of(spec: dict, config: dict | None = None) -> PassKind | None:
    """The kind of a pass: its first key that names one, else the config's ``client.kind``; None for a
    throughput pass (vLLM's serving benchmark)."""
    for key in spec:
        if key in KINDS:
            return KINDS[key]
    if key := default_kind(config):
        if key not in KINDS:
            raise SystemExit(f"client.kind {key!r}: not a pass kind ({sorted(KINDS)})")
        return KINDS[key]
    return None


def is_score_pass(spec: dict, config: dict | None = None) -> bool:
    kind = kind_of(spec, config)
    return kind is not None and kind.is_score(spec)


# --- the kinds whose clients live in benchserve's own modules ------------------------------------------------


def _wait(bench_argv):
    from benchmate import benchserve

    host = benchserve._flag(bench_argv, "--host", "127.0.0.1")
    port = benchserve._flag(bench_argv, "--port", benchserve.default_port())
    benchserve.wait_ready(f"http://{host}:{port}/v1/models",
                          float(benchserve._flag(bench_argv, "--ready-check-timeout-sec", 3600)))


def _run_eval(bench_argv, spec, ctx):
    from benchmate import benchserve

    cfg = benchserve._milabench_config()
    output_name = f"{cfg.get('name', 'vllm')}.{benchserve.current_pass or 'eval'}.lm_eval" if ctx.record else None
    benchserve.run_eval(bench_argv, spec["eval"], eval_tasks=ctx.eval_tasks, output_name=output_name)


def _scored(key, module, output):
    def run(bench_argv, spec, ctx):
        from benchmate import benchserve

        client = importlib.import_module(f"benchmate.benchserve.{module}")
        folder, name = benchserve._pass_output(output, ctx.record)
        _wait(bench_argv)
        client.run(bench_argv, spec[key] or {}, flag=benchserve._flag, output_dir=folder, name=name,
                   push=benchserve.push_metric)

    def prepare(specs, ctx):
        client = importlib.import_module(f"benchmate.benchserve.{module}")
        for spec in specs:
            client.prepare(spec[key] or {})

    return run, prepare


_run_quality, _prepare_quality = _scored("quality", "quality", "qualitybench")
_run_swebench, _prepare_swebench = _scored("swebench", "swebench", "swebench")
_run_terminalbench, _prepare_terminalbench = _scored("terminalbench", "terminalbench", "terminalbench")
_run_bfcl, _prepare_bfcl = _scored("bfcl", "bfcl", "bfcl")
