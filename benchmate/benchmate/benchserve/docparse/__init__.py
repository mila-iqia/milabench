"""Document parsing (page -> Markdown) passes against a served VLM (pass kind ``docparse``, benchserve.kinds).

    - {name: speed-c8, docparse: {mode: speed, concurrency: 8}}           pages/min on the fixed page set
    - {name: ocr-quick, docparse: {mode: quality, tier: quick, tasks: [...]}}
                                         olmOCR-bench, OmniDocBench, omni_parse_bench French and handwriting
                                         slices, each with its official scorer

The bench's ``docparse`` section is the recipe (prompt, adapter, output format: client.recipe). The pages, scorers
and their venvs: pages.py, scoring.py, toolenv.py. benchmarks/docparse_pipeline runs the same passes with a classic
OCR pipeline in place of the server.
"""

from __future__ import annotations


def run_pass(bench_argv, spec, ctx):
    from benchmate import benchserve
    from benchmate.benchserve.kinds import _wait

    from . import client

    folder, name = benchserve._pass_output("docparse", ctx.record)
    _wait(bench_argv)
    host = benchserve._flag(bench_argv, "--host", "127.0.0.1")
    port = benchserve._flag(bench_argv, "--port", benchserve.default_port())
    model = benchserve._flag(bench_argv, "--served-model-name") or benchserve._flag(bench_argv, "--model")
    client.run(f"http://{host}:{port}", model, spec["docparse"] or {}, output_dir=folder, name=name,
               pass_name=spec.get("name"), push=benchserve.push_metric)


def prepare_page_sets(specs: list[dict]) -> list[dict]:
    """The pinned page slices of the passes' tasks and tiers, the fixed speed set and the scorer venvs; returns the
    quality passes' options."""
    from . import pages, toolenv

    options = [spec["docparse"] or {} for spec in specs]
    quality = [o for o in options if o.get("mode", "quality") == "quality"]
    tiers = sorted({o.get("tier", "quick") for o in quality}) or ["quick"]
    tasks = sorted({t for o in quality for t in (o.get("tasks") or pages.TASKS)}) or list(pages.TASKS)
    pages.prepare(tiers=tiers, tasks=tasks)
    if quality:
        toolenv.ensure("docparse-score")
        if "omnidocbench" in tasks:
            toolenv.ensure("omnidocbench")
    return quality


def prepare_passes(specs, ctx):
    from . import client, toolenv

    prepare_page_sets(specs)
    rec = client.recipe()
    # a vendor SDK or a packaged prompt: docparse-sdk, and the prompt itself
    if rec.get("adapter", "chat") != "chat" or "prompt_from" in rec:
        toolenv.ensure("docparse-sdk")
        client.resolve_prompt(rec)
