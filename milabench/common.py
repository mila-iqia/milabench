import io
import json
import os
import re
import runpy
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from argklass.arguments import argument
from datetime import datetime

from omegaconf import OmegaConf
from voir.instruments.gpu import deduce_backend, select_backend

from milabench.alt_async import proceed
from milabench.utils import available_layers, blabla, multilogger

from .config import build_config
from .fs import XPath
from .log import TerminalFormatter
from .merge import merge
from .multi import MultiPackage
from .system import build_system_config, option
from .status.resume import find_matching_runfolder, resume_as_bench_selector


def get_pack(defn):
    pack = XPath(defn["definition"])
    pack_glb = runpy.run_path(str(pack / "benchfile.py"))
    pack_cls = pack_glb["__pack__"]
    pack_obj = pack_cls(defn)
    return pack_obj


from typing import Optional


# fmt: off
@dataclass
class CommonArguments:
    """Common milabench arguments."""
    config          : Optional[str]  = None     # Configuration file
    system          : Optional[str]  = None     # System configuration file
    base            : Optional[str]  = None     # Base path for code, venvs, data and runs
    use_current_env : bool           = False    # Use the current environment
    select          : str            = ""       # Packs to select
    exclude         : str            = ""       # Packs to exclude
    override        : list[str]      = argument(default=[], action="append")  # Override configuration values
    capabilities    : str            = ""       # Define capabilities
    resume          : bool           = False    # Try to resume milabench from previous run
# fmt: on


def get_multipack(args, run_name=None, overrides={}):
    override = [
        # keys may contain dashes (bench names, argv: torchatari.argv.--num-envs=64),
        # and "*" is the entry merged over every bench
        o if re.match(pattern=r"[.\w*-]+=", string=o) else f"={o}" for o in args.override
    ]

    override.extend(
        [f"*.capabilities.{entry}" for entry in args.capabilities.split(",") if entry]
    )

    if override:
        override_obj = OmegaConf.to_object(OmegaConf.from_dotlist(override))
        if "" in override_obj:
            override_obj = merge(override_obj, override_obj.pop(""))
        overrides = merge(overrides, override_obj)

    return _get_multipack(
        args=args,
        run_name=run_name,
        overrides=overrides,
    )


def selection_keys(defn):
    if "group" not in defn:
        raise Exception("Invalid benchmark:", defn["name"])
    sel = {
        "*",
        defn["name"],
        defn["group"],
        defn["install_group"],
        *defn.get("tags", []),
    }
    if "definition" in defn:
        sel.add(Path(defn["definition"]).name)
    return sel


def get_default_system(base, run_name="none", arch="none"):
    try:
        user = os.getlogin()
    except OSError:
        user = "root"

    return {
        "arch": arch,
        "sshkey": None,
        "nodes": [
            {
                "name": "local",
                "ip": "127.0.0.1",
                "sshport": 22,
                "user": user,
                "main": True,
            }
        ],
        "gpu": {
            "count": 0
        },
        "run_name": run_name,
        "base": base,
        "dirs": {
            "venv": option("dirs.venv", str, default="${system.base}/venv"),
            "data": option("dirs.data", str, default="${system.base}/data"),
            "runs": option("dirs.runs", str, default="${system.base}/runs"),
            "extra": option("dirs.extra", str, default="${system.base}/extra"),
            "cache": option("dirs.cache", str, default="${system.base}/cache"),
        },
        "env": {},
    }


def get_base_defaults(base, arch="none", run_name="none"):
    return {
        "_defaults": {
            # This are coming from the system and makes things easier
            # we can access the system config directly from the pack
            # 
            "run_name": "${system.run_name}",
            "system": "${system}",

            # Config
            "group": "${.name}",
            "install_group": "${.group}",
            "install_variant": "${system.arch}",
            "enabled": True,
            "capabilities": {
                "nodes": 1,
            },
            "dirs": {
                "venv": option("dirs.venv", str, default="${system.dirs.venv}/${..install_group}"),
                "data": option("dirs.data", str, default="${system.dirs.data}"),
                "runs": option("dirs.runs", str, default="${system.dirs.runs}"),
                "extra": option("dirs.extra", str, default="${system.dirs.extra}/${..group}"),
                "cache": option("dirs.cache", str, default="${system.dirs.cache}"),
            },
        }
    }


def deduce_arch():
    """Deduce the arch for installation and preparation purposes"""
    arch_guess = os.environ.get("MILABENCH_GPU_ARCH", None)

    if arch_guess is not None:
        return arch_guess

    return deduce_backend()


def init_arch(arch=None):
    """Initialize the monitor for the given arch"""
    arch = arch or deduce_arch()
    return select_backend(arch)


def assemble_config(runname, config_filepath, base_path, overrides=None, system_path=None):
    if overrides is None:
        overrides = {}

    arch = deduce_arch()

    base_defaults = get_base_defaults(
        base=base_path,
        arch=arch,
        run_name=runname
    )

    system_config = build_system_config(
        system_path,
        defaults={"system": get_default_system(base_path, runname, arch)},
        gpu=True
    )

    packs = build_config(base_defaults, config_filepath, overrides)

    system_config["packs"] = packs

    system_config = OmegaConf.to_object(OmegaConf.create(system_config))

    return system_config["packs"]


def assemble_or_get_config(runname, config_filepath, base_path, overrides=None, system_path=None):
    from .config import get_config_global
    
    if config := get_config_global():
        return config

    return assemble_config(runname, config_filepath, base_path, overrides, system_path)


def is_selected(args):
    def _(defn):
        if defn["name"] == "*":
            return False
        keys = selection_keys(defn)
        return (
            defn["enabled"]
            and not defn["name"].startswith("_")
            and defn.get("definition", None)
            and (not args.select or (keys & args.select))
            and (not args.exclude or not (keys & args.exclude))
        )
    return _


def filter_config(config, filter):
    return {
        name: defn for name, defn in config.items() if filter(defn)
    }


def _get_multipack(
    args: CommonArguments = None,
    run_name=None,
    overrides={},
    return_config=False
):
    if args is None:
        raise ValueError("args (CommonArguments) is required")

    if args.config is None:
        args.config = os.environ.get("MILABENCH_CONFIG", None)

    if args.config is None:
        sys.exit("Error: CONFIG argument not provided and no $MILABENCH_CONFIG")

    if args.system is None:
        args.system = os.environ.get("MILABENCH_SYSTEM", None)

    if args.select and isinstance(args.select, str):
        args.select = set(args.select.split(","))

    if args.exclude and isinstance(args.exclude, str):
        args.exclude = set(args.exclude.split(","))

    if args.base is None:
        args.base = os.environ.get("MILABENCH_BASE", None)

    if not return_config and not args.base:
        sys.exit("Error: Neither --base nor $MILABENCH_BASE are set.")

    args.base = args.base and os.path.abspath(os.path.expanduser(args.base))

    if args.use_current_env:
        venv = os.environ.get("CONDA_PREFIX", None)
        if venv is None:
            venv = os.environ.get("VIRTUAL_ENV", None)
        if venv is None:
            print("Could not find virtual environment", file=sys.stderr)
            sys.exit(1)
        overrides = merge(overrides, {"*": {"dirs": {"venv": venv}}})

    if args.resume:
        # the run to resume: an exact name, or a pattern ("name.{time}") matching one run of base/runs
        if run_name is None:
            sys.exit("Error: --resume needs the name of the run to resume (--run-name)")
        if "{" in run_name and "}" in run_name:
            found = find_matching_runfolder(os.path.join(args.base, "runs"), run_name)
            # nothing to resume yet: a new run
            run_name = found if found is not None else resolve_run_name(run_name)
    else:
        run_name = resolve_run_name(run_name)
    
    config = assemble_config(
        run_name, 
        args.config, 
        args.base, 
        overrides=overrides, 
        system_path=args.system
    )

    selected_config = filter_config(config, is_selected(args))

    packs = {name: get_pack(defn) for name, defn in selected_config.items()}

    if args.resume:
        packs = resume_as_bench_selector(
            packs, 
            os.path.join(args.base, "runs"), 
            run_name
        )

    if return_config:
        return selected_config
    else:
        return MultiPackage(packs)


def resolve_run_name(run_name):
    if run_name is None:
        run_name = blabla() + ".{time}"

    now = datetime.today().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = run_name.format(time=now)
    return run_name


def _parse_report(pth, open=lambda x: x.open(), shared=None):
    if shared is None:
        shared = {}
    
    with open(pth) as f:
        lines = f.readlines()
        data = []
        good_lines = 0
        bad_lines = 0

        for line in lines:
            try:
                msg = json.loads(line)
                msg.update(shared)
                data.append(msg)
                good_lines += 1
            except Exception:
                import traceback

                print(f"Could not parse line inside {pth}\n\t- {line}")
                traceback.print_exc()
                bad_lines += 1

    if good_lines == 0 and bad_lines == 0:
        print(f"Empty file {pth}")

    if good_lines == 0 and bad_lines > 0:
        print(f"Unknow format for file {pth}")

    return data


def _read_reports(*runs):
    all_data = {}
    for folder in runs:
        for parent, dirs, filenames in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(("install", "prepare"))]
            for file in filenames:
                if not file.endswith(".data"):
                    continue
                pth = XPath(parent) / file
                all_data[str(pth)] = _parse_report(pth)

    return all_data


def _error_report(reports):
    from .summary import aggregate

    out = {}
    for r, data in reports.items():
        try:
            agg = aggregate(data)
            (success,) = agg["data"]["success"]
            if not success:
                out[r] = [line for line in data if "#stdout" in line or "#stderr" in line]
        except:
            pass

    return out


def run_with_loggers(coro, loggers, mp=None, **report_kwargs):
    retcode = 0
    loggers = [logger for logger in loggers if logger is not None]

    try:
        with multilogger(*loggers, **report_kwargs) as log:
            for entry in proceed(coro):
                log(entry)

        retcode = log.result()

    except Exception:
        traceback.print_exc()
        retcode = -1

    finally:
        if mp:
            logdirs = {pack.logdir for pack in mp.packs.values() if pack.logdir}
            for logdir in logdirs:
                print(f"[DONE] Reports directory: {logdir}")

        return retcode


def run_sync(coro, terminal=True):
    return run_with_loggers(coro, [TerminalFormatter()] if terminal else [])


def validation_names(layers):
    if layers is None:
        layers = ""

    layers = layers.split(",")
    all_layers = available_layers()

    if "all" in layers:
        return all_layers

    results = set(["error", "ensure_rate", "version"])
    for layer in layers:
        if layer in all_layers:
            results.add(layer)
        elif layer != "":
            print(f"Layer {layer} does not exist")

    return results


def _short_make_report(runs, config):
    from .report import make_report
    from .summary import make_summary

    reports = None

    if runs:
        reports = _read_reports(*runs)
        summary = make_summary(reports)

    if config:
        config = get_base_defaults(config)

    stream = io.StringIO()

    make_report(
        summary,
        weights=config,
        stream=stream,
        sources=runs,
        errdata=reports and _error_report(reports),
    )

    return stream.getvalue()
