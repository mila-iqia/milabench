"""This module defines the Package class from which new benchmarks inherit.

A ``Package`` must define three methods corresponding to milabench's three main
commands: ``install``, ``prepare`` and ``run``. The :class:`~milabench.pack.Package`
class defines good default behavior.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from argparse import Namespace as NS
import functools
from sys import version_info as pyv
from typing import Sequence
from contextlib import contextmanager
import tempfile
import time

from nox.sessions import Session, SessionRunner

from . import commands as cmd
from .alt_async import run, send
from .fs import XPath
from .merge import merge
from .structs import BenchLogEntry
from .system import option
from .utils import (
    assemble_options,
    deprecated,
    make_constraints_file,
    relativize,
)


def should_use_uv(override):
    if override is not None:
        return override

    return option("use_uv", int, 1)


def uv_cmd():
    """Return the argv prefix used to invoke ``uv``.

    ``pip_install`` / ``pip compile`` look up ``uv`` on ``PATH``, but the
    official installer drops the binary in ``$HOME/.local/bin`` (not on
    ``PATH`` in Docker), and milabench already vendors ``uv`` as its own
    dependency. Prefer, in order:

    1. ``$UV`` (slurm scripts set this)
    2. The ``uv`` next to ``sys.executable`` (milabench's venv)
    3. ``$HOME/.local/bin/uv`` (astral installer default)
    4. ``uv`` on ``PATH``
    5. ``python -m uv`` as a last resort
    """
    explicit = os.environ.get("UV")
    if explicit:
        return [explicit]

    candidates = [
        os.path.join(os.path.dirname(sys.executable), "uv"),
        os.path.join(os.path.expanduser("~"), ".local", "bin", "uv"),
    ]
    which = shutil.which("uv")
    if which:
        candidates.append(which)

    for candidate in candidates:
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return [candidate]

    return [sys.executable, "-m", "uv"]

def no_build_isolation(build_isolation):
    if option("no_build_isolation", bool, not build_isolation):
        return ["--no-build-isolation"]
    return []


@functools.cache
def is_editable_install():
    import json
    import subprocess

    try:
        output = subprocess.check_output(["pip", "list", "-e", "--format", "json"])
        editable_package = json.loads(output)

        for p in editable_package:
            if p["name"] == "milabench":
                return True
        return False
    except:
        return False



@functools.cache
def fetch_system_packages(venv_dir):
    import subprocess

    script = os.path.join(os.path.dirname(__file__), "scripts", "system_packages.py")
    venv_python = os.path.join(venv_dir, "bin", "python")

    result = subprocess.run(
        [venv_python, script],
        capture_output=True,
        text=True,
    )

    return result.stdout.strip().splitlines() if result.returncode == 0 else []


@contextmanager
def exclude_system_packages(pack, enabled=True):
    """Generate an exclude file to not install packages already on the system

    Notes
    -----

    This seems like a duplicate of `filter_system_packages` but the `--exclude` arguments does not seem to work
    ALL the time despite looking to be the more elegant way of doing it.
    """

    if not enabled:
        yield []
        return

    packages = fetch_system_packages(str(pack.dirs.venv))

    if not packages:
        yield []
        return

    fd, exclude_filepath = tempfile.mkstemp(suffix=".txt", prefix="exclude_pkgs_")
    try:
        with os.fdopen(fd, "w") as exclude_file:
            for pkg in packages:
                exclude_file.write(pkg + "\n")

        yield ["--excludes", exclude_filepath]
    finally:
        os.unlink(exclude_filepath)


def find_pytorch(requirement):
    pip_args = []

    if not XPath(requirement).exists():
        return pip_args

    with open(requirement, "r") as fp:
        for line in fp.readlines():
            if "pytorch.org/whl/" in line:
                pip_args.extend(line.strip().split(" "))

            if line.startswith("torch=="):
                pip_args.append(line.strip())

    return pip_args


@contextmanager
def filter_system_packages(pack, requirements_file, enabled=True):
    """"Generate a new requirements file that filter out packages already on the system

    Notes
    ----

    This seems like a duplicate of `exclude_system_packages` but it does not work as expected
    so we are reduced to filter those packages ourselves
    """
    if not enabled:
        yield requirements_file
        return

    sys_packages = fetch_system_packages(str(pack.dirs.venv))

    if not sys_packages:
        yield requirements_file
        return

    import re

    normalize = lambda name: re.sub(r"[-_.]+", "-", name).lower()
    sys_names = {normalize(p) for p in sys_packages}

    filtered = []
    with open(requirements_file, "r") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("-"):
                filtered.append(line)
                continue
            pkg_name = re.split(r"[><=!~;\[\s]", stripped, maxsplit=1)[0]
            if normalize(pkg_name) not in sys_names:
                filtered.append(line)

    fd, filtered_filepath = tempfile.mkstemp(suffix=".txt", prefix="filtered_req_")
    try:
        with os.fdopen(fd, "w") as filtered_file:
            for pkg in filtered:
                filtered_file.write(pkg + "\n")

        yield filtered_filepath
    finally:
        os.unlink(filtered_filepath)


installed_benchmate = {}
installed_requires = {}

def reset_benchmate_status():
    global installed_benchmate
    installed_benchmate = {}


async def install_benchmate(pack: Package):
    global installed_benchmate

    group = pack.config.get("install_group", {})

    if group not in installed_benchmate:
        # "no-build-isolation" + "build-system.requires" does not work
        milabench = os.path.dirname(__file__)
        benchmate = os.path.join(milabench, "..", "benchmate")
        await pack.pip_install("-e", benchmate, build_isolation=True)
        installed_benchmate[group] = 1


async def install_requires(pack: Package, *extras, platform_config=None):
    global installed_requires
    group = pack.config.get("install_group", {})

    if group not in installed_requires:
        # Build backends any "no-build-isolation" installs below rely on
        # already being present (see install_benchmate above) -- installing
        # them WITHOUT isolation is circular: pip can't satisfy e.g.
        # maturin's own build-system.requires from a venv that doesn't have
        # maturin yet ("Cannot import 'maturin'": BackendUnavailable).
        # Configured via platforms.toml's [build] requires (see
        # PlatformConfig.build_requires) -- empty/absent if there's no
        # PlatformConfig in scope (e.g. the legacy, non-TOML install path).
        #
        # Plain pip (forced below on some platforms) can also fail to find
        # a prebuilt wheel for one of these -- e.g. Trillium's pip falls
        # back to compiling `uv` from source, which fails outright (rustc
        # ICE during codegen). Default to uv (the same resolver used
        # everywhere else in milabench) instead of forcing plain pip; it
        # resolves the same wheel in ~100ms there.
        build_requires = getattr(platform_config, "build_requires", None) or []
        packages = [*build_requires, *extras]
        if packages:
            await pack.pip_install(*packages, build_isolation=True)
        installed_requires[group] = 1


def pip_more_args():
    system_extras = option("pip.args", str, "")

    if system_extras:
        return system_extras.split(",")

    return []


def pip_compile_extra_args():
    # Wait for 2 weeks before updating packages
    #   This is to mitigate supply chain attack
    #
    #   Disabled by default because
    #       numpy, flashinfer and more are not providing an upload date
    #
    # --generate-hashes would be an headache for arm + x86 support
    avoid_newer = option("pip.avoid_newer", int, 0)

    if avoid_newer:
        return ["--exclude-newer", "2 weeks"]

    return []


class PackageCore:
    def __init__(self, config):
        self.pack_path = XPath(config["definition"])
        self.dirs = NS(**{name: XPath(d) for name, d in config["dirs"].items()})
        self.dirs.code = self.pack_path

        constraints = config.get("pip", {}).get("constraints", None)
        os.makedirs(self.dirs.extra, exist_ok=True)

        if constraints:
            self.constraints = self.dirs.extra / "pip-constraints.txt"
        else:
            self.constraints = None

        reuse = True
        self._nox_runner = SessionRunner(
            name=self.dirs.venv.name,
            signatures=[],
            func=NS(
                python=f"{pyv.major}.{pyv.minor}.{pyv.micro}",
                venv_backend=config.get("venv", {"type": "virtualenv"})["type"],
                venv_params=[],
                reuse_venv=reuse,
            ),
            global_config=NS(
                posargs=[],
                envdir=self.dirs.venv.parent,
                force_venv_backend=False,
                default_venv_backend=None,
                reuse_existing_virtualenvs=reuse,
                no_install=False,
                error_on_external_run=False,
                install_only=False,
            ),
            manifest=None,
        )
        self._nox_session = Session(self._nox_runner)
        self._nox_runner._create_venv()
        grp = config.get("group", config["name"])
        ig = config.get("install_group", grp)
        self.install_mark_file = self.dirs.extra / f"mark_{ig}"


class BasePackage:
    """Base package, with no behavior defined for install/prepare/run.

    Attributes:
        config: The configuration dictionary as defined in the benchmark
            config for the benchmark.
        pack_path: The path to the package file (same as ``config["definition"]``)
        dirs: A Namespace object with important paths:

            * ``code``: The code directory for this benchmark
            * ``venv``: The virtual environment for this benchmark
            * ``data``: The data directory (shared)
            * ``runs``: The runs directory (shared)
    """

    def __init__(self, config, core=None):
        if not core:
            core = PackageCore(config)

        self.__dict__.update(core.__dict__)
        self.core = core
        self.config = config
        self.phase = None
        self.processes = []

    def copy(self, config):
        return type(self)(config=merge(self.config, config))

    @property
    def argv(self):
        return assemble_options(self.config.get("argv", []))

    @property
    def tag(self):
        return ".".join(self.config["tag"]) if self.config else self.config["name"]

    @property
    def logdir(self):
        run_name = self.config["run_name"]
        if run_name and run_name[0] in ("/", ".", "~"):
            return XPath(run_name).expanduser().absolute()
        else:
            return self.dirs.runs / run_name

    def logfile(self, extension):
        return self.logdir / (".".join(self.config["tag"]) + f".{extension}")

    def make_env(self):
        """Return a dict of environment variables to use for prepare/run."""
        return {}

    async def message(self, *message_parts):
        message = " ".join(map(str, message_parts))
        await send(
            BenchLogEntry(
                event="message",
                data={"message": message},
                pack=self,
            )
        )

    async def message_error(self, exc):
        await send(
            BenchLogEntry(
                event="error",
                data={
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "trace": traceback.format_exc(),
                },
                pack=self,
            )
        )

    async def send(self, **kwargs):
        await send(
            BenchLogEntry(
                **kwargs,
                pack=self,
            )
        )

    async def checked_install(self):
        """Entry method to install the benchmark.

        * Check if the benchmark is installed.
        * :meth:`~milabench.pack.BasePackage.install`
        """
        # if self.install_mark_file.exists():
        #     name = self.config["name"]
        #     await self.message(f"Benchmark {name} is already installed")
        #     return

        await self.install()
        # self.install_mark_file.touch()

    async def pip_install(self, *args, build_isolation=False, use_uv_override=None, **kwargs):
        """Install a package in the virtual environment.

        The arguments are given to ``pip install`` verbatim, so you can
        e.g. do ``self.pip_install("-r", filename)`` to install a list
        of requirements.
        """
        args = [str(x) for x in args]

        if self.constraints:
            self.constraints.write_text("\n".join(self.config["pip"]["constraints"]))
            args += ["-c", str(self.constraints)]

        for line in self.config.get("pip", {}).get("args", []):
            args += line.split(" ")

        with exclude_system_packages(self, enabled=should_use_uv(use_uv_override)) as exclude_args:
            if should_use_uv(use_uv_override):
                pip_install_cmd = uv_cmd() + ["pip", "install"] + exclude_args + no_build_isolation(build_isolation) + pip_more_args() + [ "--index-strategy", "unsafe-best-match", *args]
            else:
                pip_install_cmd = ["pip", "install"] + no_build_isolation(build_isolation) + pip_more_args() + [*args]

            await run(
                pip_install_cmd,
                info={"pack": self},
                env={
                    **self.core._nox_session.env,
                    **self.make_env(),
                    **self.config.get("env", {}),
                },
                constructor=BenchLogEntry,
            )

    def conda_install(self, *args, **kwargs):
        """Install a package using conda."""
        args = [str(x) for x in args]
        return self._nox_session.conda_install(*args, **kwargs, silent=False)

    @deprecated
    async def execute(self, *args, cwd=None, env={}, external=False, **kwargs):
        """Run a command in the virtual environment.

        Unless specified otherwise, the command is run with
        ``self.dirs.code`` as the cwd.

        Arguments:
            args: The arguments to the command
            cwd: The cwd to use (defaults to ``self.dirs.code``)
        """
        from .executors import execute

        return execute(self, *args, cwd=cwd, env=env, external=external, **kwargs)

    async def python(self, *args, **kwargs):
        """Run a Python script.

        Equivalent to:

        .. code-block:: python

            self.execute("python", *args, **kwargs)
        """
        return await self.execute("python", *args, **kwargs)

    async def voir(self, script, args=(), wrapper=[], cwd=None, **kwargs):
        """Launch a script using ``voir``.

        This runs:

        .. code-block::

            voir {*voirargs} {self.dirs.code / self.main_script} {*args}

        Using ``self.dirs.code`` as the current working directory.

        .. note::
            stderr is piped to stdout in the process

        Arguments:
            args: A list of arguments to the program.
            voirargs: A list of arguments to ``voir``.
            env: Environment variables to set for the process.

        Returns:
            A subprocess.Popen instance representing the running process.
        """
        from . import commands as cmd

        if isinstance(script, list):
            executor = cmd.CmdCommand(self, *script, *args)
        else:
            if not XPath(script).is_absolute():
                script = str(self.dirs.code / script)
            executor = cmd.PackCommand(self, script, *args)

        voir = cmd.VoirCommand(executor, cwd=cwd, **kwargs)
        wrapper = cmd.WrapperCommand(voir, *wrapper)
        return await wrapper.execute()


class Package(BasePackage):
    """Package class with default behaviors for install/prepare/run.

    See:

    * :meth:`~milabench.pack.Package.install`
    * :meth:`~milabench.pack.Package.prepare`
    * :meth:`~milabench.pack.Package.run`
    """

    main_script = "main.py"
    prepare_script = "prepare.py"
    base_requirements = "requirements.in"

    @property
    def requirements_set(self):
        """The entry's ``requirements: <name>``: install ``requirements.<name>.toml`` (or ``requirements.<name>.in``)
        instead of the pack's default set. One pack, several environments (e.g. benchmarks/serving: vLLM, vLLM-Omni,
        the decision models' transformers stack)."""
        return self.config.get("requirements")

    def requirements_map(self, variant=None):
        if variant is None:
            variant = self.config.get("install_variant", None)
        if self.requirements_set:
            base_reqs = [f"requirements.{self.requirements_set}.in"]
        else:
            base_reqs = (
                [self.base_requirements]
                if isinstance(self.base_requirements, str)
                else self.base_requirements
            )
        base_reqs = [self.dirs.code / req for req in base_reqs]
        if variant == "unpinned":
            return {req: req for req in base_reqs}
        suffix = f".{variant}.txt" if variant else ".txt"
        return {req: req.with_suffix(suffix) for req in base_reqs}

    def requirements_files(self, variant=None):
        return list(self.requirements_map(variant).values())

    @property
    def working_directory(self):
        return self.dirs.code

    def make_env(self):
        """Return a dict of environment variables to use for prepare/run.

        By default, ``make_env()`` will return:

        .. code-block:: python

            {
                "MILABENCH_DIR_CODE": self.dirs.code,
                "MILABENCH_DIR_DATA": self.dirs.data,
                "MILABENCH_DIR_VENV": self.dirs.venv,
                "MILABENCH_DIR_RUNS": self.dirs.runs,
                "MILABENCH_CONFIG": json.dumps(self.config),
            }
        """
        from .sizer import resolve_placeholder

        env = {
            f"MILABENCH_DIR_{name.upper()}": path
                for name, path in self.config["dirs"].items()
        }

        env["OMP_NUM_THREADS"] = resolve_placeholder(self, "{cpu_per_gpu}")
        env["MILABENCH_CONFIG"] = json.dumps(self.config)
        # directory of this run (runs/<run_name>), next to the voir .data file
        env["MILABENCH_DIR_RUN"] = str(self.logdir)
        # when the benchmark started (its max_duration runs from there), see commands/executors.py
        if getattr(self, "started_at", None):
            env["MILABENCH_STARTED_AT"] = str(self.started_at)
        # the inference server port (system.yaml options.serve.port): the clients' default when argv has no --port
        from .system import serve_port

        env["MILABENCH_SERVE_PORT"] = str(serve_port())
        # wandb writes its run data in $WANDB_DIR/wandb (default: the cwd, i.e. the benchmark's code folder)
        env["WANDB_DIR"] = os.environ.get("WANDB_DIR", str(self.logdir))

        # Extra env vars from the system config (already resolved at load time).
        for k, v in (self.config.get("system") or {}).get("env", {}).items():
            env[str(k)] = str(v)

        if self.phase == "prepare" or self.phase == "run":
            # XDG_CACHE_HOME controls basically all caches (pip, torch, huggingface,
            # etc.). HOWEVER, we do not want pip's cache to be in self.dirs.cache,
            # but we do want torch, huggingface, etc. to download configurations
            # and models in there so that we can bundle it in a Docker image.
            # Therefore, we set this variable for prepare and run, but not for
            # install or pin. (We could also specifically clear out cache/pip when
            # building an image, but it is overall nicer for development to use
            # the default cache).
            #
            # data will be XDG_CACHE_HOME/huggingface/hub
            #
            env["XDG_CACHE_HOME"] = str(self.dirs.cache)
            env["TORCH_HOME"] = str(self.dirs.cache)

            # Huggingface cachin logic is a mess between all its different libraries
            # we have to specify those to force huggingface to behave the same
            # across benchmarks
            # data will be data/hub
            env["HF_HOME"] = str(self.dirs.data)
            env["HF_HUB_CACHE"] = str(self.dirs.data / "hub")
            env["FLASHINFER_CACHE_DIR"] = str(self.dirs.cache / "flashinfer")
            # flashinfer >= 0.7 ignores FLASHINFER_CACHE_DIR: it writes <base>/.cache/flashinfer/<version>
            # with base = FLASHINFER_WORKSPACE_BASE or $HOME (read only on compute nodes)
            env["FLASHINFER_WORKSPACE_BASE"] = str(self.dirs.cache)
        return env

    def full_env(self, env={}):
        return {
            **self.core._nox_session.env,
            **self.make_env(),
            **self.config.get("env", {}),
            **env,
        }

    async def install(self):
        """Install the benchmark.

        By default, this installs the requirements file pointed to by the
        instance or class attribute ``self.requirements_file``, which is set
        to ``"requirements.txt"`` by default. That path is understood to be
        relative to self.dirs.code. In other words, if ``self.dirs.code == /blah``
        and ``self.requirements_file == "requirements.txt"``, ``self.install()``
        executes:

        .. code-block::

            pip install -r /blah/requirements.txt``

        .. note::
            The main method ``milabench install`` calls is
            :meth:`~milabench.pack.BasePackage.checked_install` which takes
            care of checking if the install already occurred, copying over
            the manifest's contents to ``self.dirs.code``, installing
            milabench in the venv, and then calling this method.
        """
        assert self.phase == "install"

        # TOML-based dependency path (opt-in)
        if await self._try_toml_install():
            await install_benchmate(self)
            return

        #
        # Find pytorch to install
        #   a lot of packages rely on pytorch to be built
        #       xformers, pytorch-geo, torch-scatter, torch-gather, torch-cluster
        #
        pytorch_version = []
        for reqs in self.requirements_files(self.config.get("install_variant", None)):
            if torch := find_pytorch(reqs):
                pytorch_version = torch
                break

        #
        # Install build system and pytorch first
        #
        await install_requires(self, *pytorch_version)

        #
        #
        #
        for reqs in self.requirements_files(self.config.get("install_variant", None)):
            if reqs.exists():
                with filter_system_packages(self, reqs) as filtered_reqs:
                    await self.pip_install("-r", filtered_reqs)
            else:
                raise FileNotFoundError(f"Requirements file not found: {reqs}")

        # if is_editable_install():
        await install_benchmate(self)

    async def _try_toml_install(self) -> bool:
        """Attempt TOML-based install. Returns True if handled, False to fall back."""
        from .dependencies import has_toml_requirements, install_args, load_platform_config, apply_overrides
        from .dependencies.requirements import requirements_toml

        if not option("use_toml_deps", int, 1):
            return False

        # the default set, or the entry's named one (requirements.<name>.toml); none: the .in install
        benchmark_path = requirements_toml(self.dirs.code, self.requirements_set)
        if not benchmark_path.exists() or not has_toml_requirements(benchmark_path):
            return False

        ivar = self.config.get("install_variant", None)
        if ivar == "unpinned":
            unpinned = True
        else:
            unpinned = False

        backend = ivar if ivar and ivar != "unpinned" else self.config.get("system", {}).get("arch", "cuda")

        # CLI overrides come from config (set by --set args)
        version_overrides = self.config.get("version_overrides", {})

        # Allow --set backend=cu130 to override the backend name
        if "backend" in version_overrides:
            from .dependencies.platforms import _normalize_overrides, _BACKEND_PREFIXES
            normalized = _normalize_overrides(version_overrides)
            for name in _BACKEND_PREFIXES.values():
                if name in normalized and name not in version_overrides:
                    backend = name
                    break

        try:
            platform_config = load_platform_config()
        except FileNotFoundError:
            return False

        pin_dir = XPath(os.path.dirname(__file__)).parent / ".pin"

        args = install_args(
            benchmark_path=benchmark_path,
            platform_config=platform_config,
            backend=backend,
            pin_dir=pin_dir,
            overrides=version_overrides,
            unpinned=unpinned,
            install_group=self.config.get("install_group"),
        )

        try:
            await install_requires(self, platform_config=platform_config)
            await self.pip_install(*args.as_pip_args())

            # Apply overrides (replaces bb_after_install.sh)
            overrides_results = await apply_overrides(
                benchmark_path=benchmark_path,
                backend=backend,
                platform_config=platform_config,
                overrides=version_overrides,
            )
            for override, result in overrides_results:
                if result and result.returncode != 0:
                    await self.message(
                        f"Override for '{override.package}' failed: {result.stderr[:200]}"
                    )
        finally:
            args.cleanup()

        return True

    # def ngpu(self):
    #     devices = self.pack.config.get("devices", [])
    #     local = len(devices)



    async def pin(
        self,
        clear_previous: bool = True,
        pip_compile_args: Sequence = tuple(),
        input_files: Sequence = tuple(),
        constraints: Sequence = tuple(),
        working_dir=None,
        requirements: Sequence = tuple(),
    ):
        """Pin versions to requirements file.

        Arguments:
            *pip_compile_args: `python3 -m piptools compile` extra arguments
            requirements_file: The output requirements file
            input_files: A list of inputs to piptools compile
            constraint: The constraint file
        """
        if working_dir is None:
            working_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

        ivar = self.config.get("install_variant", None)

        if ivar == "unpinned":
            raise Exception("Cannot pin the 'unpinned' variant.")

        #
        sleep_time = option("pip.pin_sleep", int, 0)
        if sleep_time > 0:
            time.sleep(sleep_time)

        # assert self.phase == "pin"
        for base_reqs, reqs in self.requirements_map().items():
            if not base_reqs.exists():
                raise FileNotFoundError(
                    f"Cannot find base requirements file: {base_reqs}"
                )

            if clear_previous and reqs.exists():
                await self.message(f"Clearing out existing {reqs}")
                reqs.rm()

            grp = self.config["group"]
            constraint_path = XPath(".pin") / f"tmp-constraints-{ivar}-{grp}.txt"
            constraint_files = make_constraints_file(
                constraint_path,
                constraints,
                working_dir,
                requirements=requirements,
            )
            current_input_files = constraint_files + (base_reqs, *input_files)

            await self.exec_pip_compile(
                reqs,
                current_input_files,
                argv=pip_compile_args,
                working_dir=working_dir,
            )

            # Add previous requirements as inputs
            input_files = (reqs, *input_files)

    async def exec_pip_compile(
        self, requirements_file: XPath, input_files: XPath, argv=[], working_dir=None
    ):
        input_files = [relativize(inp, working_dir) for inp in input_files]
        from . import commands as cmd

        return await cmd.CmdCommand(
            self,
            *uv_cmd(),
            "pip",
            "compile",
            "--emit-index-url",
            "--emit-find-links",
            "--no-build-isolation",
            "--index-strategy", "unsafe-best-match",
            *pip_compile_extra_args(),
            "-o",
            relativize(requirements_file, working_dir),
            *argv,
            *input_files,
            cwd=working_dir,
            external=True,
        ).execute()

    async def prepare(self):
        """Prepare the benchmark.

        By default, this executes ``self.dirs.code / self.prepare_script``,
        which should be an executable (python, bash, etc.)

        The environment variables from :meth:`~milabench.pack.BasePackage.make_env` are set for that
        invocation, so the script can use e.g. ``$MILABENCH_DIR_DATA`` to
        access the data directory for the benchmark.

        The default value of ``self.prepare_script`` is ``"prepare.py"``.
        """
        assert self.phase == "prepare"
        return await self.build_prepare_plan().execute(with_gpu_warden=False)

    def build_prepare_plan(self) -> "cmd.Command":
        if self.prepare_script is not None:
            prep = self.dirs.code / self.prepare_script
            if prep.exists():
                return cmd.PackCommand(
                    self, prep, *self.argv, env=self.make_env(), cwd=prep.parent
                )
        return cmd.VoidCommand(self)

    async def run(self):
        """Start the benchmark and return the running process.

        By default, this runs:

        .. code-block::

            voir {*voirargs} {self.dirs.code / self.main_script} {*args}

        The environment variables from :meth:`~milabench.pack.BasePackage.make_env` are set for that
        invocation, so the script can use e.g. ``$MILABENCH_DIR_DATA`` to
        access the data directory for the benchmark.

        The default value of ``self.main_script`` is ``"main.py"``.

        Arguments:
            args: A list of arguments to the program.
            voirargs: A list of arguments to ``voir``.
            env: Environment variables to set for the process.
        """
        assert self.phase == "run"
        return await self.build_run_plan().execute()

    def build_run_plan(self) -> "cmd.Command":
        main = self.dirs.code / self.main_script
        pack = cmd.PackCommand(self, *self.argv, lazy=True)
        return cmd.VoirCommand(pack, cwd=main.parent)

    def resolve_argument(self, name, default):
        """Resolve as single placeholder argument"""
        argv = self.config.get("argv", {})
        placeholder = None
        if isinstance(argv, dict):
            placeholder = argv.get(name)
        elif isinstance(argv, list):
            # list form: [..., "--cpus_per_gpu", "8", ...] or ["--cpus_per_gpu=8"]
            key = name if name.startswith("-") else f"--{name.lstrip('-')}"
            for i, a in enumerate(argv):
                s = str(a)
                if s == key and i + 1 < len(argv):
                    placeholder = argv[i + 1]
                    break
                if s.startswith(key + "="):
                    placeholder = s.split("=", 1)[1]
                    break
        if placeholder:
            return self.resolve_placeholder(placeholder)
        return default

    def resolve_placeholder(self, placeholder):
        """Resolve as single placeholder argument

        Examples
        --------
        >>> resolve_placeholder("auto({n_worker}, 8)")
        16

        """
        from milabench.sizer import resolve_argv
        return str(resolve_argv(self, [str(placeholder)])[0])
