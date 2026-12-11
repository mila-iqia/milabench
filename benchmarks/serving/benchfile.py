from milabench.pack import Package
import milabench.commands as cmd
from milabench.commands.serving import InferenceServer, PassSequence, _flag, with_serve_port
from milabench.merge import merge
from milabench.utils import assemble_options


class InferencePlan(cmd.Service):
    """The inference server and its clients.

    NJobs / PerGPU copy the plan onto each job's pack: rebuild the whole plan
    (server, clients, worker servers) from that pack."""

    def __init__(self, bench, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bench = bench

    @property
    def pack(self):
        # the benchmark's own pack, not one of its steps' (tagged server, eval, perf)
        return self.bench

    def copy(self, pack):
        return pack.build_run_plan()


# packages installed without their declared dependencies, per requirements set: VoxCPM 2 (vLLM-Omni serves it
# through voxcpm.core) pins dill, fsspec, omegaconf and tomlkit below this venv's versions and pulls its demo app
# (gradio, funasr, modelscope, datasets); what inference needs is in requirements.omni.toml
NO_DEPS = {"omni": ["voxcpm==2.0.3"]}


class Serving(Package):
    """Serving benchmark: milabench runs the inference server (milabench.commands.serving), main.py is only the
    client: benchmate.benchserve, one process per ``client.passes`` entry, each pass its kind's client
    (benchmate.benchserve.kinds: vLLM's serving benchmark, lm-eval, QualityBench, SWE-bench, Terminal-Bench, BFCL,
    docparse, vqa, retrieval, decision, speech, images).

    Everything backend specific (launcher, flags, environment, multi-node layout) lives in the server
    commands; this file only reads the config. Replaces benchmarks/vllm.

    Environments: ``requirements.toml`` (vLLM), or the entry's ``requirements: <name>`` set:
    ``omni`` (vLLM-Omni: images, video, speech), ``decision`` (transformers, the System One server)."""

    base_requirements = "requirements.in"
    prepare_script = "prepare.py"
    main_script = "main.py"

    async def install(self):
        await super().install()
        for package in NO_DEPS.get(self.requirements_set, []):
            await self.pip_install("--no-deps", package)

    def make_env(self):
        env = super().make_env()
        env["XDG_CACHE_HOME"] = str(self.dirs.cache)
        env["MILABENCH_TIMELINE_DB"] = str(self.logdir / "benchmark_results.db")
        return env

    def _arch(self) -> str:
        return self.config.get("system", {}).get("arch", "cuda")

    def _variant(self) -> dict:
        return (self.config.get("variants") or {}).get(self._arch(), {})

    def _merged_section(self, name: str, *, prepare: bool = False) -> dict:
        shared = dict(self.config.get(name, {}) or {})
        variant = dict(self._variant().get(name, {}) or {})
        argv = merge(shared.get("argv", {}), variant.get("argv", {}))
        if prepare and name == "client" and isinstance(argv, dict):
            argv = merge(argv, {"--num-prompts": 1})
        merged = merge(shared, variant)
        merged["argv"] = argv
        return merged

    def server_argv(self, prepare=False):
        return assemble_options(self._merged_section("server", prepare=prepare)["argv"])

    def client_argv(self, prepare=False):
        return assemble_options(self._merged_section("client", prepare=prepare)["argv"])

    def client_passes(self) -> list[dict]:
        # same lookup as main.py: the arch variant's passes replace the shared ones
        variant = self._variant().get("client") or {}
        passes = variant.get("passes") or (self.config.get("client") or {}).get("passes") or []
        # passes whose requests exceed the server's context are left out (not run, not failed)
        from benchmate.benchserve import fits_context

        max_len = (self._merged_section("server").get("argv") or {}).get("--max-model-len")
        return [spec for spec in passes if fits_context(spec, max_len)]

    @property
    def argv(self):
        return self.client_argv()

    def build_prepare_plan(self):
        # Prefer prepare-friendly client argv (1 prompt) while still downloading
        # the server model from the positional / server argv.
        prep = self.dirs.code / self.prepare_script
        if self.prepare_script is None or not prep.exists():
            return cmd.VoidCommand(self)
        argv = self.server_argv(prepare=True) + ["--"] + self.client_argv(prepare=True)
        return cmd.PackCommand(
            self, prep, *argv, env=self.make_env(), cwd=prep.parent
        )

    def _tagged(self, *tags):
        return self.copy(cmd.clone_with(self.config, {"tag": [*self.config["tag"], *tags]}))

    def inference_server(self):
        server = self._merged_section("server")
        # the port: the client's --port if the config sets one, else the system's serve port
        client_argv = with_serve_port(self.client_argv())
        return InferenceServer(
            # stopped by a signal once the clients are done: its exit code is not a result
            self._tagged("server", "nolog"),
            *with_serve_port(self.server_argv(), _flag(client_argv, "--port")),
            backend=server.get("backend", "vllm"),
            command=server.get("command"),
            entry=self.dirs.code / "atom_server_entry.py",
            host=_flag(client_argv, "--host", "127.0.0.1"),
            port=int(_flag(client_argv, "--port")),
            cwd=str(self.dirs.code),
        )

    def client(self, *args, pack=None):
        pack = pack or self
        main = self.dirs.code / self.main_script
        return cmd.VoirCommand(
            cmd.PackCommand(pack, *args, *with_serve_port(self.client_argv())), cwd=str(main.parent)
        ).use_stdout()

    def pass_pack(self, spec):
        """A client pass as its own benchmark: ``<name>.<pass>``, tagged with the pass name.

        Its own voir monitor and .data file (``<name>.<pass>.<job>.data``), so ``milabench report`` lists every
        load point and its power on its own row. Scoring passes (benchmate.benchserve.kinds: lm-eval, QualityBench,
        docparse quality, vqa, ...) report scores, not a rate: nolog, or the report counts them as failed runs."""
        from benchmate.benchserve.kinds import is_score_pass

        name = spec["name"]
        extra = ["nolog"] if is_score_pass(spec, self.config) else []
        tag = [f"{self.config['tag'][0]}.{name}", *self.config["tag"][1:], *extra]
        return self.copy(cmd.clone_with(self.config, {"name": f"{self.config['name']}.{name}", "tag": tag}))

    def clients(self):
        """One client per ``client.passes`` entry (in order), each its own benchmark; one perf client without passes"""
        passes = self.client_passes()
        if not passes:
            return self.client("--mode", "perf")
        return PassSequence(*(self.client("--pass", spec["name"], pack=self.pass_pack(spec)) for spec in passes))

    def build_run_plan(self):
        section = self._merged_section("server")
        server = self.inference_server()
        # ``server.multinode: dp``: one server per node joined by data parallelism; otherwise the backend's
        # own multi-node layout (vLLM: Ray)
        service, stop = server.deploy(multinode=section.get("multinode"), dp_local=int(section.get("dp_local", 1)))
        ready_timeout = int(_flag(self.client_argv(), "--ready-check-timeout-sec", 3600))
        return InferencePlan(self, service, self.clients(), ready=server.ready, stop=stop, ready_timeout=ready_timeout)


__pack__ = Serving
