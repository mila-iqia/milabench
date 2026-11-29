"""Tests for pure-logic functions in milabench.sizer."""

import io
import time
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from cantilever.core.statstream import StatStream

from milabench.sizer import (
    BenchStats,
    MemoryUsageExtractor,
    OBSERVATION_FIELD_ORDER,
    Sizer,
    SizerOptions,
    arch_to_device,
    broadcast,
    compact_dump,
    deduplicate_observation,
    observation_memory,
    to_octet,
    _fixed_overhead,
    _fit_torchmem_vs_batch,
    _obs_pair_octets,
    _dump_scaling_yaml,
    _torch_backend_info,
)


# ---------------------------------------------------------------------------
# to_octet: metric-prefix byte string → float
# ---------------------------------------------------------------------------

class TestToOctet:
    """Tests for to_octet(), the byte-string parser."""

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("1 GiB", 1 * 1024**3),
            ("2 GiB", 2 * 1024**3),
            ("0.5 GiB", 0.5 * 1024**3),
        ],
    )
    def test_gibibytes(self, value, expected):
        # to_octet doesn't handle spaces — strip them as the callers do
        assert to_octet(value.replace(" ", "")) == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("1GB", 1 * 10**9),
            ("2GB", 2 * 10**9),
            ("0.5GB", 0.5 * 10**9),
        ],
    )
    def test_gigabytes_si(self, value, expected):
        assert to_octet(value) == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("12Go", 12 * 10**9),
            ("48Go", 48 * 10**9),
        ],
    )
    def test_gigaoctets(self, value, expected):
        assert to_octet(value) == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("1024MiB", 1024 * 1024**2),
            ("41920MiB", 41920 * 1024**2),
            ("512MiB", 512 * 1024**2),
        ],
    )
    def test_mebibytes(self, value, expected):
        assert to_octet(value) == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("500MB", 500 * 10**6),
            ("1MB", 1 * 10**6),
        ],
    )
    def test_megabytes_si(self, value, expected):
        assert to_octet(value) == expected

    def test_terabytes(self):
        assert to_octet("1TB") == 10**12

    def test_tebibytes(self):
        assert to_octet("1TiB") == 1024**4

    def test_kilobytes(self):
        assert to_octet("4kB") == 4 * 10**3

    def test_kibibytes(self):
        assert to_octet("4kiB") == 4 * 1024**1

    def test_plain_octets_with_suffix(self):
        assert to_octet("1000o") == 1000.0

    def test_plain_ioctets(self):
        assert to_octet("2048io") == 2048.0

    def test_bare_number(self):
        assert to_octet("42") == 42.0

    def test_zero(self):
        assert to_octet("0") == 0.0


# ---------------------------------------------------------------------------
# arch_to_device: arch string → device type
# ---------------------------------------------------------------------------

class TestArchToDevice:
    @pytest.mark.parametrize(
        "arch, expected",
        [
            ("cuda", "cuda"),
            ("cpu", "cpu"),
            ("rocm", "cuda"),
            ("xpu", "xpu"),
            ("hpu", "hpu"),
            ("mps", "mps"),
            ("meta", "meta"),
        ],
    )
    def test_known_architectures(self, arch, expected):
        assert arch_to_device(arch) == expected

    def test_unknown_arch_defaults_to_cpu(self):
        assert arch_to_device("nonexistent_arch") == "cpu"

    def test_empty_string_defaults_to_cpu(self):
        assert arch_to_device("") == "cpu"


# ---------------------------------------------------------------------------
# broadcast: call a list of delegates with error resilience
# ---------------------------------------------------------------------------

class TestBroadcast:
    def test_calls_all_delegates(self):
        results = []
        broadcast([lambda x: results.append(x), lambda x: results.append(x * 2)], 5)
        assert results == [5, 10]

    def test_empty_delegates(self):
        broadcast([], 1, 2, 3)

    def test_error_in_one_does_not_stop_others(self, capsys):
        results = []

        def bad(_):
            raise ValueError("boom")

        def good(x):
            results.append(x)

        broadcast([bad, good], 42)
        assert results == [42]
        captured = capsys.readouterr()
        assert "boom" in captured.out

    def test_passes_kwargs(self):
        received = {}

        def capture(**kw):
            received.update(kw)

        broadcast([capture], key="val")
        assert received == {"key": "val"}


# ---------------------------------------------------------------------------
# BenchStats: dataclass helpers
# ---------------------------------------------------------------------------

class TestBenchStats:
    def test_initial_state(self):
        bs = BenchStats("test_bench")
        assert bs.benchname == "test_bench"
        assert bs.active_count == 0
        assert bs.rc == []
        assert bs.early_stopped == []

    def test_max_memory_usage_prefers_torchmem(self):
        bs = BenchStats("b")
        bs.torchmem_usage += 500
        bs.max_usage += 100
        assert bs.max_memory_usage() == 500

    def test_max_memory_usage_falls_back_to_max_usage(self):
        bs = BenchStats("b")
        bs.max_usage += 300
        bs.max_usage += 400
        assert bs.max_memory_usage() == 400

    def test_max_memory_usage_no_data(self):
        bs = BenchStats("b")
        assert bs.max_memory_usage() == float("-inf")

    def test_has_stopped_early_false_when_empty(self):
        bs = BenchStats("b")
        assert bs.has_stopped_early() is False

    def test_has_stopped_early_true(self):
        bs = BenchStats("b")
        bs.early_stopped.append(True)
        assert bs.has_stopped_early() is True

    def test_has_stopped_early_last_false(self):
        bs = BenchStats("b")
        bs.early_stopped.append(True)
        bs.early_stopped.append(False)
        assert bs.has_stopped_early() is False

    def test_statstream_fields_accumulate(self):
        bs = BenchStats("b")
        bs.perf += 10.0
        bs.perf += 20.0
        assert bs.perf.avg == 15.0
        assert bs.perf.current_count == 2


class TestMemoryUsageExtractorPerGpu:
    def test_gpudata_records_per_gpu_peak_not_cluster_sum(self, tmp_path, monkeypatch):
        save = tmp_path / "scaling.yaml"
        save.write_text("version: 2.0\n")

        opts = MagicMock()
        opts.save = str(save)
        opts.config = str(save)
        monkeypatch.setattr(SizerOptions, "instance", staticmethod(lambda: opts))

        layer = MemoryUsageExtractor()
        layer.filepath = str(save)

        pack = MagicMock()
        pack.config = {"name": "resnet152-ddp-gpus"}

        gpudata = {
            str(i): {"memory": [31240, 192000], "load": 0.95} for i in range(8)
        }
        entry = MagicMock()
        entry.pack = pack
        entry.data = {"gpudata": gpudata}

        layer.on_start(entry)
        layer.on_data(entry)

        # Idle multi-GPU SMI spike must not raise the peak.
        spike = {
            str(i): {"memory": [249924, 294896], "load": 0.08} for i in range(8)
        }
        entry.data = {"gpudata": spike}
        layer.on_data(entry)
        layer.on_batch_size_set(pack, None, 256)
        layer.on_cpu_count_set(pack, None, 8)
        entry.data = {"rate": 13000.0}
        layer.on_data(entry)
        entry.data = {"return_code": 0}
        layer.on_end(entry)

        stats = layer._benchstat["resnet152-ddp-gpus"]
        assert stats.max_usage.current_count == 1
        assert int(stats.max_usage.max) == 31240
        # Cluster sum of one poll — must not be what we store.
        assert int(stats.max_usage.max) != 31240 * 8

        obs = layer.memory["resnet152-ddp-gpus"]["observations"][-1]
        assert obs["memory"] == "31240 MiB"

    def test_has_stopped_early_false_when_empty(self):
        bs = BenchStats("b")
        assert bs.has_stopped_early() is False

    def test_has_stopped_early_true(self):
        bs = BenchStats("b")
        bs.early_stopped.append(True)
        assert bs.has_stopped_early() is True

    def test_has_stopped_early_last_false(self):
        bs = BenchStats("b")
        bs.early_stopped.append(True)
        bs.early_stopped.append(False)
        assert bs.has_stopped_early() is False

    def test_statstream_fields_accumulate(self):
        bs = BenchStats("b")
        bs.perf += 10.0
        bs.perf += 20.0
        assert bs.perf.avg == 15.0
        assert bs.perf.current_count == 2


# ---------------------------------------------------------------------------
# deduplicate_observation: the core deduplication logic (0% coverage)
# ---------------------------------------------------------------------------

def _obs(batch_size, cpu, memory_mib, perf, t=None):
    """Helper to build an observation dict."""
    return {
        "batch_size": batch_size,
        "cpu": cpu,
        "memory": f"{memory_mib} MiB",
        "perf": perf,
        "time": t or int(time.time()),
    }


class TestDeduplicateObservation:

    def test_empty_input(self):
        assert deduplicate_observation({}) == {}

    def test_version_key_preserved(self):
        result = deduplicate_observation({"version": 2.0})
        assert result["version"] == 2.0

    def test_bench_with_no_observations(self):
        scaling = {"mybench": {"observations": []}}
        result = deduplicate_observation(scaling)
        assert result["mybench"]["observations"] == []

    def test_single_observation_kept(self):
        obs = _obs(32, 4, 1000, 100.0)
        scaling = {"bench": {"observations": [obs]}}
        result = deduplicate_observation(scaling)
        assert len(result["bench"]["observations"]) == 1
        assert result["bench"]["observations"][0]["batch_size"] == 32

    def test_single_observation_zero_perf_dropped(self):
        obs = _obs(32, 4, 1000, 0)
        scaling = {"bench": {"observations": [obs]}}
        result = deduplicate_observation(scaling)
        assert result["bench"]["observations"] == []

    def test_unique_observations_all_kept(self):
        scaling = {
            "bench": {
                "observations": [
                    _obs(16, 4, 500, 50.0),
                    _obs(32, 4, 1000, 100.0),
                    _obs(64, 8, 2000, 200.0),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        sizes = [o["batch_size"] for o in result["bench"]["observations"]]
        assert sorted(sizes) == [16, 32, 64]

    def test_duplicates_merged_when_similar(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    _obs(32, 4, 1000, 100.0, t),
                    _obs(32, 4, 1005, 101.0, t + 10),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = result["bench"]["observations"]
        assert len(obs) == 1
        assert obs[0]["batch_size"] == 32
        assert obs[0]["time"] == t + 10

    def test_duplicates_not_merged_when_very_different(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    _obs(32, 4, 1000, 100.0, t),
                    _obs(32, 4, 5000, 500.0, t + 10),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = result["bench"]["observations"]
        assert len(obs) == 2

    def test_zero_perf_entries_excluded_from_merge(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    _obs(32, 4, 1000, 100.0, t),
                    _obs(32, 4, 1000, 0, t + 1),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = result["bench"]["observations"]
        # Only the perf>0 entry remains (single valid → should_generate_single)
        assert len(obs) == 1
        assert obs[0]["perf"] > 0

    def test_all_duplicate_entries_zero_perf_dropped(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    _obs(32, 4, 1000, 0, t),
                    _obs(32, 4, 1000, 0, t + 1),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        assert result["bench"]["observations"] == []

    def test_output_sorted_by_batch_size(self):
        scaling = {
            "bench": {
                "observations": [
                    _obs(64, 4, 2000, 200.0),
                    _obs(16, 4, 500, 50.0),
                    _obs(32, 4, 1000, 100.0),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        sizes = [o["batch_size"] for o in result["bench"]["observations"]]
        assert sizes == sorted(sizes)

    def test_multiple_benchmarks_handled_independently(self):
        scaling = {
            "version": 2.0,
            "bench_a": {"observations": [_obs(32, 4, 1000, 100.0)]},
            "bench_b": {"observations": [_obs(64, 8, 2000, 200.0)]},
        }
        result = deduplicate_observation(scaling)
        assert "bench_a" in result
        assert "bench_b" in result
        assert result["version"] == 2.0

    def test_three_similar_duplicates_merged(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    _obs(32, 4, 1000, 100.0, t),
                    _obs(32, 4, 1002, 100.5, t + 5),
                    _obs(32, 4, 1001, 100.2, t + 10),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = result["bench"]["observations"]
        assert len(obs) == 1
        assert obs[0]["batch_size"] == 32

    def test_metadata_carried_from_earliest_on_merge(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    {
                        **_obs(32, 8, 1000, 100.0, t),
                        "backend": "7.2.26015",
                        "flavor": "rocm7.2",
                        "torch": "2.11.0",
                    },
                    _obs(32, 8, 1005, 101.0, t + 10),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = result["bench"]["observations"]
        assert len(obs) == 1
        assert obs[0]["backend"] == "7.2.26015"
        assert obs[0]["flavor"] == "rocm7.2"
        assert obs[0]["torch"] == "2.11.0"

    def test_earliest_metadata_wins_on_conflict(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    {
                        **_obs(32, 8, 5000, 500.0, t),
                        "backend": "old-backend",
                        "torch": "2.10.0",
                    },
                    {
                        **_obs(32, 8, 1000, 100.0, t + 10),
                        "backend": "new-backend",
                        "torch": "2.11.0",
                    },
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = sorted(result["bench"]["observations"], key=lambda o: o["time"])
        assert len(obs) == 2
        assert obs[0]["backend"] == "old-backend"
        assert obs[1]["backend"] == "new-backend"

    def test_mixed_unique_and_duplicate(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    _obs(16, 4, 500, 50.0, t),
                    _obs(32, 4, 1000, 100.0, t),
                    _obs(32, 4, 1003, 101.0, t + 10),
                    _obs(64, 8, 2000, 200.0, t),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = result["bench"]["observations"]
        sizes = [o["batch_size"] for o in obs]
        assert sorted(sizes) == [16, 32, 64]

    def test_merged_observation_memory_format(self):
        t = int(time.time())
        scaling = {
            "bench": {
                "observations": [
                    _obs(32, 4, 1000, 100.0, t),
                    _obs(32, 4, 1010, 101.0, t + 10),
                ]
            }
        }
        result = deduplicate_observation(scaling)
        obs = result["bench"]["observations"][0]
        assert "MiB" in obs["memory"]
        assert isinstance(obs["perf"], float)


# ---------------------------------------------------------------------------
# compact_dump: YAML formatting
# ---------------------------------------------------------------------------

class TestCompactDump:
    def test_returns_dumper_class(self):
        dumper = compact_dump()
        assert issubclass(dumper, yaml.SafeDumper)

    def test_roundtrip_preserves_data(self):
        data = {
            "bench": {
                "observations": [
                    {"batch_size": 32, "memory": "1000 MiB", "perf": 100.0},
                    {"batch_size": 64, "memory": "2000 MiB", "perf": 200.0},
                ]
            }
        }
        dumped = yaml.dump(data, Dumper=compact_dump())
        reloaded = yaml.safe_load(dumped)
        assert reloaded == data

    def test_normalize_observation_field_order(self):
        obs = deduplicate_observation(
            {
                "bench": {
                    "observations": [
                        {
                            "perf": 783.15,
                            "time": 1786027220,
                            "cpu": 8,
                            "batch_size": 32,
                            "memory": "18325 MiB",
                            "torchmem": "14045 MiB",
                            "torch": "2.11.0",
                            "flavor": "rocm7.2",
                            "backend": "7.2.26015",
                        }
                    ]
                }
            }
        )["bench"]["observations"][0]

        assert list(obs.keys()) == [
            key for key in OBSERVATION_FIELD_ORDER if key in obs
        ]

    def test_dump_preserves_observation_field_order(self):
        scaling = deduplicate_observation(
            {
                "bench": {
                    "observations": [
                        {
                            "perf": 783.15,
                            "time": 1786027220,
                            "cpu": 8,
                            "batch_size": 32,
                            "memory": "18325 MiB",
                            "torchmem": "14045 MiB",
                            "torch": "2.11.0",
                            "flavor": "rocm7.2",
                            "backend": "7.2.26015",
                        }
                    ]
                }
            }
        )
        buf = io.StringIO()
        _dump_scaling_yaml(scaling, buf)
        line = next(
            line for line in buf.getvalue().splitlines() if "batch_size: 32" in line
        )
        assert line.lstrip().startswith("- {batch_size:")


# ---------------------------------------------------------------------------
# fixed + torchmem helpers
# ---------------------------------------------------------------------------

def _pair_obs(batch_size, memory_mib, torchmem_mib, perf=100.0):
    return {
        "batch_size": batch_size,
        "cpu": 8,
        "memory": f"{memory_mib} MiB",
        "torchmem": f"{torchmem_mib} MiB",
        "perf": perf,
        "time": 0,
    }


class TestObsPairOctets:
    def test_returns_both(self):
        pair = _obs_pair_octets(_pair_obs(32, 4000, 2500))
        assert pair is not None
        mem, alloc = pair
        assert mem == to_octet("4000MiB")
        assert alloc == to_octet("2500MiB")

    def test_missing_torchmem(self):
        assert _obs_pair_octets({"memory": "1000 MiB", "batch_size": 1}) is None

    def test_zero_torchmem_treated_as_missing(self):
        assert _obs_pair_octets(_pair_obs(32, 4000, 0)) is None

    def test_jaxmem_fallback(self):
        obs = {
            "memory": "3000 MiB",
            "jaxmem": "2000 MiB",
            "batch_size": 8,
        }
        pair = _obs_pair_octets(obs)
        assert pair is not None
        assert pair[1] == to_octet("2000MiB")


class TestFixedOverhead:
    def test_median_gap(self):
        obs = [
            _pair_obs(16, 3600, 1600),  # gap 2000
            _pair_obs(32, 5200, 3200),  # gap 2000
            _pair_obs(64, 8400, 6400),  # gap 2000
        ]
        fixed = _fixed_overhead(obs)
        assert fixed == pytest.approx(to_octet("2000MiB"))

    def test_clamps_negative_gap(self):
        obs = [_pair_obs(16, 1000, 1500)]  # torchmem > nvml
        assert _fixed_overhead(obs) == 0.0

    def test_none_without_pairs(self):
        assert _fixed_overhead([{"batch_size": 1, "memory": "1000 MiB"}]) is None


class TestFitTorchmemVsBatch:
    def test_linear_through_origin(self):
        # torchmem = 100 MiB * batch
        obs = [
            _pair_obs(16, 3600, 1600),
            _pair_obs(32, 5200, 3200),
            _pair_obs(64, 8400, 6400),
        ]
        alpha, beta = _fit_torchmem_vs_batch(obs)
        assert alpha == pytest.approx(to_octet("100MiB"), rel=1e-6)
        assert beta == pytest.approx(0.0, abs=to_octet("1MiB"))

    def test_none_when_non_positive_slope(self):
        obs = [
            _pair_obs(16, 5000, 4000),
            _pair_obs(32, 4500, 3000),  # torchmem shrinks with batch
        ]
        assert _fit_torchmem_vs_batch(obs) is None

    def test_none_with_single_point(self):
        assert _fit_torchmem_vs_batch([_pair_obs(16, 3600, 1600)]) is None

    def test_none_when_all_torchmem_zero(self):
        obs = [
            _pair_obs(16, 3600, 0),
            _pair_obs(32, 5200, 0),
            _pair_obs(64, 8400, 0),
        ]
        assert _fit_torchmem_vs_batch(obs) is None


class TestObservationMemoryZeroTorchmem:
    def test_skips_zero_torchmem_uses_nvml(self):
        obs = _pair_obs(64, 8400, 0)
        assert observation_memory(obs) == to_octet("8400MiB")

    def test_prefers_positive_torchmem(self):
        obs = _pair_obs(64, 8400, 6400)
        assert observation_memory(obs) == to_octet("6400MiB")


class TestAutoSizeZeroTorchmem:
    def test_falls_back_to_nvml_fit(self, tmp_path):
        """All-zero torchmem must not crash; NVML memory still sizes the batch."""
        profile = tmp_path / "scaling.yaml"
        profile.write_text(
            yaml.dump(
                {
                    "resnet152-ddp-gpus": {
                        "observations": [
                            _pair_obs(64, 14760, 0, perf=100),
                            _pair_obs(128, 21110, 0, perf=200),
                            _pair_obs(256, 33213, 0, perf=300),
                        ]
                    }
                }
            )
        )
        sizer = Sizer(
            sizer=SizerOptions(auto=True),
            config=str(profile),
        )
        size = sizer.auto_size("resnet152-ddp-gpus", "40000 MiB")
        assert size is not None
        assert size > 1


# ---------------------------------------------------------------------------
# torch / backend version stamping on scaling observations
# ---------------------------------------------------------------------------

def fake_torch_module(version, cuda=None, hip=None):
    """A torch stub complete enough for ``torchversion.get_pytorch_version``."""
    import types

    fake = types.ModuleType("torch")
    fake.__version__ = version
    fake.version = types.SimpleNamespace(cuda=cuda, hip=hip)
    fake.__config__ = types.SimpleNamespace(show=lambda: "header\ncompiler\n")
    return fake


class TestTorchBackendInfo:
    def test_cuda_backend(self, monkeypatch):
        import sys

        monkeypatch.setitem(
            sys.modules, "torch", fake_torch_module("2.7.0+cu128", cuda="12.8")
        )

        info = _torch_backend_info()
        assert info == {
            "torch": "2.7.0",
            "torch_local": "cu128",
            "backend": "cuda",
            "backend_version": "12.8",
        }

    def test_rocm_backend(self, monkeypatch):
        import sys

        monkeypatch.setitem(
            sys.modules, "torch", fake_torch_module("2.7.0+rocm6.3", hip="6.3.42134")
        )

        info = _torch_backend_info()
        assert info["backend"] == "rocm"
        assert info["backend_version"] == "6.3.42134"
        assert info["torch"] == "2.7.0"
        assert info["torch_local"] == "rocm6.3"

    def test_version_without_local_label(self, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "torch", fake_torch_module("2.7.0", cuda="12.8"))

        info = _torch_backend_info()
        assert info["torch"] == "2.7.0"
        assert "torch_local" not in info

    def test_missing_torch(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def _raise(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("no torch")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _raise)
        assert _torch_backend_info() == {}

    def test_reads_version_from_bench_venv(self, monkeypatch):
        """The bench's own venv is queried, not the one milabench runs in."""
        import milabench.metadata as metadata
        import milabench.sizer as sizer_module

        calls = []

        def fake_fetch(pack):
            calls.append(pack)
            return {"torch": "2.9.1+rocm7.0", "hip": "7.0.1", "cuda": None}

        monkeypatch.setattr(metadata, "fetch_torch_version", fake_fetch)
        monkeypatch.setattr(sizer_module, "_torch_version_cache", {})

        pack = SimpleNamespace(dirs=SimpleNamespace(venv="/tmp/venv/torch"))
        info = _torch_backend_info(pack)

        assert info == {
            "torch": "2.9.1",
            "torch_local": "rocm7.0",
            "backend": "rocm",
            "backend_version": "7.0.1",
        }
        assert calls == [pack]

        # cached per venv: a second pack on the same venv does not respawn a subprocess
        _torch_backend_info(SimpleNamespace(dirs=SimpleNamespace(venv="/tmp/venv/torch")))
        assert len(calls) == 1


class TestPushObservationVersions:
    def test_observation_includes_backend_fields(self, tmp_path, monkeypatch):
        import sys

        monkeypatch.setitem(
            sys.modules, "torch", fake_torch_module("2.6.0+cu124", cuda="12.4")
        )

        save_path = tmp_path / "out.yaml"
        monkeypatch.setattr(
            SizerOptions,
            "instance",
            classmethod(lambda cls: SizerOptions(save=str(save_path), config=None)),
        )

        extractor = MemoryUsageExtractor()
        extractor.filepath = str(save_path)
        extractor.memory = {"version": 2.0}

        stats = BenchStats("bert-fp16")
        stats.cpu += 8
        stats.batch_size += 16
        stats.perf += 100.0
        stats.max_usage += 4000

        extractor.push_observation(stats)
        obs = extractor.memory["bert-fp16"]["observations"][0]
        assert obs["torch"] == "2.6.0"
        assert obs["torch_local"] == "cu124"
        assert obs["backend"] == "cuda"
        assert obs["backend_version"] == "12.4"
        assert "revision" not in obs

    def test_observation_is_yaml_serializable(self, tmp_path, monkeypatch):
        """torch.__version__ is a str subclass that yaml refuses to represent."""
        import sys

        class TorchVersion(str):
            pass

        monkeypatch.setitem(
            sys.modules,
            "torch",
            fake_torch_module(TorchVersion("2.11.0+rocm7.2"), hip="7.2.26015"),
        )

        save_path = tmp_path / "out.yaml"
        monkeypatch.setattr(
            SizerOptions,
            "instance",
            classmethod(lambda cls: SizerOptions(save=str(save_path), config=None)),
        )

        extractor = MemoryUsageExtractor()
        extractor.filepath = str(save_path)
        extractor.memory = {"version": 2.0}

        stats = BenchStats("bert-fp16")
        stats.cpu += 8
        stats.batch_size += 16
        stats.perf += 100.0
        stats.max_usage += 4000

        extractor.push_observation(stats)
        extractor.save()

        saved = yaml.safe_load(save_path.read_text())
        obs = saved["bert-fp16"]["observations"][0]
        assert obs["torch"] == "2.11.0"
        assert obs["torch_local"] == "rocm7.2"
        assert obs["backend_version"] == "7.2.26015"


# ---------------------------------------------------------------------------
# StatStream integration (used heavily in sizer)
# ---------------------------------------------------------------------------

class TestStatStreamUsage:
    """Verify StatStream behaves as sizer.py assumes."""

    def test_basic_accumulation(self):
        s = StatStream(drop_first_obs=0)
        s += 10
        s += 20
        assert s.current_count == 2
        assert s.avg == 15.0
        assert s.max == 20
        assert s.min == 10

    def test_empty_stream_defaults(self):
        s = StatStream(drop_first_obs=0)
        assert s.current_count == 0
        assert s.max == float("-inf")

    def test_single_value(self):
        s = StatStream(drop_first_obs=0)
        s += 42
        assert s.avg == 42.0
        assert s.current_count == 1
        assert s.sd == 0.0


# ---------------------------------------------------------------------------
# OOM markers: {batch_size: N, oom: true} bound the predicted batch size
# ---------------------------------------------------------------------------

def _oom_obs(batch, time_=0):
    return {"batch_size": batch, "oom": True, "cpu": 8, "time": time_}


def _oom_sizer(tmp_path, observations, **options):
    profile = tmp_path / "scaling.yaml"
    profile.write_text(yaml.dump({"bench": {"observations": observations}}))
    return Sizer(sizer=SizerOptions(auto=True, **options), config=str(profile))


class TestOOMMarkers:
    # 1000 MiB per batch, 1000 MiB fixed: 40000 MiB predicts ~39 without markers
    OK = [_pair_obs(8, 9000, 8000, perf=10), _pair_obs(16, 17000, 16000, perf=20)]

    def test_marker_is_not_fitted(self, tmp_path):
        without = _oom_sizer(tmp_path, self.OK)._auto_size("bench", "40000 MiB")
        sizer = _oom_sizer(tmp_path, self.OK + [_oom_obs(64)])
        assert sizer._auto_size("bench", "40000 MiB") == without

    def test_prediction_below_marker_is_kept(self, tmp_path):
        sizer = _oom_sizer(tmp_path, self.OK + [_oom_obs(64)])
        expected = _oom_sizer(tmp_path, self.OK).auto_size("bench", "40000 MiB")
        assert sizer.auto_size("bench", "40000 MiB") == expected < 64

    def test_bisects_between_completed_and_oom(self, tmp_path):
        sizer = _oom_sizer(tmp_path, self.OK + [_oom_obs(32)])
        # predicted ~39 >= 32: halfway between 16 (completed) and 32 (OOM)
        assert sizer.auto_size("bench", "40000 MiB") == 24

    def test_smallest_marker_wins(self, tmp_path):
        sizer = _oom_sizer(tmp_path, self.OK + [_oom_obs(48), _oom_obs(32)])
        # halfway between 16 and 32, not 16 and 48
        assert sizer.auto_size("bench", "40000 MiB") == 24

    def test_converged_uses_largest_completed(self, tmp_path):
        sizer = _oom_sizer(tmp_path, self.OK + [_oom_obs(17)])
        assert sizer.auto_size("bench", "40000 MiB") == 16

    def test_multiple_rounding_does_not_reach_oom(self, tmp_path):
        sizer = _oom_sizer(tmp_path, self.OK + [_oom_obs(32)], multiple=8)
        assert sizer.auto_size("bench", "40000 MiB") == 24

    def test_outdated_marker_ignored(self, tmp_path):
        """An OOM at a batch size that later completed no longer bounds the prediction."""
        sizer = _oom_sizer(tmp_path, self.OK + [_oom_obs(12)])
        expected = _oom_sizer(tmp_path, self.OK).auto_size("bench", "40000 MiB")
        assert sizer.auto_size("bench", "40000 MiB") == expected

    def test_single_point_bisects_without_fit(self, tmp_path):
        """One completed batch size cannot be fitted: bisect between it and the OOM one."""
        sizer = _oom_sizer(tmp_path, [_pair_obs(8, 9000, 8000, perf=10), _oom_obs(240)])
        assert sizer.auto_size("bench", "40000 MiB") == 120

    def test_single_point_without_marker_keeps_default(self, tmp_path):
        sizer = _oom_sizer(tmp_path, [_pair_obs(8, 9000, 8000, perf=10)])
        assert sizer.auto_size("bench", "40000 MiB") is None

    def test_dedupe_keeps_latest_marker(self):
        scaling = {"bench": {"observations": self.OK + [_oom_obs(32, 1), _oom_obs(32, 5)]}}
        obs = deduplicate_observation(scaling)["bench"]["observations"]
        ooms = [o for o in obs if o.get("oom")]
        assert len(ooms) == 1 and ooms[0]["time"] == 5
        assert len(obs) == 3

    def test_marker_dumped_compact(self):
        out = io.StringIO()
        _dump_scaling_yaml({"bench": {"observations": [_oom_obs(32)]}}, out)
        assert "{batch_size: 32, oom: true, cpu: 8, time: 0}" in out.getvalue()


class TestExtractorRecordsOOM:
    def _extractor(self, tmp_path, monkeypatch):
        save_path = tmp_path / "out.yaml"
        monkeypatch.setattr(
            SizerOptions,
            "instance",
            classmethod(lambda cls: SizerOptions(save=str(save_path), config=None)),
        )
        monkeypatch.setattr("milabench.sizer._torch_backend_info", lambda pack=None: {})
        extractor = MemoryUsageExtractor()
        extractor.memory = {}
        return extractor, save_path

    def _entry(self, event, data):
        pack = SimpleNamespace(config={"name": "bench"})
        return SimpleNamespace(pack=pack, event=event, data=data, tag=[])

    def _run(self, extractor, lines, rc):
        pack = SimpleNamespace(config={"name": "bench"})
        extractor.on_batch_size_set(pack, None, 64)
        extractor(self._entry("start", {}))
        for line in lines:
            extractor(self._entry("line", line))
        extractor(self._entry("end", {"return_code": rc}))

    def test_oom_failure_records_marker(self, tmp_path, monkeypatch):
        extractor, path = self._extractor(tmp_path, monkeypatch)
        self._run(extractor, ["torch.OutOfMemoryError: CUDA out of memory. Tried to allocate"], rc=1)
        obs = yaml.safe_load(path.read_text())["bench"]["observations"]
        assert obs == [{"batch_size": 64, "oom": True, "cpu": 0, "time": obs[0]["time"]}]

    def test_other_failure_records_nothing(self, tmp_path, monkeypatch):
        extractor, path = self._extractor(tmp_path, monkeypatch)
        self._run(extractor, ["ValueError: something else"], rc=1)
        assert "bench" not in extractor.memory


class TestMemoryUsageExtractorOOM:
    """A failed run is recorded as out of memory (the sizer bisects below it next time), else the
    sizer retries the same batch size forever (LynxSizingEdge: llm-full-mp-gpus 7x at 144)."""

    def run(self, tmp_path, monkeypatch, memory, return_code, lines=()):
        save = tmp_path / "scaling.yaml"
        save.write_text("version: 2.0\n")
        opts = MagicMock()
        opts.save = str(save)
        opts.config = str(save)
        monkeypatch.setattr(SizerOptions, "instance", staticmethod(lambda: opts))

        layer = MemoryUsageExtractor()
        layer.filepath = str(save)
        pack = MagicMock()
        pack.config = {"name": "llm-full-mp-gpus"}
        entry = MagicMock()
        entry.pack = pack

        layer.on_start(entry)
        layer.on_batch_size_set(pack, None, 144)
        entry.data = {"gpudata": {str(i): {"memory": [memory, 183359], "load": 1.0} for i in range(8)}}
        layer.on_data(entry)
        for line in lines:
            entry.data = line
            layer.on_line(entry)
        entry.data = {"return_code": return_code}
        layer.on_end(entry)
        return layer.memory.get("llm-full-mp-gpus", {}).get("observations", [])

    def test_crash_with_a_full_gpu_is_oom(self, tmp_path, monkeypatch):
        obs = self.run(tmp_path, monkeypatch, memory=183342, return_code=1)
        assert [o["batch_size"] for o in obs if o.get("oom")] == [144]

    def test_killed_with_a_full_gpu_is_not_oom(self, tmp_path, monkeypatch):
        # executor timeout (SIGTERM): too slow, not out of memory
        obs = self.run(tmp_path, monkeypatch, memory=183342, return_code=-15)
        assert not any(o.get("oom") for o in obs)

    def test_crash_below_full_is_not_oom(self, tmp_path, monkeypatch):
        obs = self.run(tmp_path, monkeypatch, memory=120000, return_code=1)
        assert not any(o.get("oom") for o in obs)

    def test_nccl_out_of_memory_line_is_oom(self, tmp_path, monkeypatch):
        line = "lg01: NCCL WARN Cuda failure 2 'out of memory'"
        obs = self.run(tmp_path, monkeypatch, memory=120000, return_code=1, lines=[line])
        assert [o["batch_size"] for o in obs if o.get("oom")] == [144]


def test_cap_observed_counts_entries_copied_without_perf(tmp_path, monkeypatch):
    """diffusion-nodes is diffusion-gpus without perf: the cap is its largest batch (128), not
    the fit's 136 (180 GB of 183 GB at 128)"""
    from milabench.sizer import Sizer

    scaling = tmp_path / "scaling.yaml"
    obs = [
        f"  - {{batch_size: {bs}, cpu: 0, memory: {mem} MiB, torchmem: {mem - 2000} MiB, time: {i}}}"
        for i, (bs, mem) in enumerate([(32, 50000), (64, 95000), (128, 180638)])
    ]
    scaling.write_text("version: 2.0\ndiffusion-nodes:\n  observations:\n" + "\n".join(obs) + "\n")
    monkeypatch.setenv("MILABENCH_SIZER_AUTO", "1")
    monkeypatch.setenv("MILABENCH_SIZER_CONFIG", str(scaling))
    monkeypatch.setenv("MILABENCH_SIZER_CAP_OBSERVED", "1")
    monkeypatch.setenv("MILABENCH_SIZER_MULTIPLE", "8")

    assert Sizer().auto_size("diffusion-nodes", "183359 MiB") == 128


def _write_observations(tmp_path, bench, rows):
    scaling = tmp_path / "scaling.yaml"
    lines = []
    for bs, mem, t in rows:
        if mem is None:
            lines.append(f"  - {{batch_size: {bs}, oom: true, time: {t}}}")
        else:
            lines.append(f"  - {{batch_size: {bs}, cpu: 0, memory: {mem} MiB, perf: 1.0, time: {t}}}")
    scaling.write_text(f"version: 2.0\n{bench}:\n  observations:\n" + "\n".join(lines) + "\n")
    return scaling


def test_oom_bound_latest_observation_decides():
    from milabench.sizer import oom_bound

    ran = lambda bs, t: {"batch_size": bs, "memory": "1 MiB", "perf": 1.0, "time": t}
    oom = lambda bs, t: {"batch_size": bs, "oom": True, "time": t}
    # an OOM superseded by a later completion at the same size is outdated
    assert oom_bound([ran(64, 1), oom(128, 2), ran(128, 3)]) is None
    # completed then ran out of memory: at the edge, it fails some of the time
    assert oom_bound([ran(64, 1), ran(128, 2), oom(128, 3)]) == 128
    # an OOM below a larger completed batch is outdated
    assert oom_bound([oom(64, 1), ran(128, 2)]) is None


def test_cap_observed_steps_below_flaky_edge(tmp_path, monkeypatch):
    """dimenet: 3472 ran, OOM, ran, OOM -> the largest batch that completed below it (3392)"""
    from milabench.sizer import Sizer

    rows = [(64, 25060, 1), (128, 33542, 2), (3304, 176010, 3), (3488, None, 4), (3392, 180332, 5),
            (3472, 183274, 6), (3472, None, 7), (3472, 183160, 8), (3472, None, 9)]
    scaling = _write_observations(tmp_path, "dimenet", rows)
    monkeypatch.setenv("MILABENCH_SIZER_AUTO", "1")
    monkeypatch.setenv("MILABENCH_SIZER_CONFIG", str(scaling))
    monkeypatch.setenv("MILABENCH_SIZER_CAP_OBSERVED", "1")
    monkeypatch.setenv("MILABENCH_SIZER_MULTIPLE", "8")

    assert Sizer().auto_size("dimenet", "183359 MiB") == 3392


def test_optimized_skips_entries_without_perf_and_oom_sizes(tmp_path, monkeypatch):
    """optimized: the fastest batch that completed below the OOM bound; entries without perf
    (the -nodes copies) fall back to auto sizing instead of failing on obs["perf"]"""
    from milabench.sizer import Sizer

    scaling = tmp_path / "scaling.yaml"
    scaling.write_text(
        "version: 2.0\n"
        "bench:\n  observations:\n"
        "  - {batch_size: 64, cpu: 0, memory: 60000 MiB, perf: 10.0, time: 1}\n"
        "  - {batch_size: 96, cpu: 0, memory: 90000 MiB, perf: 12.0, time: 2}\n"
        "  - {batch_size: 128, cpu: 0, memory: 120000 MiB, perf: 15.0, time: 3}\n"
        "  - {batch_size: 128, oom: true, time: 4}\n"
        "bench-nodes:\n  observations:\n"
        "  - {batch_size: 32, cpu: 0, memory: 50000 MiB, time: 1}\n"
        "  - {batch_size: 64, cpu: 0, memory: 95000 MiB, time: 2}\n"
    )
    monkeypatch.setenv("MILABENCH_SIZER_AUTO", "1")
    monkeypatch.setenv("MILABENCH_SIZER_OPTIMIZED", "1")
    monkeypatch.setenv("MILABENCH_SIZER_CAP_OBSERVED", "1")
    monkeypatch.setenv("MILABENCH_SIZER_CONFIG", str(scaling))

    assert Sizer().size("bench", "183359 MiB") == 96
    assert Sizer().size("bench-nodes", "183359 MiB") == 64
