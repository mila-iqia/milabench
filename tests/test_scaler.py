import pytest
import yaml

from milabench.sizer import Sizer, SizerOptions, sizer_global


def test_scaler_use_override(multipack, config):
    sizer = Sizer(SizerOptions(batch_size=64, auto=False), config("scaling"))
    for k, pack in multipack.packs.items():
        assert sizer.size(pack, "48Go") == 64


def test_scaler_use_optimized(multipack, config):
    sizer = Sizer(
        SizerOptions(
            batch_size=None,
            auto=False,
            optimized=True,
        ),
        config("scaling"),
    )
    for k, pack in multipack.packs.items():
        assert sizer.size(pack, "48Go") == 138


def test_scaler_optimized_missing_benchmark(tmp_path):
    path = tmp_path / "scaling.yaml"
    path.write_text(yaml.safe_dump({"other-bench": {"observations": []}}))
    sizer = Sizer(
        SizerOptions(batch_size=None, auto=False, optimized=True),
        path,
    )
    assert sizer.optimized("resnet50", "48Go") is None


_values = [
    ("5Go", 27),  # Not a multiple of 8
    ("6Go", 32),
    ("12Go", 64),
    ("18Go", 96),
    ("24Go", 128),
    ("30Go", 160),
    ("48Go", 256),
    ("72Go", 384),
]


@pytest.mark.parametrize("capacity,expected", _values)
def test_scaler_autoscaler_lerp(multipack, config, capacity, expected):
    sizer = Sizer(SizerOptions(batch_size=None, auto=True, multiple=None), config("scaling"))
    for k, pack in multipack.packs.items():
        assert sizer.size(pack, capacity) == expected


_values_2 = [
    ("5Go", 24),  # a multiple of 8
    ("6Go", 32),
]


@pytest.mark.parametrize("capacity,expected", _values_2)
def test_scaler_autoscaler_lerp_multiple(multipack, config, capacity, expected):
    sizer = Sizer(
        SizerOptions(
            batch_size=None,
            auto=True,
            multiple=8,
        ),
        config("scaling"),
    )
    for k, pack in multipack.packs.items():
        assert sizer.size(pack, capacity) == expected


def test_scaler_disabled(multipack):
    for k, pack in multipack.packs.items():
        assert pack.argv == ["--batch_size", "auto_batch(12)"]


def fakeexec(pack):
    from milabench.sizer import resolve_argv

    final_args = resolve_argv(pack, pack.argv)
    return final_args


def test_scaler_enabled(multipack, config):
    from milabench.system import system_global
    from milabench.system import apply_system

    conf = {
        "gpu": {
            "capacity": "41920 MiB"
        },
        "sizer": {
            "multiple": 8
        },
    }

    for k, pack in multipack.packs.items():
        assert fakeexec(pack) == ["--batch_size", "12"]

    with apply_system(conf):
        for k, pack in multipack.packs.items():
            result = fakeexec(pack)
            assert result[0] == "--batch_size"
            assert int(result[1]) >= 12

    for k, pack in multipack.packs.items():
        assert fakeexec(pack) == ["--batch_size", "12"]


def _write_scaling(tmp_path, observations, name="bench"):
    path = tmp_path / "scaling_profile.yaml"
    path.write_text(yaml.safe_dump({name: {"observations": observations}}))
    return path


def _obs(batch_size, memory_mib, torchmem_mib=None, perf=100.0):
    row = {
        "batch_size": batch_size,
        "cpu": 8,
        "memory": f"{memory_mib} MiB",
        "perf": perf,
        "time": 0,
    }
    if torchmem_mib is not None:
        row["torchmem"] = f"{torchmem_mib} MiB"
    return row


class TestAutoSizeFixedTorchmem:
    """fixed = memory−torchmem; torchmem ≈ α·BS + β; fill NVML capacity."""

    def test_predicts_from_fixed_plus_torchmem(self, tmp_path):
        # fixed=2000 MiB, torchmem=100 MiB * BS  →  B* = (C - 2000) / 100
        observations = [
            _obs(16, 3600, 1600),
            _obs(32, 5200, 3200),
            _obs(64, 8400, 6400),
        ]
        path = _write_scaling(tmp_path, observations)
        sizer = Sizer(
            SizerOptions(batch_size=None, auto=True, multiple=None),
            path,
        )
        # C = 10000 MiB → B* = 80
        assert sizer.size("bench", "10000MiB") == 80

    def test_applies_multiple(self, tmp_path):
        observations = [
            _obs(16, 3600, 1600),
            _obs(32, 5200, 3200),
            _obs(64, 8400, 6400),
        ]
        path = _write_scaling(tmp_path, observations)
        sizer = Sizer(
            SizerOptions(batch_size=None, auto=True, multiple=32),
            path,
        )
        # 80 → floored to multiple of 32 → 64
        assert sizer.size("bench", "10000MiB") == 64

    def test_fallback_without_torchmem(self, tmp_path):
        # Legacy: batch_size ≈ a·memory + b using NVML only (MiB throughout)
        observations = [
            _obs(64, 12000),
            _obs(128, 24000),
            _obs(256, 48000),
        ]
        path = _write_scaling(tmp_path, observations)
        sizer = Sizer(
            SizerOptions(batch_size=None, auto=True, multiple=None),
            path,
        )
        assert sizer.size("bench", "48000MiB") == 256

    def test_fallback_when_torchmem_slope_non_positive(self, tmp_path):
        observations = [
            _obs(16, 5000, 4000, perf=50),
            _obs(32, 4500, 3000, perf=40),
            _obs(64, 4000, 2000, perf=30),
        ]
        path = _write_scaling(tmp_path, observations)
        sizer = Sizer(
            SizerOptions(batch_size=None, auto=True, multiple=None),
            path,
        )
        # Falls back to legacy fit on observation_memory (torchmem preferred).
        assert sizer.size("bench", "3500MiB") >= 1

    def test_optimized_prefers_nvml_memory(self, tmp_path):
        # torchmem fits capacity but NVML does not for the faster row
        observations = [
            _obs(128, 9000, 2000, perf=200),  # nvml too big
            _obs(64, 5000, 1500, perf=100),   # nvml fits
        ]
        path = _write_scaling(tmp_path, observations)
        sizer = Sizer(
            SizerOptions(batch_size=None, auto=False, optimized=True),
            path,
        )
        assert sizer.size("bench", "6000MiB") == 64


def _fake_pack(name, run_name, gid):
    from types import SimpleNamespace

    return SimpleNamespace(
        config={
            "name": name,
            "run_name": run_name,
            "tag": [name, f"D{gid}"],
            "devices": [gid],
        },
        dirs=SimpleNamespace(),
    )


def test_scaler_same_batch_size_for_every_pack(tmp_path, monkeypatch):
    """The packs of a benchmark resolve their argv one by one: a scaling file (or option)
    changing in between must not give them different batch sizes (LynxSizing bert-fp16 ran
    D0 at 88 and D1..D7 at the default 32, recorded as a single observation of batch 39)"""
    from milabench.sizer import resolve_argv
    from milabench.system import apply_system, system_global

    profile = _write_scaling(tmp_path, [_obs(16, 3600, 1600), _obs(32, 5200, 3200), _obs(64, 8400, 6400)])
    missing = tmp_path / "missing.yaml"
    monkeypatch.delenv("MILABENCH_SIZER_CONFIG", raising=False)
    system_global.set({"options": {}})

    conf = {"sizer.auto": 1, "sizer.multiple": 8, "sizer.capacity": "12000 MiB", "sizer.config": str(profile)}
    with apply_system(conf):
        sizes = []
        for gid in range(8):
            sizes.append(resolve_argv(_fake_pack("bench", "auto_pass.1", gid), ["auto_batch(32)"])[0])
            # what the environment did to D1..D7 in the sizing run: the profile disappears
            monkeypatch.setenv("MILABENCH_SIZER_CONFIG", str(missing))

        assert sizes[0] != "32", "the first pack should be sized from the profile"
        assert len(set(sizes)) == 1, sizes

        # another run (multirun pass) is sized again
        other = resolve_argv(_fake_pack("bench", "auto_pass.2", 0), ["auto_batch(32)"])[0]
        assert other == "32"


def test_sizer_options_environment_wins_consistently(tmp_path, monkeypatch):
    """SizerOptions.instance() and option() agree (environment > system), and reading an option
    does not overwrite the system value for later readers"""
    from milabench.system import SizerOptions, apply_system, option, system_global

    system_global.set({"options": {}})
    monkeypatch.setenv("MILABENCH_SIZER_CONFIG", "/env/scaling.yaml")

    with apply_system({"sizer.config": "pass.yaml", "sizer.multiple": 32}):
        assert SizerOptions.instance().config == "/env/scaling.yaml"
        assert option("sizer.config", str) == "/env/scaling.yaml"
        assert system_global.get()["options"]["sizer"]["config"] == "pass.yaml"
        assert SizerOptions.instance().multiple == 32

    monkeypatch.delenv("MILABENCH_SIZER_CONFIG")
    with apply_system({"sizer.config": "pass.yaml"}):
        assert SizerOptions.instance().config == "pass.yaml"


@pytest.mark.parametrize(
    "arg,expected",
    [
        ("{milabench_data}/x", True),
        ("--config={milabench_code}/configs/a.yaml", True),
        ("{a.b}-{c[0]}-{d!r}-{e:>8}", True),
        ("batch_size=auto_batch(8)", True),
        ("{{literal}}", True),
        ('MILABENCH_CONFIG={"run_name": "x", "argv": "{milabench_code}"}', False),
        ("{}", False),
        ("{'a': 1}", False),
        ("{% if x %}", False),
        ("unbalanced}", False),
    ],
)
def test_looks_like_template(arg, expected):
    from milabench.sizer import looks_like_template

    assert looks_like_template(arg) is expected


def test_resolve_argv_leaves_json_untouched(monkeypatch):
    """MILABENCH_CONFIG is forwarded as an `env NAME=<json>` token: the resolver must pass it
    through as is, without logging "Couldn't resolve" with the whole config."""
    import milabench.sizer as sizer

    logged = []
    monkeypatch.setattr(sizer, "syslog", lambda *args, **kwargs: logged.append(args))

    pack = _fake_pack("bench", "run", 0)
    config = 'MILABENCH_CONFIG={"run_name": "run", "argv": "{milabench_data}/x"}'

    assert sizer.resolve_argv(pack, [config]) == [config]
    assert logged == []
