"""benchmate.benchserve.kinds (client pass kinds), named requirement sets, the homelab report's flavor."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from benchmate.benchserve import kinds
from milabench.dependencies.requirements import requirements_toml, requirements_tomls

ROOT = Path(__file__).resolve().parents[1]


def test_kind_from_spec_key():
    assert kinds.kind_of({"name": "c8", "argv": {"--max-concurrency": 8}}, {}) is None
    assert kinds.kind_of({"name": "gsm8k", "eval": {"tasks": ["gsm8k"]}}, {}).key == "eval"
    assert kinds.kind_of({"docparse": {"mode": "speed"}}, {"client": {"kind": "speech"}}).key == "docparse"


def test_kind_from_config():
    config = {"client": {"kind": "speech"}, "variants": {"xpu": {"client": {"kind": "images"}}}}
    assert kinds.kind_of({}, config).key == "speech"
    assert kinds.kind_of({}, {**config, "system": {"arch": "xpu"}}).key == "images"
    with pytest.raises(SystemExit):
        kinds.kind_of({}, {"client": {"kind": "nope"}})


def test_score_passes():
    assert kinds.is_score_pass({"eval": {}}, {})
    assert kinds.is_score_pass({"docparse": {}}, {})  # quality is the default mode
    assert not kinds.is_score_pass({"docparse": {"mode": "speed"}}, {})
    assert kinds.is_score_pass({"decision": {}}, {})
    assert not kinds.is_score_pass({"load": {}}, {})
    assert not kinds.is_score_pass({}, {"client": {"kind": "images"}})
    assert not kinds.is_score_pass({"argv": {}}, {})


def test_every_kind_module_exists():
    for kind in kinds.KINDS.values():
        spec = importlib.util.find_spec(kind.module)
        assert spec is not None, kind.module


def test_prepare_context_model():
    ctx = kinds.PrepareContext(server_argv=["--port", "8000", "org/model", "--tp", "2"])
    assert ctx.model == "org/model"
    ctx = kinds.PrepareContext(server_argv=[], client_argv=["--model", "m"])
    assert ctx.model == "m"


def test_named_requirement_sets(tmp_path):
    for name in ("requirements.toml", "requirements.omni.toml", "requirements.decision.toml", "requirements.in"):
        (tmp_path / name).write_text("")
    assert requirements_toml(tmp_path) == tmp_path / "requirements.toml"
    assert requirements_toml(tmp_path, "omni") == tmp_path / "requirements.omni.toml"
    assert [p.name for p in requirements_tomls(tmp_path)] == [
        "requirements.toml", "requirements.decision.toml", "requirements.omni.toml"]


@pytest.fixture
def report():
    sys.path.insert(0, str(ROOT / "scripts" / "homelab"))
    try:
        spec = importlib.util.spec_from_file_location("homelab_report", ROOT / "scripts" / "homelab" / "report.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.path.remove(str(ROOT / "scripts" / "homelab"))


@pytest.mark.parametrize("cfg,expected", [
    ({"definition": "/x/benchmarks/comfyui", "argv": {"--edits": True}}, "comfyui_edit"),
    ({"definition": "/x/benchmarks/comfyui"}, "comfyui"),
    ({"definition": "/x/benchmarks/vllm"}, "vllm"),
    ({"definition": "/x/benchmarks/serving", "client": {"kind": "images"}}, "omni"),
    ({"definition": "/x/benchmarks/serving", "client": {"kind": "images", "argv": {"--task": "edit"}}}, "omni_edit"),
    ({"definition": "/x/benchmarks/serving", "client": {"kind": "speech"}}, "tts"),
    ({"definition": "/x/benchmarks/serving", "requirements": "decision"}, "decision"),
    ({"definition": "/x/benchmarks/serving", "client": {"passes": [{"docparse": {}}]}}, "docparse"),
    ({"definition": "/x/benchmarks/serving", "client": {"argv": {"--backend": "vllm-rerank"}}}, "retrieval"),
    ({"definition": "/x/benchmarks/serving", "client": {"passes": [{"vqa": {}}]}}, "vlm"),
    ({"definition": "/x/benchmarks/serving", "client": {"passes": [{"name": "c8"}]}}, "serving"),
])
def test_report_flavor(report, cfg, expected):
    assert report.flavor(cfg) == expected
