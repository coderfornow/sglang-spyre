"""TP>1 glue: card-free platform checks, plus the spyreccl probe on demand.

The probe needs N attached cards and the pinned RPM env; it runs only with
SPYRE_TP_PROBE_NPROC set (e.g. 2 or 4):

    source ~/spyre-libs/env.sh
    SPYRE_TP_PROBE_NPROC=4 pytest tests/test_tp_collectives.py
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sglang_available = importlib.util.find_spec("sglang") is not None
pytestmark = pytest.mark.skipif(
    not sglang_available, reason="sglang not importable in this environment"
)


def _args(**kw):
    base = dict(
        disable_cuda_graph=True, dtype="float16", attention_backend="spyre_paged",
        page_size=128, watchdog_timeout=3600, tp_size=1, pp_size=1, dp_size=1,
    )
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _sglang_first():
    # Importing the platform cold enters sglang/__init__ mid-way and cycles
    # through current_platform; import SGLang first, as a server does.
    import sglang.srt.utils.device  # noqa: F401


def _platform():
    from sglang_spyre_backend.platform import SpyreSRTPlatform

    return SpyreSRTPlatform.__new__(SpyreSRTPlatform)


@pytest.mark.parametrize("kw", [dict(pp_size=2), dict(dp_size=2), dict(tp_size=2, dtype="bfloat16")])
def test_rejects_unsupported_parallel_configs(kw):
    with pytest.raises(ValueError):
        _platform().apply_server_args_defaults(_args(**kw))


def test_reindex_device_id_sets_rank_env_and_restores(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    p = _platform()
    p._spyre_tp_size = 4
    with p.reindex_device_id(3) as dev:
        assert dev == 3
        assert (os.environ["RANK"], os.environ["LOCAL_RANK"]) == ("3", "3")
        assert os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "4"
    assert os.environ["RANK"] == "0" and os.environ["WORLD_SIZE"] == "1"
    assert "LOCAL_WORLD_SIZE" not in os.environ


def test_default_thread_bind_splits_cpus_when_ranks_exceed_numa_nodes(monkeypatch):
    from sglang_spyre_backend import platform as plat

    monkeypatch.delenv("SGLANG_CPU_OMP_THREADS_BIND", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1, 2, 3, 4, 5, 8, 9}, raising=False)
    monkeypatch.setattr(sys.modules["sglang.srt.utils.device"], "get_cpu_ids_by_node", lambda: [[0]])
    plat._default_thread_bind(4)
    assert os.environ["SGLANG_CPU_OMP_THREADS_BIND"] == "0-1|2-3|4-5|8-9"


def test_default_thread_bind_leaves_numa_binding_and_explicit_setting(monkeypatch):
    from sglang_spyre_backend import platform as plat

    monkeypatch.delenv("SGLANG_CPU_OMP_THREADS_BIND", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    device_utils = sys.modules["sglang.srt.utils.device"]
    monkeypatch.setattr(device_utils, "get_cpu_ids_by_node", lambda: [[0], [1]])
    plat._default_thread_bind(2)
    assert "SGLANG_CPU_OMP_THREADS_BIND" not in os.environ
    monkeypatch.setenv("SGLANG_CPU_OMP_THREADS_BIND", "0-3|4-7")
    monkeypatch.setattr(device_utils, "get_cpu_ids_by_node", lambda: [[0]])
    plat._default_thread_bind(2)
    assert os.environ["SGLANG_CPU_OMP_THREADS_BIND"] == "0-3|4-7"


@pytest.mark.skipif(not os.environ.get("SPYRE_TP_PROBE_NPROC"), reason="set SPYRE_TP_PROBE_NPROC")
def test_spyreccl_probe():
    nproc = os.environ["SPYRE_TP_PROBE_NPROC"]
    probe = Path(__file__).with_name("tp_collectives_probe.py")
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", nproc, str(probe)],
        capture_output=True, text=True, timeout=1200,
    )
    assert proc.returncode == 0 and "TP PROBE PASS" in proc.stdout, (
        proc.stdout[-4000:] + proc.stderr[-4000:]
    )
