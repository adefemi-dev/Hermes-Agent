import io
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tui_gateway.compute_host import ComputeHost, _default_workers
from tui_gateway.host_supervisor import (
    MUTATOR_ROUTE_TABLE,
    HostSupervisor,
    append_log_record,
)


def _json_lines(out: io.StringIO) -> list[dict]:
    frames = []
    for line in out.getvalue().splitlines():
        if line.strip():
            frames.append(json.loads(line))
    return frames


def _wait_for_frame(out: io.StringIO, predicate, timeout: float = 2.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for frame in _json_lines(out):
            if predicate(frame):
                return frame
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for frame; saw={_json_lines(out)}")


def test_compute_host_workers_inherit_tui_pool_env_or_8(monkeypatch):
    monkeypatch.delenv("HERMES_TUI_RPC_POOL_WORKERS", raising=False)
    monkeypatch.delenv("HERMES_COMPUTE_HOST_WORKERS", raising=False)
    assert _default_workers() == 8

    monkeypatch.setenv("HERMES_TUI_RPC_POOL_WORKERS", "11")
    assert _default_workers() == 11

    # Dead-RC tombstone: malformed env falls back to 8, not the old except-branch 4.
    monkeypatch.setenv("HERMES_TUI_RPC_POOL_WORKERS", "not-an-int")
    assert _default_workers() == 8


def test_mutator_route_table_matches_prd_inventory():
    assert MUTATOR_ROUTE_TABLE == {
        "prompt.submit": "turn-path",
        "session.interrupt": "turn-path",
        "reload.mcp": "run-concurrent",
        "session.save": "run-concurrent",
        "session.compress": "idle-gated",
        "prompt.submit.truncate": "idle-gated",
        "slash.model": "idle-gated",
        "slash.personality": "idle-gated",
        "slash.prompt": "idle-gated",
        "slash.compress": "idle-gated",
        "session.reset": "idle-gated",
        "session.history.reload": "idle-gated",
        "slash.retry": "idle-gated",
    }


def test_append_log_record_single_write_lines(tmp_path):
    path = tmp_path / "agent.log"

    def writer(i: int) -> None:
        append_log_record(path, f"line-{i:03d}-" + ("x" * 2000))

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(32)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 32
    assert sorted(line.split("-", 2)[1] for line in lines) == [f"{i:03d}" for i in range(32)]
    assert all(line.endswith("x" * 2000) for line in lines)


def test_supervisor_pid_probe_never_sends_signal_zero(monkeypatch):
    from tui_gateway import host_supervisor

    checked: list[int] = []
    monkeypatch.setattr(
        "gateway.status._pid_exists",
        lambda pid: checked.append(int(pid)) or True,
    )
    monkeypatch.setattr(
        host_supervisor.os,
        "kill",
        lambda *_args: pytest.fail("liveness probe sent a signal"),
    )

    assert host_supervisor._pid_alive(4242) is True
    assert checked == [4242]


def test_compute_host_identity_uses_psutil_when_proc_is_unavailable(monkeypatch):
    from gateway import status as gateway_status
    from tui_gateway import host_supervisor

    class _Process:
        def __init__(self, pid: int) -> None:
            assert pid == 4242

        def cmdline(self) -> list[str]:
            return [r"C:\Python\python.exe", "-m", "tui_gateway.compute_host"]

    monkeypatch.setattr(
        Path, "read_bytes", lambda *_args: (_ for _ in ()).throw(FileNotFoundError())
    )
    monkeypatch.setattr(gateway_status, "_IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=_Process))
    monkeypatch.setattr(
        host_supervisor.subprocess,
        "check_output",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(FileNotFoundError()),
    )

    assert host_supervisor.is_compute_host_identity(4242) is True


def test_supervisor_pid_termination_uses_cross_platform_helper(tmp_path, monkeypatch):
    from gateway import status as gateway_status
    from tui_gateway import host_supervisor

    calls: list[tuple[int, bool]] = []

    def _terminate_pid(pid: int, *, force: bool = False) -> None:
        calls.append((pid, force))

    monkeypatch.setattr(gateway_status, "terminate_pid", _terminate_pid)
    monkeypatch.setattr(
        host_supervisor.os,
        "kill",
        lambda *_args: pytest.fail("supervisor bypassed cross-platform termination"),
    )
    supervisor = HostSupervisor(
        registry_path=tmp_path / "dashboard-compute-host.json",
        argv=[sys.executable, "-c", ""],
        autostart=False,
    )

    supervisor._terminate_pid(4242, timeout=0)

    assert calls == [(4242, False), (4242, True)]


def test_supervisor_startup_reconcile_pid_reuse_guard(tmp_path, monkeypatch):
    from tui_gateway import host_supervisor

    registry = tmp_path / "dashboard-compute-host.json"
    registry.write_text(json.dumps({"host_pid": os.getpid(), "boot_id": "stale"}), encoding="utf-8")

    killed: list[int] = []
    supervisor = HostSupervisor(registry_path=registry, argv=[sys.executable, "-c", ""], autostart=False)
    monkeypatch.setattr(host_supervisor, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(supervisor, "_pid_matches_compute_host", lambda _pid: False)
    monkeypatch.setattr(supervisor, "_terminate_pid", lambda pid, **_kw: killed.append(pid))

    result = supervisor.reconcile_startup_orphan()

    assert result == "pid-reuse-ignored"
    assert killed == []
    assert not registry.exists()


def _make_compress_host_session(events: list) -> dict:
    class _Agent:
        model = "host-model"
        provider = "host-provider"
        tools = []
        _cached_system_prompt = ""
        session_input_tokens = 1
        session_output_tokens = 1
        session_prompt_tokens = 1
        session_completion_tokens = 1
        session_total_tokens = 2
        session_api_calls = 1
        session_id = "rotated-id"

    agent = _Agent()
    agent.context_compressor = type("ContextEngineStub", (), {})()
    agent.context_compressor.on_session_start = (
        lambda *_args, **_kwargs: events.append("notify")
    )
    return {
        "agent": agent,
        "session_key": "before-key",
        "history": [
            {"role": "user", "content": "before"},
            {"role": "assistant", "content": "before"},
        ],
        "history_lock": threading.Lock(),
        "history_version": 2,
        "running": False,
        "manual_compression_lock": threading.Lock(),
    }


