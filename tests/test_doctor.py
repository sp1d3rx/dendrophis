"""Tests for the dendrophis doctor CLI command."""

from __future__ import annotations

import pytest

from dendrophis.cli import _cmd_doctor, _print_doctor_results

pytestmark = [
        pytest.mark.subsystem_cli,
]


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self._status_code = status_code

    def raise_for_status(self):
        if self._status_code >= 400:
            raise RuntimeError(f"HTTP {self._status_code}")

    def json(self):
        return self._payload


@pytest.mark.tier2
def test_print_doctor_results_all_pass(capsys) -> None:
    results = [
        ("Config file", True, "~/.config/dendrophis/config.yaml"),
        ("LLM endpoint", True, "http://localhost:8000/v1 — model 'test' available"),
    ]
    _print_doctor_results(results)
    output = capsys.readouterr().out
    assert "All checks passed." in output
    assert "\u2713" in output


@pytest.mark.tier2
def test_print_doctor_results_with_failures(capsys) -> None:
    results = [
        ("Config file", True, "ok"),
        ("LLM endpoint", False, "connection refused"),
    ]
    _print_doctor_results(results)
    output = capsys.readouterr().out
    assert "1 check(s) failed." in output
    assert "\u2717" in output


@pytest.mark.tier1
def test_doctor_exits_on_bad_config(tmp_path, monkeypatch) -> None:
    """Doctor should exit(1) when config file is missing."""
    with pytest.raises(SystemExit) as exc_info:
        _cmd_doctor(config_path=str(tmp_path / "nonexistent.yaml"))
    assert exc_info.value.code == 1


@pytest.mark.tier1
def test_doctor_checks_run(tmp_path, monkeypatch) -> None:
    """Doctor runs all checks and exits 0 when everything passes."""
    import dendrophis.cli as cli_module

    # Create a minimal valid config
    config_file = tmp_path / "test.yaml"
    config_file.write_text(
        "llm:\n"
        "  base_url: http://localhost:9999/v1\n"
        "  api_key: test\n"
        "  model: test-model\n"
        "memory:\n"
        "  base_url: http://localhost:9999/v1\n"
        "  model: test-embed\n"
        f"memory_db: {tmp_path}/memory.db\n"
    )

    calls: list[str] = []

    def _fake_get(url, **kwargs):
        calls.append(url)
        return _FakeResponse({"data": [{"id": "test-model"}, {"id": "test-embed"}]})

    def _fake_post(url, **kwargs):
        calls.append(url)
        return _FakeResponse({"data": [{"embedding": [0.1, 0.2, 0.3]}]})

    monkeypatch.setattr("httpx.get", _fake_get)
    monkeypatch.setattr("httpx.post", _fake_post)

    with pytest.raises(SystemExit) as exc_info:
        _cmd_doctor(config_path=str(config_file))
    assert exc_info.value.code == 0
    assert len(calls) == 3  # LLM models probe + embeddings models probe + embeddings probe


@pytest.mark.tier2
def test_doctor_fails_when_embedding_probe_fails(tmp_path, monkeypatch) -> None:
    """A reachable /models list is not enough - a failing POST /embeddings must fail doctor."""
    config_file = tmp_path / "test.yaml"
    config_file.write_text(
        "llm:\n"
        "  base_url: http://localhost:9999/v1\n"
        "  api_key: test\n"
        "  model: test-model\n"
        "memory:\n"
        "  base_url: http://localhost:9999/v1\n"
        "  model: test-embed\n"
        f"memory_db: {tmp_path}/memory.db\n"
    )

    def _fake_get(url, **kwargs):
        return _FakeResponse({"data": [{"id": "test-model"}, {"id": "test-embed"}]})

    def _fake_post(url, **kwargs):
        raise ConnectionError("embedding endpoint down")

    monkeypatch.setattr("httpx.get", _fake_get)
    monkeypatch.setattr("httpx.post", _fake_post)

    with pytest.raises(SystemExit) as exc_info:
        _cmd_doctor(config_path=str(config_file))
    assert exc_info.value.code == 1
