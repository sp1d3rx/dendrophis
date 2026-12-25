"""Short CLI flags must map to the same destinations as their long forms."""

import pytest

from dendrophis.cli import build_parser

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_cli,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_ui,
]


@pytest.mark.parametrize(
    ("short_form", "long_form", "expected_dest"),
    [
        (["-c", "cfg.yaml"], ["--config", "cfg.yaml"], "config"),
        (["-m", "model-x"], ["--model", "model-x"], "model"),
        (["-s", "abc123"], ["--session", "abc123"], "session"),
        (["-f", "myfork"], ["--fork", "myfork"], "fork"),
        (["-l"], ["--list-sessions"], "list_sessions"),
        (["-F"], ["--list-forks"], "list_forks"),
        (["-C", "model-x"], ["--calibrate", "model-x"], "calibrate"),
        (["-M"], ["--list-models"], "list_models"),
        (["-I", "model-x"], ["--model-info", "model-x"], "model_info"),
        (["-K", "model-x"], ["--model-config", "model-x"], "model_config"),
        (["-d"], ["--debug"], "debug"),
        (["-L"], ["--log"], "log"),
        (["-a"], ["--ansi"], "ansi"),
        (["-t"], ["--tui"], "tui"),
        (["-w"], ["--web"], "web"),
    ],
)
def test_short_flag_matches_long_flag(short_form, long_form, expected_dest):
    parser = build_parser()
    short_args = parser.parse_args(short_form)
    long_args = parser.parse_args(long_form)
    assert getattr(short_args, expected_dest) == getattr(long_args, expected_dest)


def test_version_short_flag():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["-v"])


def test_setup_exception_log_tolerates_unwritable_home(tmp_path, monkeypatch):
    """_setup_exception_log must not crash CLI startup when HOME is read-only."""
    from dendrophis import cli as cli_module

    blocker_file = tmp_path / "blocker"
    blocker_file.write_text("not a dir", encoding="utf-8")
    monkeypatch.setattr(cli_module.Path, "home", classmethod(lambda cls: blocker_file))

    cli_module._setup_exception_log()


def test_sorted_session_files_skips_temp_files(tmp_path):
    """_sorted_session_files must ignore .tmp files and only return .json / .json.xz archives."""
    from dendrophis.cli import _sorted_session_files

    valid_xz = tmp_path / "session-aaa.json.xz"
    valid_json = tmp_path / "session-bbb.json"
    temp_file = tmp_path / "session-ccc.json.xz.tmp"
    valid_xz.write_text("", encoding="utf-8")
    valid_json.write_text("", encoding="utf-8")
    temp_file.write_text("", encoding="utf-8")

    found_names = {entry.name for entry in _sorted_session_files(tmp_path)}
    assert found_names == {"session-aaa.json.xz", "session-bbb.json"}


def test_main_tolerates_none_session_on_exit(tmp_path, monkeypatch):
    """main() must not crash with AttributeError if app._session is None after app.run()."""
    import sys

    from dendrophis import cli as cli_module
    from dendrophis.ui import ansi as ansi_module

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "llm:\n  model: test-model\n  api_key: test\n  base_url: http://127.0.0.1:9/v1\n",
        encoding="utf-8",
    )

    class _NoSessionAnsiApp:
        def __init__(self, **_kwargs):
            self._session = None

        def run(self):
            return None

    monkeypatch.setattr(ansi_module, "AnsiApp", _NoSessionAnsiApp)
    monkeypatch.setattr(cli_module, "_setup_exception_log", lambda: None)
    monkeypatch.setattr(sys, "argv", ["dendrophis", "--ansi", "-c", str(config_file)])

    with pytest.raises(SystemExit) as exit_info:
        cli_module.main()
    assert exit_info.value.code == 0
