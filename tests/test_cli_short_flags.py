"""Short CLI flags must map to the same destinations as their long forms."""

import pytest

from dendrophis.cli import build_parser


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
