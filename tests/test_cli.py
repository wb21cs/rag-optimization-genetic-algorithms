from __future__ import annotations

from pathlib import Path

import pytest

from ragopt.cli import eval as eval_cli
from ragopt.cli import index as index_cli

COMMANDS = [
    pytest.param(index_cli, "ragopt-index", id="index"),
    pytest.param(eval_cli, "ragopt-eval", id="eval"),
]


@pytest.mark.parametrize(("command", "prog"), COMMANDS)
def test_help_prints_usage_and_exits_zero(command, prog, capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        command.main(["--help"])

    assert exit_info.value.code == 0
    assert f"usage: {prog}" in capsys.readouterr().out


def test_index_reports_a_missing_corpus(tmp_path: Path, capsys) -> None:
    code = index_cli.main(
        [
            "--passages",
            str(tmp_path / "missing.jsonl"),
            "--out",
            str(tmp_path / "index"),
        ]
    )

    assert code == 2
    assert "corpus output missing" in capsys.readouterr().err


def test_eval_reports_a_missing_baseline_config(tmp_path: Path, capsys) -> None:
    code = eval_cli.main(["--config", str(tmp_path / "missing.toml")])

    assert code == 2
    assert "ragopt-eval:" in capsys.readouterr().err
