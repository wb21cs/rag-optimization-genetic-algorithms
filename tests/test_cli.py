from __future__ import annotations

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


@pytest.mark.parametrize(("command", "prog"), COMMANDS)
def test_command_exits_non_zero_as_not_implemented(command, prog, capsys) -> None:
    assert command.main([]) == 2
    assert f"{prog}: not implemented" in capsys.readouterr().err
