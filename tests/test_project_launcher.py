"""Test public commands without starting servers or training models."""
import project
import pytest


@pytest.mark.parametrize('args, expected', [
    ([], ['navigation_study/navigation_demo.py', 'demo']),
    (['demo', '--port', '9000'], ['navigation_study/navigation_demo.py', 'demo', '--port', '9000']),
    (['compare'], ['navigation_study/navigation_demo.py', 'demo', '--port', '8773', '--default-preset', 'baselines']),
    (['navigation'], ['navigation_study/preference_demo.py', '--refinement']),
    (['navigation', '--check'], ['navigation_study/preference_demo.py', '--refinement', '--check']),
    (['demo-preferences'], ['navigation_study/preference_demo.py']),
])
def test_command_dispatch(monkeypatch, args, expected):
    monkeypatch.setattr(project.importlib.util, 'find_spec', lambda name: object())
    called = []
    monkeypatch.setattr(project, 'run', lambda command, extra=(): called.append([*command, *extra]) or 0)
    assert project.main(args) == 0
    assert called == [expected]


@pytest.mark.parametrize('failed_stage', [None, 0, 2])
def test_verify_exit_status(monkeypatch, failed_stage):
    monkeypatch.setattr(project.importlib.util, 'find_spec', lambda name: object())
    calls = []
    def run(command, extra=()):
        calls.append(command)
        return int(len(calls) - 1 == failed_stage)
    monkeypatch.setattr(project, 'run', run)
    assert project.main(['verify']) == int(failed_stage is not None)
    assert len(calls) == 4
    assert calls[0] == project.RESEARCH_COMMANDS['check-gym']
    assert calls[2] == [*project.COMMANDS['navigation'], '--check']
    assert calls[3] == project.RESEARCH_COMMANDS['verify-core-fast']


def test_dependency_error(monkeypatch, capsys):
    monkeypatch.setattr(project.importlib.util, 'find_spec', lambda name: None)
    assert project.main(['demo']) == 1
    assert 'pip install -r requirements-navigation.txt' in capsys.readouterr().err


def test_help_without_dependencies(monkeypatch, capsys):
    monkeypatch.setattr(project.importlib.util, 'find_spec', lambda name: None)
    assert project.main(['--help']) == 0
    output = capsys.readouterr().out
    assert all(command in output for command in ('demo', 'compare', 'navigation', 'verify'))
    assert 'demo-preferences' not in output
