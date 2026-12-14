"""Resource boundaries without creating system load."""

from types import SimpleNamespace

import pytest

from scripts import monitor_resources as monitor


G = monitor.GIB


def report(ram=4 * G, commit=80, free=8 * G):
    return monitor._report(SimpleNamespace(total=8 * G, available=ram), (commit * G, 100 * G), free)


def test_units_and_startup():
    line = report()
    assert "RAM NORMAL available=4.00 GiB total=8.00 GiB used=50.00%" in line
    assert "COMMIT NORMAL charge=80.00 GiB limit=100.00 GiB used=80.00%" in line
    assert "DISK NORMAL free=8.00 GiB" in line and line.endswith("=MET")
    for line in (report(ram=4 * G - 1), report(commit=81), report(free=8 * G - 1)):
        assert line.endswith("=NOT_MET")


@pytest.mark.parametrize("value,state", [(3 * G, "NORMAL"), (3 * G - 1, "WARNING"),
                                        (2 * G, "WARNING"), (2 * G - 1, "CRITICAL")])
def test_ram(value, state):
    assert "RAM " + state in report(ram=value)


@pytest.mark.parametrize("value,state", [(85, "NORMAL"), (86, "WARNING"), (95, "WARNING"), (96, "CRITICAL")])
def test_commit(value, state):
    assert "COMMIT " + state in report(commit=value)


def test_disk():
    assert "DISK WARNING" in report(free=8 * G - 1)
    assert "DISK WARNING" in report(free=256 * 1024**2)
    assert "DISK CRITICAL" in report(free=256 * 1024**2 - 1)


def test_unknown(monkeypatch, capsys):
    def unavailable(*args):
        raise OSError("unavailable")

    monkeypatch.setattr(monitor.psutil, "virtual_memory", unavailable)
    monkeypatch.setattr(monitor, "_commit", lambda: (0, 0))
    monkeypatch.setattr(monitor.shutil, "disk_usage", unavailable)
    assert monitor.main(["--once"]) == 0
    line = capsys.readouterr().out
    assert line.count("UNKNOWN") == 4 and "NORMAL" not in line and "GiB" not in line


@pytest.mark.parametrize("args", [["--interval", n] for n in ("0", "-1", "nan", "inf", "abc")]
                         + [["--path", __file__], ["--count", "0"]])
def test_arguments(args):
    with pytest.raises(SystemExit) as error:
        monitor.main(args)
    assert error.value.code == 2


def test_observe_only(monkeypatch, capsys):
    def interrupt(seconds):
        assert seconds == 5
        raise KeyboardInterrupt

    monkeypatch.setattr(monitor.time, "sleep", interrupt)
    monkeypatch.setattr(monitor.psutil, "Process", lambda *a: pytest.fail("Unexpected process access"))
    assert monitor.main([]) == 130
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1 and "stopped" in captured.err
