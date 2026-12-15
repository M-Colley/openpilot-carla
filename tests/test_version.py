import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from packaging.version import Version

from openpilot_carla import cli


def set_release(monkeypatch, release):
    module = SimpleNamespace(get_version=lambda: release)
    monkeypatch.setitem(sys.modules, "openpilot.common.version", module)


@pytest.mark.parametrize("release", ["1.0", "1.0.0", "1.0.1", "1.10", "2.0"])
def test_accepts_minimum_and_newer(monkeypatch, release):
    set_release(monkeypatch, release)
    assert cli.require_openpilot() == Version(release)


@pytest.mark.parametrize("release", ["0.11.2", "0.99.9", "1.0rc1"])
def test_rejects_older_releases_before_connecting(monkeypatch, release):
    set_release(monkeypatch, release)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("SIMULATION", "1")
    connect = Mock()
    monkeypatch.setattr(cli, "connect", connect)
    with pytest.raises(RuntimeError, match=r"requires openpilot 1\.0 or newer") as error:
        cli.run(cli.parse_args(["--test-drive"]))
    assert release in str(error.value)
    connect.assert_not_called()


def test_unknown_release_fails_with_setup_guidance(monkeypatch):
    set_release(monkeypatch, "unknown")
    with pytest.raises(RuntimeError, match=r"Activate a built openpilot 1\.0"):
        cli.require_openpilot()


def test_sensor_check_works_without_openpilot(monkeypatch):
    monkeypatch.setitem(sys.modules, "openpilot.common.version", None)
    monkeypatch.setattr(cli, "connect", MagicMock())
    probe = Mock()
    monkeypatch.setattr(cli, "check_sensors", probe)
    cli.run(cli.parse_args(["--check"]))
    probe.assert_called_once()
