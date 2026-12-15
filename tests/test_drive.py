import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openpilot_carla.cli import check_sensors, parse_args
from openpilot_carla.controls import HOLD, Command
from openpilot_carla.drive import Link, drive


@pytest.mark.parametrize(
    "args",
    [
        ["--port", "0"],
        ["--frames", "0"],
        ["--timeout", "nan"],
        ["--spawn-point", "-1"],
        ["--check", "--auto-engage"],
        ["--test-drive", "--frames", "19"],
    ],
)
def test_invalid_options(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_sensor_probe_detects_blank_camera(monkeypatch):
    monkeypatch.setattr("openpilot_carla.cli.WIDTH", 2)
    monkeypatch.setattr("openpilot_carla.cli.HEIGHT", 2)
    step = Mock(
        return_value=SimpleNamespace(
            frame=3, road=SimpleNamespace(raw_data=bytes([0, 0, 0, 255]) * 4), wide=None
        )
    )
    with pytest.raises(RuntimeError, match="Black camera"):
        check_sensors(SimpleNamespace(step=step), 1)
    step.assert_called_once_with(HOLD)


def test_stalled_publisher_applies_hold():
    link = Link(Mock())
    link.output = time.monotonic() - 1.0, Command(throttle=1.0, engaged=True)
    assert link.command() == HOLD


@pytest.mark.parametrize(
    ("active", "speed", "passes"),
    [
        (True, 2.0, True),
        (False, 2.0, False),
        (True, 0.0, False),
    ],
)
def test_drive_requires_consecutive_active_motion(active, speed, passes, monkeypatch):
    monkeypatch.setattr("openpilot_carla.drive.STEP", 0.002)
    obs = SimpleNamespace(speed=speed, frame=1)
    session = Mock()
    session.step.return_value = obs
    pilot = Mock()
    pilot.update.return_value = Command(engaged=active)
    if passes:
        drive(session, pilot, obs, 50, True)
        assert 20 <= session.step.call_count <= 50
    else:
        with pytest.raises(RuntimeError, match="Drive check failed"):
            drive(session, pilot, obs, 25, True)
    assert pilot.send_images.call_count == session.step.call_count


def test_propagates_background_errors():
    pilot = Mock()
    pilot.update.side_effect = RuntimeError("CAN failed")
    with pytest.raises(RuntimeError, match="CAN failed"):
        drive(Mock(), pilot, Mock(), 2, False)
