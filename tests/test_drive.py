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
        ["--lead-vehicle", "--check"],
        ["--lead-vehicle", "--tm-port", "2001"],
        ["--lead-vehicle", "--tm-port", "65536"],
    ],
)
def test_invalid_options(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_sensor_probe_detects_blank_camera():
    step = Mock(
        return_value=SimpleNamespace(
            frame=3, road=SimpleNamespace(raw_data=bytes([0, 0, 0, 255]) * 4), wide=None
        )
    )
    with pytest.raises(RuntimeError, match="Black camera"):
        check_sensors(SimpleNamespace(step=step, resolution=(2, 2)), 1)
    step.assert_called_once_with(HOLD)


def test_stalled_publisher_applies_hold():
    link = Link(Mock())
    link.output = time.monotonic() - 1.0, Command(throttle=1.0, engaged=True)
    assert link.command() == HOLD


def test_stale_motion_pauses_publishing_and_preserves_pending_cancel():
    pilot = Mock()
    link = Link(Mock())
    link.latest = time.monotonic() - 1.0, Mock()
    link.keys.put("3")
    link.stopped.wait = lambda delay: link.stopped.set()
    link.publish(pilot)
    pilot.update.assert_not_called()
    assert link.keys.get_nowait() == "3"
    assert link.command() == HOLD


@pytest.mark.parametrize(
    ("active", "speed", "throttle", "passes"),
    [
        (True, 2.0, 0.5, True),
        (False, 2.0, 0.5, False),
        (True, 0.0, 0.5, False),
        (True, 2.0, 0.0, False),
    ],
)
def test_drive_requires_consecutive_active_motion(active, speed, throttle, passes, monkeypatch):
    monkeypatch.setattr("openpilot_carla.drive.STEP", 0.002)
    obs = SimpleNamespace(speed=speed, frame=1)
    session = Mock()
    session.step.return_value = obs
    pilot = Mock()
    pilot.update.return_value = Command(engaged=active, throttle=throttle)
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
