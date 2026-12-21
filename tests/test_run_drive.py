"""Check simulator readiness and ownership without starting Unreal Engine."""

import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_drive.py"
    return SimpleNamespace(**runpy.run_path(str(path)))


@pytest.fixture
def client():
    client = Mock()
    world = client.get_world.return_value
    world.get_map.return_value.name = "Carla/Maps/Town10HD_Opt"
    world.get_settings.return_value = SimpleNamespace(
        synchronous_mode=False, fixed_delta_seconds=None
    )
    world.get_actors.return_value = [SimpleNamespace(type_id="traffic.traffic_light")]
    return client


def test_server_startup_retries_rpc_failure(runner, client, monkeypatch):
    client.get_world.side_effect = [RuntimeError("starting"), client.get_world.return_value]
    monkeypatch.setattr(runner.time, "sleep", Mock())
    runner.wait_for_world(client, 10)
    assert client.get_world.call_count == 2


def test_server_startup_timeout(runner, client):
    client.get_world.side_effect = RuntimeError("server unavailable")
    with pytest.raises(RuntimeError, match="server unavailable"):
        runner.wait_for_world(client, 0)


@pytest.mark.parametrize("state", ["map", "synchronous", "fixed", "vehicle.test", "sensor.test"])
def test_rejects_wrong_world_or_remaining_actors(runner, client, state):
    world = client.get_world.return_value
    if state == "map":
        world.get_map.return_value.name = "Carla/Maps/Town01"
    elif state == "synchronous":
        world.get_settings.return_value.synchronous_mode = True
    elif state == "fixed":
        world.get_settings.return_value.fixed_delta_seconds = 0.05
    else:
        world.get_actors.return_value.append(SimpleNamespace(type_id=state))
    with pytest.raises(RuntimeError, match="Expected"):
        runner.wait_for_world(client, 0)
    world.apply_settings.assert_not_called()


@pytest.fixture
def manager_process(runner, monkeypatch):
    process = MagicMock()
    process.poll.return_value = None
    process.__enter__.return_value = process
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    return process


def test_waits_for_manager_and_stops_it_on_drive_error(runner, manager_process):
    messaging = Mock()
    messaging.recv_one.side_effect = [None, object()]
    with pytest.raises(RuntimeError, match="drive failed"), runner.manager(messaging):
        assert messaging.recv_one.call_count == 2
        raise RuntimeError("drive failed")
    manager_process.terminate.assert_called_once()


def test_manager_startup_failure(runner, manager_process):
    messaging = Mock()
    messaging.recv_one.return_value = None
    manager_process.poll.return_value = manager_process.returncode = 9
    with pytest.raises(RuntimeError, match="status 9"), runner.manager(messaging):
        pytest.fail("Started a drive after the manager exited")
    manager_process.terminate.assert_not_called()


def test_manager_exit_during_drive_fails_even_with_zero_status(runner, manager_process):
    with pytest.raises(RuntimeError, match="during the drive"), runner.manager(Mock()):
        manager_process.poll.return_value = manager_process.returncode = 0
    manager_process.terminate.assert_not_called()


def test_manager_timeout(runner, manager_process, monkeypatch):
    messaging = Mock()
    messaging.recv_one.return_value = None
    monkeypatch.setattr(runner.time, "monotonic", Mock(side_effect=[0, 61]))
    with pytest.raises(TimeoutError, match="managerState"), runner.manager(messaging):
        pytest.fail("Started a drive without a manager state")
    manager_process.terminate.assert_called_once()


def test_unresponsive_manager_cannot_block_cleanup(runner, manager_process):
    manager_process.wait.side_effect = subprocess.TimeoutExpired("manager", 45)
    with pytest.raises(TimeoutError, match="failed to stop"), runner.manager(Mock()):
        pass
    manager_process.kill.assert_called_once()
