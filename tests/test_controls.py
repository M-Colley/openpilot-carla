from types import SimpleNamespace

import carla
import pytest

from openpilot_carla.controls import HOLD, STEER_RATIO, Command, read_command


class Messages(dict):
    def __init__(self):
        super().__init__(
            selfdriveState=SimpleNamespace(active=True),
            carControl=SimpleNamespace(
                enabled=True,
                latActive=True,
                longActive=True,
                actuators=SimpleNamespace(steeringAngleDeg=30 * STEER_RATIO, accel=0.8),
            ),
        )
        self.logMonoTime = dict.fromkeys(self, 1_000_000_000)
        self.valid = dict.fromkeys(self, True)


def test_real_carla_bindings():
    assert carla.Client("127.0.0.1", 2000).get_client_version() == "1.0"
    messages = Messages()
    messages["carControl"].actuators.accel = 0.284
    cc = read_command(messages, 1.1).vehicle_control(60)
    assert isinstance(cc, carla.VehicleControl)
    assert (cc.steer, cc.throttle, cc.brake) == pytest.approx((-0.5, 0.2, 0.0))


@pytest.mark.parametrize(
    ("accel", "throttle", "brake"),
    [(8, 1, 0), (1.775, 0.5, 0), (0, 0, 0), (-2.1, 0, 0.2), (-12, 0, 1)],
)
def test_clamps_and_separates_pedals(accel, throttle, brake):
    messages = Messages()
    messages["carControl"].actuators.accel = accel
    messages["carControl"].actuators.steeringAngleDeg = -1000.0
    cc = read_command(messages, 1.1).vehicle_control(30)
    assert (cc.steer, cc.throttle, cc.brake) == pytest.approx((1, throttle, brake))


def test_custom_blueprint_keeps_original_simulator_pedal_scale():
    messages = Messages()
    assert read_command(messages, 1.1, "vehicle.other").throttle == 0.5
    messages["carControl"].actuators.accel = -2
    assert read_command(messages, 1.1, "vehicle.other").brake == 0.5


def test_independent_lateral_and_longitudinal_gates():
    messages = Messages()
    cc = messages["carControl"]
    cc.latActive = False
    cc.actuators.accel = 1.775
    assert read_command(messages, 1.1) == Command(throttle=0.5, engaged=True)
    cc.latActive, cc.longActive = True, False
    assert read_command(messages, 1.1) == Command(angle=30 * STEER_RATIO, engaged=True)


@pytest.mark.parametrize("name", ["selfdriveState", "carControl"])
def test_stale_future_invalid_and_inactive_signals_hold_vehicle(name):
    messages = Messages()
    for stamp in (0, 1_100_000_000):
        messages.logMonoTime[name] = stamp
        assert read_command(messages, 1) == HOLD
    messages.logMonoTime[name] = 1_000_000_000
    messages.valid[name] = False
    assert read_command(messages, 1) == HOLD
    messages.valid[name] = True
    setattr(messages[name], "active" if name == "selfdriveState" else "enabled", False)
    assert read_command(messages, 1) == HOLD


@pytest.mark.parametrize("field", ["accel", "steeringAngleDeg"])
def test_invalid_actuators(field):
    messages = Messages()
    setattr(messages["carControl"].actuators, field, float("nan"))
    assert read_command(messages, 1.1) == HOLD
