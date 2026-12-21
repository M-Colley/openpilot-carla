"""Exercise native openpilot publishers and subscribers in an isolated Linux process."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from msgq.visionipc import VisionIpcClient
from opendbc.car.honda.values import CruiseButtons
from openpilot.cereal import messaging
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params

from openpilot_carla.camera import HEIGHT, WIDTH
from openpilot_carla.cli import MIN_OPENPILOT, require_openpilot
from openpilot_carla.controls import HOLD
from openpilot_carla.pilot import Pilot
from openpilot_carla.session import Observation


def image(pixel, divisor=1):
    w, h = WIDTH // divisor, HEIGHT // divisor
    return SimpleNamespace(width=w, height=h, raw_data=bytes(pixel) * (w * h))


def main():
    assert require_openpilot() == MIN_OPENPILOT, "CI must exercise the minimum openpilot release"
    controls = messaging.PubMaster(["carControl", "selfdriveState", "modelV2"])
    params = Params()
    params.put_bool("UbloxAvailable", False, block=True)
    pilot = Pilot(dual_camera=True, auto_engage=True)
    gps_service = get_gps_location_service(params)
    signals = messaging.SubMaster(
        [
            "can",
            "pandaStates",
            "accelerometer",
            "gyroscope",
            gps_service,
            "driverMonitoringState",
            "peripheralState",
            "narrowRoadCameraState",
            "wideRoadCameraState",
        ]
    )
    road = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, False)
    wide = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, False)
    assert road.connect(True) and wide.connect(True)
    obs = Observation(
        42,
        (3.0, -4.0, 0.0),
        -5.0,
        (9.81, 0.0, 0.0),
        (-0.25, 0.0, 0.0),
        37.0,
        (48.0, 2.0, 50.0),
        image((0, 0, 255, 255)),
        image((255, 0, 0, 255)),
    )

    ready = messaging.new_message("selfdriveState", valid=True)
    ready.selfdriveState.engageable = True
    controls.send("selfdriveState", ready)
    assert pilot.update(obs, None) == HOLD
    assert pilot.state.cruise_button == CruiseButtons.DECEL_SET
    pilot.send_images(obs)
    assert road.recv(timeout_ms=1000).data[0] == 82
    assert wide.recv(timeout_ms=1000).data[0] == 41
    assert road.frame_id == wide.frame_id == 0
    signals.update(1000)
    assert all(signals.seen.values()), signals.seen
    assert len(signals["can"]) > 10
    assert signals["pandaStates"][0].ignitionLine
    assert signals["accelerometer"].acceleration.v[0] > 9.8
    assert signals["gyroscope"].gyroUncalibrated.v[0] == -0.25
    assert list(signals[gps_service].vNED) == [4, 3, 0]
    assert signals[gps_service].speed == 5.0

    half = replace(obs, frame=43, road=image((0, 255, 0, 255), 2), wide=image((0, 0, 0, 255), 2))
    result = messaging.new_message("modelV2", valid=True)
    result.modelV2.frameId = road.frame_id
    controls.send("modelV2", result)
    with patch.object(messaging, "recv_one", wraps=messaging.recv_one) as wait:
        pilot.send_images(half)
        wait.assert_not_called()
    assert road.recv(timeout_ms=1000).data[0] == 145
    assert wide.recv(timeout_ms=1000).data[0] == 16
    assert road.frame_id == wide.frame_id == 1
    assert (road.width, road.height) == (WIDTH, HEIGHT)

    # A stalled model cannot block later camera frames indefinitely.
    with patch.object(messaging, "recv_one", wraps=messaging.recv_one) as wait:
        pilot.send_images(half)
        wait.assert_called_once_with(pilot.model)
    assert road.recv(timeout_ms=1000) is not None and wide.recv(timeout_ms=1000) is not None
    assert road.frame_id == wide.frame_id == 2

    active = messaging.new_message("selfdriveState", valid=True)
    active.selfdriveState.active = True
    controls.send("selfdriveState", active)
    control = messaging.new_message("carControl", valid=True)
    cc = control.carControl
    cc.enabled = cc.latActive = cc.longActive = True
    cc.actuators.steeringAngleDeg = 30.0
    cc.actuators.accel = 1.775
    controls.send("carControl", control)
    command = pilot.update(obs, None)
    assert pilot.state.cruise_button == 0
    assert command.engaged
    vehicle = command.vehicle_control(40.0)
    assert vehicle.steer < 0 and abs(vehicle.throttle - 0.5) < 1e-6 and vehicle.brake == 0
    pilot.update(obs, "3")
    assert pilot.state.cruise_button == CruiseButtons.CANCEL
    print("Passed CAN, IMU, GPS, native and upscaled dual VisionIPC, cruise and actuator checks.")


if __name__ == "__main__":
    main()
