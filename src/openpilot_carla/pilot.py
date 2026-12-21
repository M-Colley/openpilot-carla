"""openpilot IPC. Imported only for a drive in a built Linux checkout."""

import time

from opendbc.car.honda.values import CruiseButtons
from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.tools.sim.lib.common import H, SimulatorState, W, vec3
from openpilot.tools.sim.lib.simulated_car import SimulatedCar
from openpilot.tools.sim.lib.simulated_sensors import SimulatedSensors

from .camera import HEIGHT, WIDTH, to_nv12
from .controls import DEFAULT_VEHICLE, Command, fresh, read_command
from .session import Observation


class Pilot:
    def __init__(self, dual_camera: bool, auto_engage: bool, vehicle: str = DEFAULT_VEHICLE):
        if (W, H) != (WIDTH, HEIGHT):
            raise RuntimeError("Unsupported openpilot simulator resolution")
        self.layout = get_nv12_info(W, H)
        params = Params()
        params.put_bool("AlphaLongitudinalEnabled", True, block=True)
        # selfdrived selects its GPS subscription once, when simulated ignition starts.
        params.put_bool("UbloxAvailable", True, block=True)
        self.car = SimulatedCar()
        self.sensors = SimulatedSensors(dual_camera)
        self.model = messaging.sub_sock("modelV2", conflate=True, timeout=100)
        self.model_started = False
        self.state = SimulatorState()
        self.vehicle = vehicle
        self.auto_engage = auto_engage
        self.next_set = 0.0
        self.index = 0

    def send_images(self, obs: Observation):
        # Finish both conversions before stamping the pair in upstream Camerad.
        upscale = obs.road.width == W // 2
        road = to_nv12(obs.road, self.layout, upscale=upscale)
        wide = to_nv12(obs.wide, self.layout, upscale=upscale) if obs.wide is not None else None
        # modeld conflates unread frames. Give it time to finish the previous pair
        # while the independent CAN loop runs. Startup and stalled inference stay bounded.
        camera = self.sensors.camerad
        result = messaging.recv_one_or_none(self.model)
        if result is not None:
            self.model_started = True
        if self.model_started and (
            result is None or result.modelV2.frameId < camera.frame_road_id - 1
        ):
            messaging.recv_one(self.model)
        camera.cam_send_yuv_road(road)
        if wide is not None:
            camera.cam_send_yuv_wide_road(wide)

    def _send_imu(self, obs: Observation):
        for service, field, vector in (
            ("accelerometer", "acceleration", obs.acceleration),
            ("gyroscope", "gyroUncalibrated", obs.gyroscope),
        ):
            msg = messaging.new_message(service, valid=True)
            sensor = getattr(msg, service)
            sensor.timestamp = msg.logMonoTime
            sensor.init(field).v = list(vector)
            self.sensors.pm.send(service, msg)

    def _send_gps(self, obs: Observation):
        msg = messaging.new_message("gpsLocationExternal", valid=True)
        east, south, down = obs.velocity
        latitude, longitude, altitude = obs.gps
        msg.gpsLocationExternal = {
            "unixTimestampMillis": time.time_ns() // 1_000_000,
            "flags": 1,
            "hasFix": True,
            "horizontalAccuracy": 1.0,
            "verticalAccuracy": 1.0,
            "speedAccuracy": 0.1,
            "bearingAccuracyDeg": 0.1,
            "vNED": [-south, east, down],
            "bearingDeg": obs.bearing,
            "latitude": latitude,
            "longitude": longitude,
            "altitude": altitude,
            "speed": obs.speed,
            "source": "ublox",
        }
        self.sensors.pm.send("gpsLocationExternal", msg)

    def update(self, obs: Observation, key: str | None) -> Command:
        sm = self.car.sm
        sm.update(0)
        now = time.monotonic()
        command = read_command(sm, now, self.vehicle)
        self.state.velocity = vec3(*obs.velocity)
        self.state.steering_angle = obs.steering_angle
        self.state.is_engaged = command.engaged
        self.state.valid = True

        if key or sm["selfdriveState"].active:
            self.auto_engage = False
        if (
            self.auto_engage
            and fresh(sm, "selfdriveState", now)
            and sm["selfdriveState"].engageable
            and now >= self.next_set
        ):
            key = "2"
            self.next_set = now + 1.0

        self.state.cruise_button = {
            "1": CruiseButtons.RES_ACCEL,
            "2": CruiseButtons.DECEL_SET,
            "3": CruiseButtons.CANCEL,
        }.get(key, 0)
        self.car.update(self.state)
        self._send_imu(obs)
        if self.index % 5 == 0:
            self.sensors.send_fake_driver_monitoring()
        if self.index % 10 == 0:
            self._send_gps(obs)
        if self.index % 50 == 0:
            self.sensors.send_peripheral_state()
        self.index += 1
        return command
