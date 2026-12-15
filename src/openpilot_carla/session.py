"""Own a CARLA synchronous session and collect one coherent observation per tick."""

import math
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from queue import Empty, Full, Queue

import carla

from .camera import HEIGHT, NARROW_FOV, WIDE_FOV, WIDTH
from .controls import STEER_RATIO, Command

STEP = 0.05


@dataclass(frozen=True, slots=True)
class Config:
    host: str = "127.0.0.1"
    port: int = 2000
    timeout: float = 10.0
    vehicle: str = "vehicle.tesla.model3"
    spawn_point: int | None = None
    dual_camera: bool = False


@dataclass(frozen=True, slots=True)
class Observation:
    frame: int
    velocity: tuple[float, float, float]
    steering_angle: float
    acceleration: tuple[float, float, float]
    gyroscope: tuple[float, float, float]
    bearing: float
    gps: tuple[float, float, float]
    road: carla.Image
    wide: carla.Image | None

    @property
    def speed(self) -> float:
        return math.hypot(*self.velocity)


class Stream:
    """Keep CARLA callback threads nonblocking, even during shutdown."""

    def __init__(self, name: str):
        self.name = name
        self.pending = Queue(maxsize=2)

    def push(self, sample):
        try:
            self.pending.put_nowait(sample)
        except Full:
            # Another client ticking this world will trigger the frame check below.
            pass

    def receive(self, frame: int, deadline: float):
        while True:
            try:
                sample = self.pending.get(timeout=max(0.0, deadline - time.monotonic()))
            except Empty as exc:
                raise TimeoutError(f"Missing {self.name} for CARLA frame {frame}") from exc
            if sample.frame == frame:
                return sample
            if sample.frame > frame:
                raise RuntimeError(
                    f"{self.name} skipped frame {frame} and delivered {sample.frame}. "
                    "Check for another client ticking this world."
                )


@dataclass
class Session:
    world: carla.World
    vehicle: carla.Vehicle
    streams: dict[str, Stream]
    wheel_lock: float
    timeout: float

    def step(self, command: Command) -> Observation:
        self.vehicle.apply_control(command.vehicle_control(self.wheel_lock))
        frame = self.world.tick(self.timeout)
        deadline = time.monotonic() + self.timeout
        data = {name: stream.receive(frame, deadline) for name, stream in self.streams.items()}
        for name in ("road", "wide"):
            if name in data and (data[name].width, data[name].height) != (WIDTH, HEIGHT):
                raise RuntimeError(f"Unexpected {name} resolution on frame {frame}")

        velocity = self.vehicle.get_velocity()
        fl = self.vehicle.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)
        fr = self.vehicle.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel)
        imu, gps = data["imu"], data["gps"]
        a, g = imu.accelerometer, imu.gyroscope
        # locationd decodes both raw vectors as (-z, -y, -x). Reflecting CARLA's
        # up axis changes the sign of a polar Z and of the two axial XY components.
        observation = Observation(
            frame,
            (velocity.x, velocity.y, -velocity.z),
            -0.5 * (fl + fr) * STEER_RATIO,
            (a.z, -a.y, -a.x),
            (-g.z, g.y, g.x),
            math.degrees(imu.compass) % 360.0,
            (gps.latitude, gps.longitude, gps.altitude),
            data["road"],
            data.get("wide"),
        )
        values = (
            observation.speed,
            observation.steering_angle,
            observation.bearing,
            *observation.gps,
            *observation.acceleration,
            *observation.gyroscope,
        )
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Nonfinite vehicle or sensor reading on frame {frame}")
        return observation


def _spawn(world, library, config):
    blueprint = library.find(config.vehicle)
    if not blueprint.id.startswith("vehicle."):
        raise ValueError("Expected a vehicle blueprint")
    blueprint.set_attribute("role_name", "hero")
    points = world.get_map().get_spawn_points()
    if config.spawn_point is not None:
        if not 0 <= config.spawn_point < len(points):
            raise ValueError(
                f"Spawn point {config.spawn_point} outside map with {len(points)} points"
            )
        points = [points[config.spawn_point]]
    for point in points:
        vehicle = world.try_spawn_actor(blueprint, point)
        if vehicle is not None:
            return vehicle
    raise RuntimeError("No free CARLA spawn point. Try a different --spawn-point.")


@contextmanager
def connect(config: Config) -> Iterator[Session]:
    client = carla.Client(config.host, config.port)
    client.set_timeout(config.timeout)
    local, remote = client.get_client_version(), client.get_server_version()
    if local != remote or local.split("-")[0] != "1.0":
        raise RuntimeError(
            f"Expected matching CARLA 1.0 builds, got client {local}, server {remote}"
        )

    world = client.get_world()
    original = world.get_settings()
    if original.synchronous_mode:
        raise RuntimeError("CARLA is already synchronous. Start a dedicated asynchronous server.")
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.no_rendering_mode = False
    settings.fixed_delta_seconds = STEP
    with ExitStack() as cleanup:
        cleanup.callback(world.apply_settings, original, config.timeout)
        world.apply_settings(settings, config.timeout)
        library = world.get_blueprint_library()
        vehicle = _spawn(world, library, config)
        cleanup.callback(vehicle.destroy)
        wheels = vehicle.get_physics_control().wheels
        if len(wheels) != 4 or not all(w.affected_by_steering for w in wheels[:2]):
            raise ValueError("Select a four-wheel vehicle with front steering")
        wheel_lock = min(w.max_steer_angle for w in wheels[:2])
        if not math.isfinite(wheel_lock) or wheel_lock <= 0:
            raise ValueError("Vehicle has no usable front wheel steering range")

        streams = {}
        sensors = [
            ("imu", "sensor.other.imu", None),
            ("gps", "sensor.other.gnss", None),
            ("road", "sensor.camera.rgb", NARROW_FOV),
        ]
        if config.dual_camera:
            sensors.append(("wide", "sensor.camera.rgb", WIDE_FOV))
        for name, kind, fov in sensors:
            bp = library.find(kind)
            bp.set_attribute("sensor_tick", "0.0")
            mount = carla.Transform()
            if fov is not None:
                bp.set_attribute("image_size_x", str(WIDTH))
                bp.set_attribute("image_size_y", str(HEIGHT))
                bp.set_attribute("fov", str(fov))
                mount = carla.Transform(carla.Location(x=0.8, z=1.22))
            sensor = world.spawn_actor(bp, mount, attach_to=vehicle)
            cleanup.callback(sensor.destroy)
            streams[name] = Stream(name)
            sensor.listen(streams[name].push)
            cleanup.callback(sensor.stop)

        yield Session(world, vehicle, streams, wheel_lock, config.timeout)
