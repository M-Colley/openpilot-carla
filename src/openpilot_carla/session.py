"""Own a CARLA synchronous session and collect one coherent observation per tick."""

import math
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from queue import Empty, Full, Queue

import carla

from .camera import HEIGHT, NARROW_FOV, WIDE_FOV, WIDTH
from .controls import DEFAULT_VEHICLE, HOLD, STEER_RATIO, Command

STEP = 0.05


@dataclass(frozen=True, slots=True)
class Config:
    host: str = "127.0.0.1"
    port: int = 2000
    timeout: float = 10.0
    vehicle: str = DEFAULT_VEHICLE
    spawn_point: int | None = None
    dual_camera: bool = False
    half_resolution: bool = False
    lead_vehicle: bool = False
    tm_port: int = 8260

    @property
    def resolution(self) -> tuple[int, int]:
        return (WIDTH // 2, HEIGHT // 2) if self.half_resolution else (WIDTH, HEIGHT)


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

    def __init__(self, name: str, client: carla.Client | None = None):
        self.name = name
        # A CARLA worker may still own the bound callback during native teardown.
        self._client = client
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
                raise TimeoutError(
                    f"Missing {self.name} for CARLA frame {frame}. "
                    "Check rendering and the server's sensor streaming port (RPC port + 1)."
                ) from exc
            if sample.frame == frame:
                return sample
            if sample.frame > frame:
                raise RuntimeError(
                    f"{self.name} skipped frame {frame} and delivered {sample.frame}. "
                    "Check for another client ticking this world."
                )


@dataclass
class LeadVehicle:
    """Release the stopped traffic actor after 1.25 seconds of active following."""

    actor: carla.Vehicle
    manager: carla.TrafficManager
    active_frames: int = 0
    departed: bool = False

    def update(self, engaged: bool):
        if self.departed:
            return
        self.active_frames = self.active_frames + 1 if engaged else 0
        if self.active_frames == 25:
            self.actor.set_autopilot(True, self.manager.get_port())
            self.departed = True
            self.manager.auto_lane_change(self.actor, False)
            self.manager.set_desired_speed(self.actor, 30.0)

    def stop(self):
        if self.departed:
            self.actor.set_autopilot(False, self.manager.get_port())


@dataclass
class Session:
    world: carla.World
    vehicle: carla.Vehicle
    streams: dict[str, Stream]
    wheel_lock: float
    timeout: float
    resolution: tuple[int, int]
    lead: LeadVehicle | None = None

    def warmup(self) -> Observation:
        # Subscription is asynchronous. A sensor can miss the first tick while
        # opening its TCP stream. Advance the world again only during startup.
        observation = self.step(HOLD, starting=True)
        for _ in range(9):
            observation = self.step(HOLD)
        return observation

    def step(self, command: Command, *, starting: bool = False) -> Observation:
        if self.lead is not None:
            self.lead.update(command.engaged)
        self.vehicle.apply_control(command.vehicle_control(self.wheel_lock))
        startup_limit = time.monotonic() + self.timeout if starting else None
        while True:
            frame = self.world.tick(self.timeout)
            now = time.monotonic()
            deadline = now + self.timeout
            if startup_limit is not None:
                deadline = min(now + 0.5, startup_limit)
            try:
                data = {k: stream.receive(frame, deadline) for k, stream in self.streams.items()}
                break
            except TimeoutError:
                if startup_limit is None or time.monotonic() >= startup_limit:
                    raise
        for name in ("road", "wide"):
            if name in data and (data[name].width, data[name].height) != self.resolution:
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


def _spawn(world, road_map, library, config):
    blueprint = library.find(config.vehicle)
    if not blueprint.id.startswith("vehicle."):
        raise ValueError("Expected a vehicle blueprint")
    blueprint.set_attribute("role_name", "hero")
    points = road_map.get_spawn_points()
    if config.spawn_point is not None:
        if not 0 <= config.spawn_point < len(points):
            raise ValueError(
                f"Spawn point {config.spawn_point} outside map with {len(points)} points"
            )
        points = [points[config.spawn_point]]
    for point in points:
        vehicle = world.try_spawn_actor(blueprint, point)
        if vehicle is not None:
            return vehicle, point
    raise RuntimeError("No free CARLA spawn point. Try a different --spawn-point.")


def _spawn_lead(client, world, road_map, library, point, port, cleanup):
    lane = road_map.get_waypoint(point.location)
    ahead = lane.next(10.0) if lane is not None and not lane.is_junction else []
    if len(ahead) != 1 or ahead[0].is_junction:
        raise RuntimeError("Choose a --spawn-point with a clear lane for the lead vehicle")
    transform = ahead[0].transform
    transform.location.z += 0.6
    blueprint = library.find(DEFAULT_VEHICLE)
    blueprint.set_attribute("role_name", "lead")
    actor = world.try_spawn_actor(blueprint, transform)
    if actor is None:
        raise RuntimeError("Lead vehicle spawn blocked. Try another --spawn-point.")
    cleanup.callback(actor.destroy)
    actor.apply_control(carla.VehicleControl(brake=1.0))
    manager = client.get_trafficmanager(port)
    manager.set_synchronous_mode(True)
    cleanup.callback(manager.set_synchronous_mode, False)
    lead = LeadVehicle(actor, manager)
    cleanup.callback(lead.stop)
    return lead


@contextmanager
def connect(config: Config) -> Iterator[Session]:
    client = carla.Client(config.host, config.port)
    client.set_timeout(config.timeout)
    local = client.get_client_version()
    try:
        remote = client.get_server_version()
    except (RuntimeError, OSError) as exc:
        raise ConnectionError(
            f"CARLA RPC unavailable at {config.host}:{config.port}. "
            f"Check server startup, --host, --port and firewall rules. {exc}"
        ) from exc
    if local != remote or local.split("-")[0] != "1.0":
        raise RuntimeError(
            f"Expected matching CARLA 1.0 builds, got client {local}, server {remote}"
        )

    print(f"CARLA {remote} RPC connected. Starting synchronized sensors.", flush=True)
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
        road_map = world.get_map()
        vehicle, point = _spawn(world, road_map, library, config)
        cleanup.callback(vehicle.destroy)
        lead = None
        if config.lead_vehicle:
            lead = _spawn_lead(client, world, road_map, library, point, config.tm_port, cleanup)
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
                width, height = config.resolution
                bp.set_attribute("image_size_x", str(width))
                bp.set_attribute("image_size_y", str(height))
                bp.set_attribute("fov", str(fov))
                mount = carla.Transform(carla.Location(x=0.8, z=1.22))
            sensor = world.spawn_actor(bp, mount, attach_to=vehicle)
            cleanup.callback(sensor.destroy)
            streams[name] = Stream(name, client)
            sensor.listen(streams[name].push)
            cleanup.callback(sensor.stop)

        yield Session(world, vehicle, streams, wheel_lock, config.timeout, config.resolution, lead)
