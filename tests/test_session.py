import math
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import carla
import pytest

from openpilot_carla.camera import HEIGHT, NARROW_FOV, WIDE_FOV, WIDTH
from openpilot_carla.controls import HOLD, STEER_RATIO, Command
from openpilot_carla.session import STEP, Config, Stream, connect


@pytest.fixture
def server(monkeypatch):
    events = []
    original = carla.WorldSettings(no_rendering_mode=True, fixed_delta_seconds=0.1)
    working = carla.WorldSettings(no_rendering_mode=True, fixed_delta_seconds=0.1)
    points = [carla.Transform(carla.Location(x=x)) for x in (1, 2)]
    vehicle = Mock()
    vehicle.get_velocity.return_value = carla.Vector3D(3, 4, 12)
    vehicle.get_wheel_steer_angle.side_effect = [10.0, 12.0]
    vehicle.get_physics_control.return_value = carla.VehiclePhysicsControl(
        wheels=[
            carla.WheelPhysicsControl(max_steer_angle=angle, affected_by_steering=steering)
            for angle, steering in ((36, True), (42, True), (0, False), (0, False))
        ]
    )
    vehicle.destroy.side_effect = lambda: events.append("destroy vehicle")
    world = Mock()
    world.get_settings.side_effect = [original, working]
    world.apply_settings.side_effect = lambda settings, timeout: events.append(
        "set sync" if settings.synchronous_mode else "restore settings"
    )
    world.get_map.return_value.get_spawn_points.return_value = points
    world.try_spawn_actor.return_value = vehicle
    world.get_blueprint_library.return_value.find.side_effect = lambda kind: SimpleNamespace(
        id=kind, set_attribute=Mock()
    )
    sensors = []

    def spawn_sensor(blueprint, mount, *, attach_to):
        sensor = Mock()
        index = len(sensors)
        sensor.stop.side_effect = lambda: events.append(f"stop sensor {index}")
        sensor.destroy.side_effect = lambda: events.append(f"destroy sensor {index}")
        assert attach_to is vehicle
        sensors.append(sensor)
        return sensor

    world.spawn_actor.side_effect = spawn_sensor
    client = Mock()
    client.get_client_version.return_value = "1.0"
    client.get_server_version.return_value = "1.0"
    client.get_world.return_value = world
    factory = Mock(return_value=client)
    monkeypatch.setattr(carla, "Client", factory)
    return SimpleNamespace(
        events=events,
        original=original,
        working=working,
        points=points,
        vehicle=vehicle,
        world=world,
        client=client,
        factory=factory,
        sensors=sensors,
    )


def test_configures_and_cleans_up_dual_camera_session(server):
    config = Config(host="simhost", port=4321, timeout=2.5, spawn_point=1, dual_camera=True)
    with connect(config) as session:
        server.factory.assert_called_once_with("simhost", 4321)
        server.client.set_timeout.assert_called_once_with(2.5)
        assert server.working.synchronous_mode
        assert not server.working.no_rendering_mode
        assert server.working.fixed_delta_seconds == pytest.approx(STEP)
        assert session.timeout == 2.5
        assert session.wheel_lock == 36
        blueprint, point = server.world.try_spawn_actor.call_args.args
        assert blueprint.id == config.vehicle
        blueprint.set_attribute.assert_called_once_with("role_name", "hero")
        assert point is server.points[1]
        assert tuple(session.streams) == ("imu", "gps", "road", "wide")
        for call, kind, fov in zip(
            server.world.spawn_actor.call_args_list,
            ("sensor.other.imu", "sensor.other.gnss", "sensor.camera.rgb", "sensor.camera.rgb"),
            (None, None, NARROW_FOV, WIDE_FOV),
            strict=True,
        ):
            bp, mount = call.args
            assert bp.id == kind
            attributes = dict(call.args for call in bp.set_attribute.call_args_list)
            assert attributes["sensor_tick"] == "0.0"
            if fov is not None:
                assert float(attributes["fov"]) == pytest.approx(fov)
                assert attributes["image_size_x"] == str(WIDTH)
                assert attributes["image_size_y"] == str(HEIGHT)
                assert mount.location.x == pytest.approx(0.8)
                assert mount.location.z == pytest.approx(1.22)
    assert server.events == [
        "set sync",
        "stop sensor 3",
        "destroy sensor 3",
        "stop sensor 2",
        "destroy sensor 2",
        "stop sensor 1",
        "destroy sensor 1",
        "stop sensor 0",
        "destroy sensor 0",
        "destroy vehicle",
        "restore settings",
    ]
    assert server.world.apply_settings.call_args.args == (server.original, 2.5)


@pytest.mark.parametrize(
    ("accel", "gyro", "expected_accel", "expected_gyro"),
    [
        ((0, 0, 9.81), (0, 0, 0), (0, 0, -9.81), (0, 0, 0)),
        ((2, 0, 9.81), (0, 0, 0), (2, 0, -9.81), (0, 0, 0)),
        ((1, 2, 9.81), (0.1, 0.2, 0.3), (1, 2, -9.81), (-0.1, -0.2, 0.3)),
    ],
    ids=("rest", "straight", "turning"),
)
def test_step_matches_sensor_frames_and_maps_observation(
    server, accel, gyro, expected_accel, expected_gyro
):
    imu = SimpleNamespace(
        frame=20,
        compass=math.pi / 2,
        accelerometer=carla.Vector3D(*accel),
        gyroscope=carla.Vector3D(*gyro),
    )
    gps = SimpleNamespace(frame=20, latitude=51.0, longitude=-1.0, altitude=3.0)
    road = SimpleNamespace(frame=20, width=WIDTH, height=HEIGHT)
    wide = SimpleNamespace(frame=20, width=WIDTH, height=HEIGHT)
    command = Command(angle=36 * STEER_RATIO / 2, throttle=0.2, brake=0.1, engaged=True)

    def tick(timeout):
        assert timeout == 0.1
        control = server.vehicle.apply_control.call_args.args[0]
        assert isinstance(control, carla.VehicleControl)
        assert (control.steer, control.throttle, control.brake) == pytest.approx((-0.5, 0.2, 0.1))
        for sensor, sample in zip(server.sensors, (imu, gps, road, wide), strict=True):
            receive = sensor.listen.call_args.args[0]
            receive(SimpleNamespace(frame=19))
            receive(sample)
        return 20

    server.world.tick.side_effect = tick
    with connect(Config(timeout=0.1, dual_camera=True)) as session:
        observation = session.step(command)
    assert observation.frame == 20
    assert observation.road is road
    assert observation.wide is wide
    assert observation.velocity == (3, 4, -12)
    assert observation.speed == 13
    assert observation.steering_angle == pytest.approx(-11 * STEER_RATIO)
    assert observation.gps == (51.0, -1.0, 3.0)
    assert observation.bearing == pytest.approx(90)
    # Decode the raw vectors using locationd's sensor-axis mapping.
    for raw, expected in (
        (observation.acceleration, expected_accel),
        (observation.gyroscope, expected_gyro),
    ):
        x, y, z = raw
        assert (-z, -y, -x) == pytest.approx(expected)
    calls = server.vehicle.get_wheel_steer_angle.call_args_list
    assert [call.args[0] for call in calls] == [
        carla.VehicleWheelLocation.FL_Wheel,
        carla.VehicleWheelLocation.FR_Wheel,
    ]


def test_partial_setup_failure_releases_spawned_actors(server):
    spawn_sensor = server.world.spawn_actor.side_effect

    def fail_on_gnss(bp, mount, *, attach_to):
        if bp.id == "sensor.other.gnss":
            raise RuntimeError("GNSS spawn failed")
        return spawn_sensor(bp, mount, attach_to=attach_to)

    server.world.spawn_actor.side_effect = fail_on_gnss
    with pytest.raises(RuntimeError, match="GNSS spawn failed"), connect(Config()):
        pytest.fail("Setup succeeded after a sensor failed to spawn")
    assert server.events == [
        "set sync",
        "stop sensor 0",
        "destroy sensor 0",
        "destroy vehicle",
        "restore settings",
    ]


def test_refuses_existing_synchronous_owner(server):
    server.original.synchronous_mode = True
    with pytest.raises(RuntimeError, match="already synchronous"), connect(Config()):
        pytest.fail("Connected to a world with a synchronous owner")
    server.world.apply_settings.assert_not_called()
    server.world.try_spawn_actor.assert_not_called()


def test_lead_vehicle_waits_for_continuous_engagement_and_cleans_up(server):
    lane = server.world.get_map.return_value.get_waypoint.return_value
    lane.is_junction = False
    lane.next.return_value = [SimpleNamespace(is_junction=False, transform=carla.Transform())]
    lead = Mock()
    server.world.try_spawn_actor.side_effect = [server.vehicle, lead]
    tm = server.client.get_trafficmanager.return_value
    tm.get_port.return_value = 8260

    with connect(Config(lead_vehicle=True, tm_port=8260)) as session:
        assert session.lead.actor is lead
        server.client.get_trafficmanager.assert_called_once_with(8260)
        lane.next.assert_called_once_with(10.0)
        assert lead.apply_control.call_args.args[0].brake == 1.0
        session.lead.update(True)
        session.lead.update(False)
        for _ in range(24):
            session.lead.update(True)
        lead.set_autopilot.assert_not_called()
        for _ in range(3):
            session.lead.update(True)
        lead.set_autopilot.assert_called_once_with(True, 8260)
        tm.auto_lane_change.assert_called_once_with(lead, False)
        tm.set_desired_speed.assert_called_once_with(lead, 30.0)
        server.vehicle.set_autopilot.assert_not_called()

    lead.set_autopilot.assert_called_with(False, 8260)
    lead.destroy.assert_called_once_with()
    tm.set_synchronous_mode.assert_called_with(False)
    assert server.events[-2:] == ["destroy vehicle", "restore settings"]


@pytest.mark.parametrize("blocked", [True, False])
def test_failed_lead_vehicle_setup_cleans_up_ego(server, blocked):
    lane = server.world.get_map.return_value.get_waypoint.return_value
    lane.is_junction = False
    point = SimpleNamespace(is_junction=False, transform=carla.Transform())
    lane.next.return_value = [point] if blocked else [point, point]
    server.world.try_spawn_actor.side_effect = [server.vehicle, None]
    with pytest.raises(RuntimeError, match="spawn-point"), connect(Config(lead_vehicle=True)):
        pytest.fail("Missing lead vehicle")
    server.client.get_trafficmanager.assert_not_called()
    assert server.events[-2:] == ["destroy vehicle", "restore settings"]


def test_tick_timeout_restores_world(server):
    server.world.tick.side_effect = TimeoutError("world tick timed out")
    with (
        pytest.raises(TimeoutError, match="world tick timed out"),
        connect(Config(timeout=0.1)) as session,
    ):
        session.step(HOLD)
    server.world.tick.assert_called_once_with(0.1)
    assert server.events[-2:] == ["destroy vehicle", "restore settings"]


def test_missing_sensor_uses_frame_deadline_and_restores_world(server, monkeypatch):
    server.world.tick.return_value = 7
    ticks = iter((10.0, 10.02))
    monkeypatch.setattr(
        "openpilot_carla.session.time", SimpleNamespace(monotonic=lambda: next(ticks))
    )
    with (
        pytest.raises(TimeoutError, match="Missing imu for CARLA frame 7"),
        connect(Config(timeout=0.01)) as session,
    ):
        assert tuple(session.streams) == ("imu", "gps", "road")
        session.step(HOLD)
    assert server.events[-2:] == ["destroy vehicle", "restore settings"]


def test_stream_reports_future_frame_after_stale_sample():
    stream = Stream("road")
    stream.push(SimpleNamespace(frame=6))
    stream.push(SimpleNamespace(frame=8))
    with pytest.raises(RuntimeError, match="road skipped frame 7 and delivered 8"):
        stream.receive(7, 0)


def test_stream_reports_missing_frame_after_stale_sample():
    stream = Stream("wide")
    stream.push(SimpleNamespace(frame=6))
    with pytest.raises(TimeoutError, match="Missing wide for CARLA frame 7"):
        stream.receive(7, 0)


def test_stream_timeout_uses_remaining_deadline(monkeypatch):
    pending = Mock(spec=Queue, wraps=Queue())
    stream = Stream("imu")
    stream.pending = pending
    monkeypatch.setattr("openpilot_carla.session.time", SimpleNamespace(monotonic=lambda: 10.0))
    stream.push(SimpleNamespace(frame=8))
    assert stream.receive(8, 10.5).frame == 8
    pending.get.assert_called_once_with(timeout=0.5)


def test_remote_connection_failure_is_distinct_from_missing_sensor(server):
    server.client.get_server_version.side_effect = RuntimeError("RPC timed out")
    with (
        pytest.raises(ConnectionError, match="RPC unavailable at simhost:3000"),
        connect(Config(host="simhost", port=3000)),
    ):
        pytest.fail("Server should be unreachable")
    server.client.get_world.assert_not_called()


def test_rejects_mismatched_server_without_changing_world(server):
    server.client.get_server_version.return_value = "0.10.0"
    with pytest.raises(RuntimeError, match=r"matching CARLA 1\.0"), connect(Config()):
        pytest.fail("Unexpected server version accepted")
    server.world.apply_settings.assert_not_called()


def test_half_resolution_retains_fov(server):
    with connect(Config(dual_camera=True, half_resolution=True)) as session:
        assert session.resolution == (964, 604)
        cameras = server.world.spawn_actor.call_args_list[-2:]
        for call, fov in zip(cameras, (NARROW_FOV, WIDE_FOV), strict=True):
            attributes = dict(c.args for c in call.args[0].set_attribute.call_args_list)
            assert (attributes["image_size_x"], attributes["image_size_y"]) == ("964", "604")
            assert float(attributes["fov"]) == pytest.approx(fov)


def test_initial_subscription_can_miss_first_tick(server):
    sample = SimpleNamespace(
        width=WIDTH,
        height=HEIGHT,
        compass=0.0,
        accelerometer=carla.Vector3D(),
        gyroscope=carla.Vector3D(),
        latitude=1.0,
        longitude=2.0,
        altitude=3.0,
    )
    server.vehicle.get_wheel_steer_angle.side_effect = None
    server.vehicle.get_wheel_steer_angle.return_value = 0.0
    server.world.tick.side_effect = range(1, 12)
    with connect(Config()) as session:
        for stream in session.streams.values():
            stream.receive = Mock(return_value=sample)
        session.streams["road"].receive.side_effect = [TimeoutError(), *([sample] * 10)]
        assert session.warmup().frame == 11
        assert server.world.tick.call_count == 11
