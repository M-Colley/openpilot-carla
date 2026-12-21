"""Command line for the CARLA probe and openpilot drive."""

import argparse
import math
import os
import signal
import sys
import time

import numpy as np
from packaging.version import InvalidVersion, Version

from .controls import HOLD
from .drive import drive
from .session import Config, connect

MIN_OPENPILOT = Version("1.0")


def require_openpilot() -> Version:
    """Check the release reported by the active openpilot checkout."""
    try:
        from openpilot.common.version import get_version

        release = get_version()
        version = Version(release)
    except (ImportError, OSError, IndexError, InvalidVersion) as exc:
        raise RuntimeError(
            f"Cannot determine openpilot version. Activate a built openpilot {MIN_OPENPILOT} "
            f"or newer environment. {exc}"
        ) from exc
    if version < MIN_OPENPILOT:
        raise RuntimeError(
            f"Found openpilot {version}. This adapter requires openpilot {MIN_OPENPILOT} or newer."
        )
    return version


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=f"Connect openpilot {MIN_OPENPILOT} or newer to CARLA 1.0."
    )
    defaults = Config()
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port, help="CARLA RPC port")
    parser.add_argument(
        "--timeout", type=float, default=defaults.timeout, help="RPC/sensor seconds"
    )
    parser.add_argument("--vehicle", default=defaults.vehicle, help="CARLA vehicle blueprint ID")
    parser.add_argument("--spawn-point", type=int, help="Map index (default: first free point)")
    parser.add_argument("--dual-camera", action="store_true", help="Add the wide road camera")
    parser.add_argument(
        "--lead-vehicle",
        action="store_true",
        help="Start behind a vehicle that leaves after engagement",
    )
    parser.add_argument(
        "--tm-port",
        type=int,
        default=defaults.tm_port,
        help="Dedicated Traffic Manager port for the lead vehicle",
    )
    parser.add_argument(
        "--half-resolution", action="store_true", help="Stream 964x604 and upscale locally"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check CARLA sensors without openpilot")
    modes.add_argument(
        "--auto-engage", action="store_true", help="Request initial cruise engagement"
    )
    modes.add_argument(
        "--test-drive", action="store_true", help="Request engagement and check motion"
    )
    parser.add_argument("--frames", type=int, help="Maximum number of post-warmup frames")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65533:
        parser.error("--port must be between 1 and 65533")
    if args.lead_vehicle and args.check:
        parser.error("--lead-vehicle requires a drive")
    if not 1 <= args.tm_port <= 65535 or (
        args.lead_vehicle and args.port <= args.tm_port <= args.port + 2
    ):
        parser.error("Choose a valid Traffic Manager port outside the CARLA server ports")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.spawn_point is not None and args.spawn_point < 0:
        parser.error("--spawn-point must be nonnegative")
    if args.frames is not None and args.frames <= 0:
        parser.error("--frames must be positive")
    if args.test_drive and args.frames is not None and args.frames < 20:
        parser.error("--test-drive requires at least 20 frames")
    return args


def check_sensors(session, frames):
    width, height = session.resolution
    started = time.monotonic()
    for _ in range(frames):
        obs = session.step(HOLD)
        for image in (obs.road, obs.wide):
            if image is None:
                continue
            pixels = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(height, width, 4)
            if not pixels[::16, ::16, :3].any():
                raise RuntimeError(f"Black camera image on frame {obs.frame}. Check GPU rendering.")
    rate = frames / (time.monotonic() - started)
    print(
        f"CARLA sensor check passed. {frames} synchronized frames, "
        f"{width}x{height}, heading={obs.bearing:.1f}°, GPS={obs.gps}. "
        f"Unpaced capture rate {rate:.1f} Hz."
    )
    if rate < 20:
        print("Capture is below 20 Hz. Try one camera, --half-resolution or a faster link.")


def run(args):
    config = Config(
        host=args.host,
        port=args.port,
        timeout=args.timeout,
        vehicle=args.vehicle,
        spawn_point=args.spawn_point,
        dual_camera=args.dual_camera,
        lead_vehicle=args.lead_vehicle,
        tm_port=args.tm_port,
        half_resolution=args.half_resolution,
    )
    if not args.check:
        if sys.platform != "linux":
            raise RuntimeError(
                "Run the drive in the Linux openpilot environment. Try --check here."
            )
        os.environ["SIMULATION"] = "1"
        require_openpilot()
        try:
            from .pilot import Pilot
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Activate the built openpilot environment. {exc}") from exc

    print(f"Connecting to CARLA at {args.host}:{args.port}", flush=True)
    with connect(config) as session:
        # The IMU differentiates past positions. Let the vehicle settle before publishing.
        initial = session.warmup()
        if args.check:
            check_sensors(session, args.frames or 20)
        else:
            pilot = Pilot(args.dual_camera, args.auto_engage or args.test_drive, args.vehicle)
            frames = args.frames or (1200 if args.test_drive else None)
            drive(session, pilot, initial, frames, args.test_drive)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None) -> int:
    args = parse_args(argv)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"openpilot-carla: {exc}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
