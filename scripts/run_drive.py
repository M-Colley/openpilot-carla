"""Run the Town10HD_Opt drive in a built openpilot checkout on Linux."""

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import carla

from openpilot_carla import cli

LAUNCHER = Path("openpilot/tools/sim/launch_openpilot.sh")


def wait_for_world(client, timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            world = client.get_world()
            name = world.get_map().name.rsplit("/", 1)[-1]
            settings = world.get_settings()
            occupied = any(
                a.type_id.startswith(("vehicle.", "sensor.")) for a in world.get_actors()
            )
            break
        except (OSError, RuntimeError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)
    if name != "Town10HD_Opt":
        raise RuntimeError(f"Expected Town10HD_Opt, got {name}")
    if settings.synchronous_mode or settings.fixed_delta_seconds is not None or occupied:
        raise RuntimeError("Expected a dedicated asynchronous world without vehicles or sensors")
    print(f"{name} ready. No test actors present.", flush=True)


@contextmanager
def manager(messaging):
    state = messaging.sub_sock("managerState", timeout=500, conflate=True)
    with subprocess.Popen([LAUNCHER], stdout=subprocess.DEVNULL, start_new_session=True) as proc:
        try:
            deadline = time.monotonic() + 60
            while messaging.recv_one(state) is None:
                if proc.poll() is not None:
                    raise RuntimeError(f"openpilot manager exited with status {proc.returncode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError("No managerState message after 60 seconds")
            yield
            if proc.poll() is not None:
                raise RuntimeError(f"openpilot manager exited during the drive ({proc.returncode})")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired as exc:
                    proc.kill()
                    raise TimeoutError(
                        "openpilot manager failed to stop within 45 seconds"
                    ) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2260)
    parser.add_argument("--cuda", action="store_true", help="Use the installed CUDA models")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frames", type=int, default=365)
    mode.add_argument("--test-drive", action="store_true")
    args = parser.parse_args(argv)
    if sys.platform != "linux" or not LAUNCHER.is_file():
        parser.error("Run from the built Linux openpilot checkout with its virtual environment")
    drive_args = [
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--timeout",
        "20",
        "--lead-vehicle",
        "--dual-camera",
        "--half-resolution",
        "--spawn-point",
        "69",
    ]
    if args.test_drive:
        drive_args.append("--test-drive")
    else:
        drive_args.extend(["--auto-engage", "--frames", str(args.frames)])
    cli.parse_args(drive_args)

    # The manager starts Python subprocesses by name, including from WSL.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.update(
        CI="1",
        SIMULATION="1",
        BLOCK="soundd",
        LOGPRINT="warning",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    # OpenpilotPrefix removes its log root on exit. Never use an inherited directory.
    os.environ.pop("LOG_ROOT", None)
    if args.cuda:
        os.environ.update(DEV="CUDA:PTX", HCQ_RUNTIME_DEV="CPU:LLVM", CUDA_SCALE_LAUNCH_QUEUES="4x")

    cli.require_openpilot()
    from openpilot.common.prefix import OpenpilotPrefix

    client = carla.Client(args.host, args.port)
    client.set_timeout(5.0)
    wait_for_world(client, 180)
    with OpenpilotPrefix():
        from openpilot.cereal import messaging

        with manager(messaging):
            status = cli.main(drive_args)
    if status == 0:
        wait_for_world(client, 15)
    return status


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ImportError, OSError, RuntimeError) as exc:
        sys.exit(f"Cannot run the CARLA drive. {exc}")
