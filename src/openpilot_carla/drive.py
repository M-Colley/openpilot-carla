"""Keep the 100 Hz CAN loop independent of CARLA rendering and camera delivery."""

import os
import select
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Empty, SimpleQueue
from threading import Event

from .controls import HOLD, MAX_AGE, Command
from .session import STEP, Observation, Session


@contextmanager
def keyboard():
    if not sys.stdin.isatty():
        yield lambda: None
        return

    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)

    def read_key():
        if select.select([fd], [], [], 0)[0]:
            return os.read(fd, 1).decode("ascii", "ignore")
        return None

    try:
        tty.setcbreak(fd)
        print("1 resume/increase, 2 set/decrease, 3 cancel, q quit")
        yield read_key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, original)


class Link:
    """Exchange the latest immutable snapshots between the two clocks."""

    def __init__(self, initial: Observation):
        self.latest = (time.monotonic(), initial)
        self.output = (0.0, HOLD)
        self.keys = SimpleQueue()
        self.stopped = Event()

    def publish(self, pilot):
        deadline = time.monotonic()
        while not self.stopped.is_set():
            received, observation = self.latest
            if time.monotonic() - received <= MAX_AGE:
                try:
                    key = self.keys.get_nowait()
                except Empty:
                    key = None
                command = pilot.update(observation, key)
                self.output = (time.monotonic(), command)
            else:
                # Do not keep publishing frozen motion as fresh data during a network stall.
                self.output = (0.0, HOLD)
            deadline = max(deadline + 0.01, time.monotonic())
            self.stopped.wait(deadline - time.monotonic())

    def command(self) -> Command:
        timestamp, command = self.output
        return command if time.monotonic() - timestamp <= MAX_AGE else HOLD


def drive(session: Session, pilot, initial: Observation, frames: int | None, test_drive: bool):
    link = Link(initial)
    consecutive = count = 0
    applied_throttle = False
    started = deadline = time.monotonic()
    with keyboard() as read_key, ThreadPoolExecutor(max_workers=1) as pool:
        publisher = pool.submit(link.publish, pilot)
        try:
            while frames is None or count < frames:
                if publisher.done():
                    publisher.result()
                key = read_key()
                if key == "q":
                    break
                if key in ("1", "2", "3"):
                    link.keys.put(key)
                command = link.command()
                obs = session.step(command)
                link.latest = (time.monotonic(), obs)
                pilot.send_images(obs)
                count += 1
                if count % 20 == 0:
                    fps = count / (time.monotonic() - started)
                    print(
                        f"frame={obs.frame} active={command.engaged} "
                        f"speed={obs.speed:.2f} m/s rate={fps:.1f} Hz",
                        flush=True,
                    )
                if test_drive:
                    applied_throttle = command.engaged and (
                        applied_throttle or command.throttle > 0
                    )
                    consecutive = consecutive + 1 if command.engaged and obs.speed > 1.0 else 0
                    if applied_throttle and consecutive >= 20:
                        print("Drive check passed. Applied throttle and sustained active motion.")
                        return
                deadline = max(deadline + STEP, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
        finally:
            link.stopped.set()
            publisher.result()

    if test_drive:
        raise RuntimeError(f"Drive check failed after {count} frames. Check manager logs and UI.")
