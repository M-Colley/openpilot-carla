"""Translate the simulated Civic's steering wheel and accelerator commands."""

import math
from dataclasses import dataclass

import carla

# HONDA_CIVIC_2022 shares the Civic Bosch steering ratio in opendbc.
STEER_RATIO = 15.38
MAX_AGE = 0.25
DEFAULT_VEHICLE = "vehicle.tesla.model3"


@dataclass(frozen=True, slots=True)
class Command:
    angle: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    engaged: bool = False

    def vehicle_control(self, wheel_lock: float) -> carla.VehicleControl:
        # openpilot uses positive left steering. CARLA uses positive right steering.
        steer = -self.angle / (STEER_RATIO * wheel_lock)
        return carla.VehicleControl(
            steer=max(-1.0, min(1.0, steer)), throttle=self.throttle, brake=self.brake
        )


HOLD = Command(brake=1.0)


def fresh(sm, service: str, now: float) -> bool:
    return sm.valid[service] and 0 <= now - sm.logMonoTime[service] * 1e-9 <= MAX_AGE


def read_command(sm, now: float, vehicle: str = DEFAULT_VEHICLE) -> Command:
    if not (fresh(sm, "selfdriveState", now) and fresh(sm, "carControl", now)):
        return HOLD
    cc = sm["carControl"]
    if not sm["selfdriveState"].active or not cc.enabled:
        return HOLD

    angle = cc.actuators.steeringAngleDeg if cc.latActive else 0.0
    accel = cc.actuators.accel if cc.longActive else 0.0
    if not (math.isfinite(angle) and math.isfinite(accel)):
        return HOLD
    if vehicle == DEFAULT_VEHICLE:
        # CARLA 1.0 Model 3 at low speed. Drive force varies with squared pedal input.
        throttle = math.sqrt(max(0.0, accel) / 7.1)
        brake = max(0.0, -accel) / 10.5
    else:
        # Retain the upstream simulator scale for uncalibrated blueprints.
        throttle = max(0.0, accel) / 1.6
        brake = max(0.0, -accel) / 4
    return Command(angle, min(1.0, throttle), min(1.0, brake), True)
