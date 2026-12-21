# openpilot 1.0+ for CARLA 1.0

[![Tests](https://github.com/M-Colley/openpilot-carla/actions/workflows/test.yml/badge.svg)](https://github.com/M-Colley/openpilot-carla/actions/workflows/test.yml)

This Python adapter connects the [openpilot simulator](https://github.com/commaai/openpilot/tree/5df3948e31e94c423a7402d06a19d7c3cf64383d/openpilot/tools/sim) to [CARLA 1.0](https://github.com/carla-simulator/carla/releases/tag/1.0). It sends road images, motion, GPS and simulated Honda Civic CAN messages to openpilot. It applies openpilot's steering and acceleration commands to a CARLA vehicle. Both upstream repositories stay unchanged.

**Driving requires openpilot 1.0 or newer.** The adapter checks the [openpilot release version](https://github.com/commaai/openpilot/blob/5df3948e31e94c423a7402d06a19d7c3cf64383d/openpilot/common/version.py#L20-L23) before connecting to CARLA. CI tests the [1.0 release commit](https://github.com/commaai/openpilot/commit/5df3948e31e94c423a7402d06a19d7c3cf64383d). The standalone `--check` sensor probe runs without openpilot.

Use this software in simulation only. The adapter emulates vehicle hardware and driver monitoring. The [drive check](#verify-a-drive) exercises openpilot on a rendered road behind a moving vehicle. We tested it with CARLA 1.0 on Windows and openpilot 1.0 in Ubuntu under WSL.

## Start CARLA

Run the [CARLA 1.0 binary](https://carla-ue5.readthedocs.io/en/latest/start_quickstart/) on a dedicated GPU host. The adapter uses the current map and the first free spawn point. Leave the server in its default asynchronous mode. The adapter takes ownership of the clock while it runs. The [Windows launcher](#launch-a-drive-from-powershell) starts its own server. Skip manual server startup for that option.

```bash
# Linux, from the CARLA package directory
./CarlaUnreal.sh -RenderOffScreen -nosound
```

On Windows 11, run `CarlaUnreal.exe -RenderOffScreen -nosound`. Camera sensors require rendering. Omit `-RenderOffScreen` to see the simulator window. Keep TCP ports 2000, 2001 and 2002 reachable from the client. Use localhost or a trusted high-bandwidth network. A single raw camera produces about 186 MB/s at 20 Hz.

## Check the sensors

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands on Linux or Windows x86-64. This probe uses the CARLA client without loading openpilot.

```bash
git clone https://github.com/M-Colley/openpilot-carla.git
cd openpilot-carla
uv run --locked --python 3.12 openpilot-carla --check
```

The probe holds the brake, discards ten synchronized warmup frames and checks 20 frames. It requires matching sensor frame IDs, finite motion readings and nonblack camera output. It reports the unpaced sensor rate. Real-time operation requires 20 Hz after conversion. Add `--dual-camera` to test the wide camera too.

### Use a second PC

Start CARLA on the GPU PC. On the client PC, replace `192.168.1.50` with the server's LAN address. From the `openpilot-carla` checkout, run the sensor check over the same network the drive will use.

```bash
uv run --locked --python 3.12 openpilot-carla --check --host 192.168.1.50 --half-resolution
```

Use `--half-resolution` on gigabit Ethernet. This option requests 964 × 604 pixels at the same fields of view. It reduces raw traffic from 186 to 47 MB/s per camera. The adapter upsamples each frame before sending it to openpilot. The lower resolution can affect perception. Use native resolution when bandwidth permits.

An RPC connection error points to the host address, server startup or RPC port. A sensor timeout after connection points to rendering, streaming or competing tick clients. The default RPC port is 2000. If you launch CARLA with a custom port, pass that number to `--port` and allow the next two TCP ports on the server as well.

## Run openpilot

Run the adapter and openpilot in the same Ubuntu 24.04 x86-64 environment so they share memory and local sockets. The CARLA server can run separately. These steps use CPython 3.12 and the openpilot revision pinned in CI. Start in the parent directory of `openpilot-carla`.

```bash
git clone --filter=blob:none https://github.com/commaai/openpilot.git
cd openpilot
git checkout --detach 5df3948e31e94c423a7402d06a19d7c3cf64383d
sudo apt-get update
sudo apt-get install -y llvm-dev
./tools/op.sh setup
source .venv/bin/activate
export LD_LIBRARY_PATH="$(llvm-config --libdir)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'import ctypes.util; assert ctypes.util.find_library("LLVM"), "libLLVM missing"'
scons -j4
test -s openpilot/selfdrive/modeld/models/driving_tinygrad.pkl
test -s openpilot/selfdrive/modeld/models/driving_warp_1928x1208_tinygrad.pkl
uv pip install ../openpilot-carla
```

The [openpilot setup script](https://github.com/commaai/openpilot/blob/5df3948e31e94c423a7402d06a19d7c3cf64383d/tools/op.sh) installs dependencies, initializes submodules and downloads model files. If an ONNX file still contains an LFS pointer, run `./tools/lfs.sh pull` from the openpilot checkout. For a missing or corrupt file, back up local changes and restore the tracked pointer first. The [model build](https://github.com/commaai/openpilot/blob/5df3948e31e94c423a7402d06a19d7c3cf64383d/openpilot/selfdrive/modeld/SConscript) skips compilation when it cannot find LLVM. Confirm that both model checks succeed. Run `uv pip install ../openpilot-carla` again if a later openpilot dependency sync removes the adapter.

On Ubuntu 26.04 with CPython 3.12, use the following build command to avoid feature macro warnings from Python headers.

```bash
include=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
scons -j4 --ccflags="-isystem $include"
```

### Run inference on an NVIDIA GPU

The CPU build can fall behind the cameras. For the pinned revision, run the following commands in the openpilot environment after the CPU build. Stop the manager before changing models. The script verifies the driving model against its Git LFS checksum and builds both CUDA artifacts with the pinned tinygrad compiler.

```bash
python ../openpilot-carla/scripts/build_cuda.py "$PWD"
export DEV=CUDA:PTX HCQ_RUNTIME_DEV=CPU:LLVM CUDA_SCALE_LAUNCH_QUEUES=4x
```

Set these variables in every terminal that starts the manager with the CUDA models. The larger launch queues resolved a stall during compilation on WSL. To return to CPU inference, run `python ../openpilot-carla/scripts/build_cuda.py "$PWD" --restore` and `unset DEV HCQ_RUNTIME_DEV CUDA_SCALE_LAUNCH_QUEUES`. Restore the saved CPU files before changing openpilot revisions.

### Launch a drive from PowerShell

Build openpilot and install the adapter in WSL using the steps above. Keep a copy of this adapter checkout on Windows. From that directory, specify the Windows CARLA package directory and the absolute Linux path to the built openpilot checkout. The script uses the default WSL distribution unless you pass `-Distribution`.

```powershell
.\scripts\Start-CarlaDrive.ps1 -CarlaDirectory 'C:\CARLA' -Openpilot '/home/user/openpilot' -Cuda -Check
```

Use `-Cuda` with the CUDA artifacts and omit it for CPU builds. Use `-Check` to require sustained motion. Omit `-Check` to run 365 frames or pass `-Frames 500` to set another duration. A frame limit ends the drive even if the car remains stopped.

The launcher starts Town10HD_Opt offscreen on Windows. Reserve TCP ports 2260 through 2262 and 8260. Use `-Port` to change the first of the three consecutive server ports. The tested WSL configuration used mirrored networking. If WSL cannot reach Windows through localhost, pass the Windows host address with `-CarlaHost`.

The launcher waits for the simulator and the first openpilot manager state. It uses an isolated openpilot prefix and stops its own processes on exit. Windows can take several minutes to release the simulator ports under GPU load. The launcher reports a shutdown failure if the process remains after 180 seconds.

For a dedicated server that is already running on Town10HD_Opt, run the Linux helper from the openpilot checkout. Adjust the RPC port to match the server. The helper expects an asynchronous world without spawned vehicles or sensors.

```bash
.venv/bin/python ../openpilot-carla/scripts/run_drive.py --port 2000 --cuda --test-drive
```

### Start the manager and adapter manually

In the first terminal, start the simulator manager from the openpilot checkout. Use the same `OPENPILOT_PREFIX` in both terminals to isolate simulation settings and sockets. The manager initializes simulated calibration. The adapter enables longitudinal control and selects the external GPS receiver in this namespace before simulated ignition.

```bash
source .venv/bin/activate
export OPENPILOT_PREFIX=carla
export LD_LIBRARY_PATH="$(llvm-config --libdir)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "/dev/shm/msgq_$OPENPILOT_PREFIX"
CI=1 BLOCK=soundd ./openpilot/tools/sim/launch_openpilot.sh
```

This starts the manager without the UI or sound. For interactive use with a display and audio, omit `CI=1 BLOCK=soundd`. In a second terminal, run the adapter from the same checkout. The following example uses the `Town10HD_Opt` map.

```bash
source .venv/bin/activate
export OPENPILOT_PREFIX=carla
openpilot-carla --auto-engage --lead-vehicle --dual-camera --half-resolution --spawn-point 69 --frames 365
```

Openpilot can keep the car stopped on an empty road. With `--lead-vehicle`, the adapter places a stopped vehicle 10 m ahead on the same lane. After 25 consecutive engaged frames (1.25 s of simulation), CARLA Traffic Manager drives the lead vehicle at a target speed of 30 km/h with automatic lane changes disabled. Openpilot controls the following car. Reserve a dedicated Traffic Manager port (default 8260, configurable with `--tm-port`). The adapter switches this manager to synchronous mode during the drive.

The adapter requests initial cruise engagement with `--auto-engage`. Manual cruise input or the first engagement ends these requests. Omit `--frames 365` to continue until you press **q**. Press **1** to resume or increase the set speed, **2** to engage or decrease it, or **3** to cancel. The adapter holds the vehicle while disengaged. Stop the manager separately with Ctrl+C.

### Verify a drive

For a bounded test, run the following command in the second terminal. The adapter must apply a positive throttle command during the engagement and record 20 consecutive active frames above 1 m/s. The command exits with an error if the vehicle fails this check within 1,200 frames. Lane tracking and controller accuracy require separate evaluation.

```bash
openpilot-carla --test-drive --lead-vehicle --dual-camera --half-resolution --spawn-point 69 --frames 1200
```

For a two-PC test, use the same address and camera options as the probe.

```bash
openpilot-carla --test-drive --host 192.168.1.50 --lead-vehicle --dual-camera --half-resolution --spawn-point 69
```

Spawn points depend on the map. We verified starts at indices 69 and 83 on `Town10HD_Opt`. Choose a clear lane away from junctions on other maps. The default CARLA vehicle is `vehicle.tesla.model3`. The `--vehicle` option accepts another four-wheel vehicle with front steering. The emulated openpilot vehicle remains the 2022 Civic.

## Timing and conversion

| Signal | Adapter behavior |
| --- | --- |
| CARLA clock | One synchronous 50 ms step per frame. The status line reports achieved wall-clock frequency. |
| Road cameras | 1928 × 1208 BGRA at 20 Hz. The adapter converts images to padded NV12 for VisionIPC. The horizontal fields of view are 40.01° and 119.07°. |
| Motion | A separate 100 Hz loop samples the latest 20 Hz vehicle and IMU readings. It publishes GPS at 10 Hz and driver monitoring at 20 Hz. |
| Steering | The adapter reverses the steering sign, applies the simulated Civic ratio of 15.38 and normalizes by the front wheel limit. Both measured front wheel angles feed back into CAN. |
| Pedals | For the Model 3, the adapter maps positive acceleration to `sqrt(a / 7.1)` and negative acceleration to brake input `abs(a) / 10.5`. Inputs saturate at 1. Other vehicles retain the linear scales of 1.6 and 4 m/s². |
| Dropouts | Invalid or stale control messages trigger a brake hold after at most 250 ms of message age. A missed sensor frame or timeout ends the session. |

The camera mount is 0.8 m forward and 1.22 m above the vehicle origin. The two fields of view follow [openpilot's camera intrinsics](https://github.com/commaai/openpilot/blob/5df3948e31e94c423a7402d06a19d7c3cf64383d/openpilot/common/transformations/camera.py). The adapter converts the IMU axes for [locationd](https://github.com/commaai/openpilot/blob/5df3948e31e94c423a7402d06a19d7c3cf64383d/openpilot/selfdrive/locationd/locationd.py) and sends GPS velocity in north, east, down order.

We estimated pedal response at low speeds on `Town10HD_Opt`. Throttle inputs of 0.20 and 0.70 produced median accelerations of 0.28 and 3.46 m/s². The adapter uses the same approximation at higher speeds. It omits coasting drag from the brake model.

After inference starts, the adapter waits up to 100 ms for a pending model result before sending the next camera pair. The CAN loop runs independently. Slow rendering and inference stretch simulation time relative to openpilot's wall clock. Rates below 20 Hz can cause communication warnings and disengagement. A second client that ticks the world can cause frame mismatches. On exit, the adapter stops its sensors, removes its vehicles and restores the prior world settings. A server crash or a forced process kill can prevent cleanup.

## Development

```bash
uv sync --locked --python 3.12
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv build
```

[CI](.github/workflows/test.yml) runs the unit tests with CARLA 1.0 Python bindings on Windows and Linux. A separate Linux job builds native openpilot libraries. It runs [an IPC test](tests/ipc_smoke.py) with synthetic camera frames and control messages through the real simulator publishers and subscribers. The two live checks above require a rendered CARLA server.

[MIT license](LICENSE)
