"""Build the two CARLA driving artifacts with openpilot's pinned tinygrad checkout."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def verify_model(root: Path, model: Path):
    path = model.relative_to(root).as_posix()
    pointer = subprocess.check_output(["git", "show", f":{path}"], cwd=root, text=True)
    if model.is_file():
        with model.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if f"oid sha256:{digest}" in pointer.splitlines():
            return
    raise ValueError(
        f"Missing or corrupt driving model. Back up local changes and restore the indexed "
        f"pointer for {path}. Run ./tools/lfs.sh pull from the openpilot checkout."
    )


def compile_models(root: Path, model: Path, driving: Path, warp: Path):
    from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE
    from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
    from openpilot.tools.sim.lib.common import H, W

    tinygrad = root / "tinygrad_repo"
    compiler = tinygrad / "examples/openpilot"
    env = os.environ.copy()
    env.update(DEV="CUDA:PTX", HCQ_RUNTIME_DEV="CPU:LLVM", CUDA_SCALE_LAUNCH_QUEUES="4x")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tinygrad), env.get("PYTHONPATH")]))

    def run(script, *args):
        subprocess.run(
            [sys.executable, compiler / script, *args, "--benchmark-runs", "3"],
            cwd=root,
            env=env,
            check=True,
        )

    run("compile_onnx.py", model, driving, "--out-of-band")
    # Match modeld's frame copy size. The NV12 allocation also contains unused padding.
    stride, y_rows, uv_rows, _ = get_nv12_info(W, H)
    size = stride * (y_rows + uv_rows)
    run(
        "compile_warp.py",
        "--frame",
        f"{W},{H},{stride},{y_rows},{uv_rows},{size}",
        "--warp-to",
        "x".join(map(str, MEDMODEL_INPUT_SIZE)),
        "--layout",
        "yuv420",
        "--frames",
        "2",
        "--output",
        warp,
    )


def validate_pair(directory: Path, names: tuple[str, str]):
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Expected a nonempty model file at {path}")


def install(models: Path, stage: Path, backup: Path, names: tuple[str, str]):
    validate_pair(stage, names)
    previous = stage / "previous"
    previous.mkdir()
    for name in names:
        if (models / name).exists():
            shutil.copy2(models / name, previous / name)
    if not backup.exists():
        validate_pair(previous, names)
        previous = previous.rename(backup)

    with ExitStack() as rollback:
        for name in names:
            target = models / name
            (stage / name).replace(target)
            if (previous / name).exists():
                rollback.callback(shutil.copy2, previous / name, target)
            else:
                rollback.callback(target.unlink)
        rollback.pop_all()


def build(root: Path, restore: bool):
    sys.path.insert(0, str(root))
    from openpilot.tools.sim.lib.common import H, W

    models = root / "openpilot/selfdrive/modeld/models"
    model = models / "driving_supercombo.onnx"
    names = ("driving_tinygrad.pkl", f"driving_warp_{W}x{H}_tinygrad.pkl")
    backup = models / ".openpilot-carla-cpu"
    if backup.is_symlink() or backup.is_junction():
        raise ValueError(f"Expected a local CPU backup directory at {backup}")
    if restore or backup.exists():
        if not backup.is_dir() or {p.name for p in backup.iterdir()} != set(names):
            raise ValueError(f"Missing or invalid CPU backup at {backup}")
        validate_pair(backup, names)
    else:
        validate_pair(models, names)
    with TemporaryDirectory(dir=models) as directory:
        stage = Path(directory)
        if restore:
            for name in names:
                shutil.copy2(backup / name, stage / name)
        else:
            verify_model(root, model)
            compile_models(root, model, stage / names[0], stage / names[1])

        install(models, stage, backup, names)
        if restore:
            for name in names:
                (backup / name).unlink()
            backup.rmdir()
    print("Restored CPU models." if restore else f"Installed CUDA models. CPU backup in {backup}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("openpilot", type=Path, help="Path to a built openpilot checkout")
    parser.add_argument("--restore", action="store_true", help="Restore the original CPU models")
    args = parser.parse_args()
    try:
        build(args.openpilot.resolve(), args.restore)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
