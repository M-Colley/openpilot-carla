"""Run the optional model builder against a small checkout with stand-in compilers."""

import hashlib
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_cuda.py"
DRIVING = "driving_tinygrad.pkl"
WARP = "driving_warp_1928x1208_tinygrad.pkl"


def run(root, *options):
    return subprocess.run(
        [sys.executable, SCRIPT, root, *options], capture_output=True, text=True, check=False
    )


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "openpilot checkout"
    models = root / "openpilot/selfdrive/modeld/models"
    models.mkdir(parents=True)
    (models / DRIVING).write_bytes(b"cpu model")
    (models / WARP).write_bytes(b"cpu warp")
    model = models / "driving_supercombo.onnx"
    content = b"driving model"
    model.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{hashlib.sha256(content).hexdigest()}\nsize {len(content)}\n"
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-f", model], cwd=root, check=True)
    model.write_bytes(content)

    files = {
        "openpilot/__init__.py": "",
        "openpilot/tools/sim/lib/common.py": "W, H = 1928, 1208",
        "openpilot/common/transformations/model.py": "MEDMODEL_INPUT_SIZE = (512, 256)",
        "openpilot/system/camerad/cameras/nv12_info.py": """
def get_nv12_info(width, height):
    assert (width, height) == (1928, 1208)
    return 2048, 1216, 608, 4804608
""",
        "tinygrad_repo/examples/openpilot/compile_onnx.py": """
import os, sys
from pathlib import Path
assert os.environ["DEV"] == "CUDA:PTX"
assert os.environ["HCQ_RUNTIME_DEV"] == "CPU:LLVM"
assert os.environ["CUDA_SCALE_LAUNCH_QUEUES"] == "4x"
assert Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]) == Path.cwd() / "tinygrad_repo"
assert Path(sys.argv[1]).read_bytes() == b"driving model"
assert "--out-of-band" in sys.argv
Path(sys.argv[2]).write_bytes(b"cuda model")
""",
        "tinygrad_repo/examples/openpilot/compile_warp.py": """
import sys
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
assert args["--frame"] == "1928,1208,2048,1216,608,3735552"
assert args["--warp-to"] == "512x256"
assert args["--layout"] == "yuv420"
assert args["--frames"] == "2"
Path(args["--output"]).write_bytes(b"cuda warp")
""",
    }
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root, models


@pytest.mark.parametrize("missing", [False, True])
def test_build_twice_and_restore(checkout, missing):
    root, models = checkout
    for _ in range(2):
        result = run(root)
        assert result.returncode == 0, result.stderr
        assert (models / DRIVING).read_bytes() == b"cuda model"
        assert (models / WARP).read_bytes() == b"cuda warp"
    if missing:
        (models / DRIVING).unlink()
    result = run(root, "--restore")
    assert result.returncode == 0, result.stderr
    assert (models / DRIVING).read_bytes() == b"cpu model"
    assert (models / WARP).read_bytes() == b"cpu warp"
    assert run(root, "--restore").returncode == 1


@pytest.mark.parametrize("kind", ["missing", "pointer", "corrupt"])
def test_bad_lfs_download(checkout, kind):
    root, models = checkout
    model = models / "driving_supercombo.onnx"
    if kind == "missing":
        model.unlink()
    elif kind == "pointer":
        subprocess.run(["git", "restore", "--", model], cwd=root, check=True)
    else:
        model.write_bytes(b"corrupt")
    result = run(root)
    assert result.returncode == 1
    assert "./tools/lfs.sh pull" in result.stderr
    assert model.name in result.stderr
    assert (models / DRIVING).read_bytes() == b"cpu model"
    assert (models / WARP).read_bytes() == b"cpu warp"


@pytest.mark.parametrize(
    "script",
    [
        "raise SystemExit(1)",
        "",
        "import sys\nopen(sys.argv[sys.argv.index('--output') + 1], 'wb').close()",
    ],
)
def test_failed_warp_leaves_both_originals(checkout, script):
    root, models = checkout
    before = {path.name: path.read_bytes() for path in models.iterdir()}
    (root / "tinygrad_repo/examples/openpilot/compile_warp.py").write_text(script)
    assert run(root).returncode == 1
    assert {path.name: path.read_bytes() for path in models.iterdir()} == before


@pytest.mark.parametrize("kind", ["file", "partial", "empty"])
def test_bad_backup_stops_build_and_restore_before_compilation(checkout, kind):
    root, models = checkout
    backup = models / ".openpilot-carla-cpu"
    if kind == "file":
        backup.touch()
    else:
        backup.mkdir()
        (backup / DRIVING).write_bytes(b"original")
        if kind == "empty":
            (backup / WARP).touch()
    compiler = root / "tinygrad_repo/examples/openpilot/compile_onnx.py"
    compiler.write_text("from pathlib import Path\nPath('invoked').touch()")
    for options in [(), ("--restore",)]:
        result = run(root, *options)
        assert result.returncode == 1
        assert ".openpilot-carla-cpu" in result.stderr
    assert not (root / "invoked").exists()
    assert (models / DRIVING).read_bytes() == b"cpu model"
    assert (models / WARP).read_bytes() == b"cpu warp"


def test_failed_second_replace_rolls_back_first_and_preserves_backup(checkout, monkeypatch):
    _, models = checkout
    stage = models / "staging"
    stage.mkdir()
    backup = models / ".openpilot-carla-cpu"
    (stage / DRIVING).write_bytes(b"cuda model")
    (stage / WARP).write_bytes(b"cuda warp")
    replace = Path.replace
    attempted = []

    def fail_warp(source, target):
        attempted.append(target.name)
        if target.name == WARP:
            raise PermissionError("warp locked")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_warp)
    install = runpy.run_path(str(SCRIPT))["install"]
    with pytest.raises(PermissionError, match="warp locked"):
        install(models, stage, backup, (DRIVING, WARP))
    assert attempted == [DRIVING, WARP]
    for directory in (models, backup):
        assert (directory / DRIVING).read_bytes() == b"cpu model"
        assert (directory / WARP).read_bytes() == b"cpu warp"
