import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def build_config(tmp_path, value, *, distance=1):
    setup_file = Path(__file__).resolve().parents[1] / "setup.py"
    (tmp_path / "setup.py").write_bytes(setup_file.read_bytes())
    (tmp_path / "csrc/actlize").mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/hgcc").touch()
    options = {}
    modules = {
        "setuptools": SimpleNamespace(
            setup=lambda **kwargs: options.update(kwargs),
            find_packages=lambda **kwargs: [],
        ),
        "torch": SimpleNamespace(),
        "torch.utils": SimpleNamespace(),
        "torch.utils.cpp_extension": SimpleNamespace(
            BuildExtension=object, CUDAExtension=dict, IS_WINDOWS=False
        ),
        "setuptools_scm": SimpleNamespace(Configuration=object),
        "setuptools_scm.git": SimpleNamespace(
            parse=lambda *args, **kwargs: SimpleNamespace(distance=distance, node="g12345678")
        ),
    }
    env = {"PPU_SDK": str(tmp_path)}
    if value is not None:
        env["PYTORCH_SAIL_ARCH"] = value
    with (
        patch.dict("sys.modules", modules),
        patch.dict("os.environ", env, clear=True),
        patch("subprocess.check_output", return_value="PPU_VERSION 2 2 1"),
    ):
        runpy.run_path(str(tmp_path / "setup.py"))
    flags = options["ext_modules"][0]["extra_compile_args"]["nvcc"]
    return [flag for flag in flags if flag.startswith("-arch=")], options["version"]


@pytest.mark.parametrize(
    ("value", "targets", "version_suffix"),
    [
        (None, ["ppu_10", "ppu_15"], ".g12345678"),
        ("", ["ppu_10", "ppu_15"], ".g12345678"),
        ("ppu_15;ppu_10", ["ppu_10", "ppu_15"], ".g12345678"),
        ("ppu_10", ["ppu_10"], ".arch.ppu10.g12345678"),
        ("ppu_15", ["ppu_15"], ".arch.ppu15.g12345678"),
    ],
)
def test_compiler_targets_and_wheel_version(tmp_path, value, targets, version_suffix):
    flags, version = build_config(tmp_path, value)
    assert flags == [f"-arch={target}" for target in targets]
    assert version == f"2.1.0.dev1+v1.2.0.ppu2.2.1{version_suffix}"


@pytest.mark.parametrize("value, suffix", [(None, ""), ("ppu_15", ".arch.ppu15")])
def test_release_wheel_version(tmp_path, value, suffix):
    _, version = build_config(tmp_path, value, distance=0)
    assert version == f"2.1.0+v1.2.0.ppu2.2.1{suffix}"


@pytest.mark.parametrize("value", ["ppu_16", "ppu_10,ppu_15", "ppu_15;"])
def test_invalid_architecture_list(tmp_path, value):
    with pytest.raises(ValueError, match="Invalid PYTORCH_SAIL_ARCH"):
        build_config(tmp_path, value)
