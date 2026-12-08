"""Build the project's PointNet++ CUDA operators with the active Python/PyTorch.

Run after installing requirements-isaaclab.txt. CUDA_HOME must point to a CUDA
toolkit matching torch.version.cuda. Set TORCH_CUDA_ARCH_LIST to build for other
GPUs; by default, build for all visible GPUs. --wheel-dir builds without installing.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


SOURCE_URL = "https://github.com/erikwijmans/Pointnet2_PyTorch.git"
SOURCE_COMMIT = "b5ceb6d9ca0467ea34beb81023f96ee82228f626"
LEGACY_ARCH_LINE = (
    'os.environ["TORCH_CUDA_ARCH_LIST"] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"'
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel-dir", type=Path, help="Only build a wheel into this directory."
    )
    args = parser.parse_args()

    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    if shutil.which("git") is None:
        parser.error("git is required to download the pinned PointNet++ source.")
    if torch.version.cuda is None:
        parser.error("Install the CUDA PyTorch build from requirements.txt first.")
    if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
        parser.error("Set CUDA_HOME to your CUDA toolkit (for example /usr/local/cuda-12.8).")
    nvcc_info = subprocess.check_output(
        [str(Path(CUDA_HOME) / "bin" / "nvcc"), "--version"], text=True
    )
    if f"release {torch.version.cuda}," not in nvcc_info:
        parser.error(f"CUDA toolkit must match PyTorch CUDA {torch.version.cuda}.")

    build_env = os.environ.copy()
    if not build_env.get("TORCH_CUDA_ARCH_LIST", "").strip():
        if not torch.cuda.is_available():
            parser.error("No CUDA GPU found. Set TORCH_CUDA_ARCH_LIST for the target GPU.")
        architectures = sorted(
            {torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())}
        )
        build_env["TORCH_CUDA_ARCH_LIST"] = ";".join(
            f"{major}.{minor}" for major, minor in architectures
        )
    build_env.setdefault("MAX_JOBS", "2")
    print(
        f"Building {SOURCE_COMMIT} with torch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, arch {build_env['TORCH_CUDA_ARCH_LIST']}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="functional-grasping-pointnet2-") as temporary:
        source = Path(temporary) / "source"
        subprocess.run(["git", "clone", "--quiet", SOURCE_URL, str(source)], check=True)
        subprocess.run(
            ["git", "-C", str(source), "checkout", "--quiet", SOURCE_COMMIT], check=True
        )
        package = source / "pointnet2_ops_lib"
        setup_path = package / "setup.py"
        setup_text = setup_path.read_text()
        if setup_text.count(LEGACY_ARCH_LINE) != 1:
            raise RuntimeError("Unexpected PointNet++ setup.py; cannot patch CUDA architectures.")
        # The upstream assignment overrides user settings and includes obsolete
        # architectures. Preserve the caller's architecture list instead.
        setup_path.write_text(setup_text.replace(LEGACY_ARCH_LINE, "# Architecture supplied by caller."))

        wheel_dir = args.wheel_dir.resolve() if args.wheel_dir else Path(temporary) / "wheels"
        wheel_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable, "-m", "pip", "wheel", "--no-deps",
                "--no-build-isolation", "--wheel-dir", str(wheel_dir), str(package),
            ],
            env=build_env,
            check=True,
        )
        if args.wheel_dir:
            print(f"Wheel saved in {wheel_dir}")
        else:
            wheel, = wheel_dir.glob("pointnet2_ops-*.whl")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(wheel)],
                check=True,
            )


if __name__ == "__main__":
    main()
