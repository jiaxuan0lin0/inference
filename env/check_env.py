"""Check the real-robot inference environment, from the cheapest test to the full runtime.

    python env/check_env.py                       # packages, imports, files
    python env/check_env.py --runtime             # + build InferenceRuntime from the deployed checkpoint (bringup config)
    python env/check_env.py --runtime --checkpoint /path/model.pt --mesh /path/object.obj

Every check prints PASS / FAIL / SKIP; the exit status is 1 when any check failed.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "inference/ros2/src/bringup/config/inference.yaml"
failed: list[str] = []


def check(name: str, function, required: bool = True) -> object:
    try:
        result = function()
        print(f"PASS  {name}" + (f": {result}" if result not in (None, True) else ""))
        return result
    except Exception as error:  # noqa: BLE001 - every failure is reported
        print(f"{'FAIL' if required else 'SKIP'}  {name}: {type(error).__name__}: {error}")
        if required:
            failed.append(name)
            if os.environ.get("CHECK_ENV_TRACEBACK"):
                traceback.print_exc()
        return None


def versions() -> str:
    from importlib.metadata import version

    return f"python {sys.version.split()[0]}, " + ", ".join(
        f"{name} {version(name)}" for name in ("torch", "numpy", "scipy", "trimesh", "pyzmq", "msgpack"))


def native_core() -> str:
    """The policy's C++ core, compiled for this machine on first use."""
    from inference.core import build

    start = time.perf_counter()
    return f"{build()} ({time.perf_counter() - start:.1f} s)"


def no_training_code() -> str:
    names = ("manipulation", "scripts", "isaaclab", "isaaclab_rl", "rsl_rl", "newton", "mujoco_warp", "omni", "carb")
    loaded = [name for name in names if name in sys.modules]
    if loaded:
        raise RuntimeError(f"the inference side imported {loaded}")
    return "no training code or simulator imported"


def files() -> str:
    from inference.runtime.robot import HAND_URDF_PATH

    if not HAND_URDF_PATH.is_file():
        raise FileNotFoundError(f"{HAND_URDF_PATH} (git submodule update --init assets/sharpa_wave)")
    return str(HAND_URDF_PATH.relative_to(ROOT))


def policy_config() -> dict:
    import yaml

    return yaml.safe_load(CONFIG.read_text())["policy"]


def shape_encoder() -> str:
    """The frozen v2 shape encoder (weights, whitening, size statistics): new objects (SAM3D meshes) are encoded with
    it. The configured local file, else downloaded from the model repository."""
    from inference.runtime.checkpoint import resolve_checkpoint
    from inference.runtime.objects import ObjectEncoder
    from inference.zmq_io.policy_server import policy_file

    start = time.perf_counter()
    encoder = resolve_checkpoint(policy_file(policy_config(), "shape_encoder"))
    ObjectEncoder(encoder)
    return f"{encoder} (loaded in {time.perf_counter() - start:.1f} s)"


def runtime(arguments) -> str:
    from inference.runtime import InferenceRuntime
    from inference.zmq_io.policy_server import policy_file

    policy = policy_config()
    checkpoint = arguments.checkpoint or policy_file(policy, "checkpoint")
    start = time.perf_counter()
    engine = InferenceRuntime(checkpoint, shape_encoder=policy_file(policy, "shape_encoder"),
                              block=int(policy["block"]))
    message = f"built in {time.perf_counter() - start:.1f} s ({checkpoint})"
    if arguments.mesh:
        start = time.perf_counter()
        engine.set_object(arguments.mesh)
        message += f"; object encoded in {time.perf_counter() - start:.2f} s"
    return message


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime", action="store_true", help="also build InferenceRuntime (needs checkpoint access)")
    parser.add_argument("--checkpoint", default="", help="a local checkpoint file instead of the configured one")
    parser.add_argument("--mesh", default="", help="also encode this object mesh (metres)")
    arguments = parser.parse_args()

    print(f"repository: {ROOT}")
    check("packages", versions)
    check("native core", native_core)
    for module in ("inference.runtime", "inference.zmq_io.policy_server", "inference.perception.pose_fusion",
                   "inference.perception.mesh_alignment"):
        check(f"import {module}", lambda module=module: importlib.import_module(module) and True)
    check("assets", files)
    check("rclpy (ROS 2 sourced)", lambda: importlib.import_module("rclpy") and True, required=False)
    check("inference_msgs (colcon build sourced)", lambda: importlib.import_module("inference_msgs.msg") and True,
          required=False)
    check("frozen shape encoder", shape_encoder)
    if arguments.runtime:
        check("InferenceRuntime", lambda: runtime(arguments))
    check("self-contained", no_training_code)
    print("\nall required checks passed" if not failed else f"\nFAILED: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
