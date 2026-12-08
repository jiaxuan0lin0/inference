"""Check the real-robot inference environment, from the cheapest test to the full runtime.

    python env/check_env.py                       # packages, imports, files
    python env/check_env.py --runtime             # + build InferenceRuntime from the deployed checkpoint (bringup config)
    python env/check_env.py --runtime --checkpoint /path/model_7800.pt --mesh /path/object.obj --device cuda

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
    import numpy
    import tensordict
    import torch
    import warp

    from importlib.metadata import version

    return (f"python {sys.version.split()[0]}, torch {torch.__version__} (CUDA {torch.version.cuda}), numpy "
            f"{numpy.__version__}, tensordict {tensordict.__version__}, warp {warp.config.version}, rsl-rl-lib "
            f"{version('rsl-rl-lib')}")


def cuda() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    return torch.cuda.get_device_name(0)


def warp_init() -> str:
    import warp as wp

    wp.config.quiet = True
    wp.init()
    return ", ".join(str(device) for device in wp.get_devices())


def no_kit() -> str:
    loaded = [name for name in ("omni", "carb", "isaacsim") if name in sys.modules]
    if loaded:
        raise RuntimeError(f"the runtime imported {loaded} (needs Isaac Sim)")
    return "omni / carb / isaacsim not imported"


def files() -> str:
    from manipulation.controllers.fr3_kinematics import COLLISION_HULLS_PATH
    from manipulation.robots.sharpa_kinematics import SHARPA_URDF_PATH
    from manipulation.sharpa_coupled_limits import SHARPA_COUPLED_LIMITS_PATH
    from manipulation.sharpa_joint_limits import SHARPA_FIRMWARE_LIMITS_PATH
    from manipulation.tasks.functional_grasping.shape.keypoints import KEYPOINT_ASSET_DIR

    paths = [SHARPA_URDF_PATH, COLLISION_HULLS_PATH, SHARPA_FIRMWARE_LIMITS_PATH, SHARPA_COUPLED_LIMITS_PATH,
             KEYPOINT_ASSET_DIR]
    missing = [str(path) for path in paths if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    return f"{len(paths)} asset paths"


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
                              block=int(policy["block"]), device=arguments.device or policy["device"])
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
    parser.add_argument("--device", default="", help="cpu / cuda (default: the bringup config's)")
    parser.add_argument("--mesh", default="", help="also encode this object mesh (metres)")
    arguments = parser.parse_args()

    print(f"repository: {ROOT}")
    check("packages", versions)
    check("CUDA", cuda, required=False)
    check("warp", warp_init)
    for module in ("isaaclab.utils.math", "isaaclab_rl.rsl_rl", "rsl_rl.algorithms", "inference.runtime",
                   "inference.runtime.checkpoint", "inference.runtime.observations", "inference.runtime.commands",
                   "inference.perception.pose_fusion", "inference.perception.mesh_alignment"):
        check(f"import {module}", lambda module=module: importlib.import_module(module) and True)
    check("no Isaac Sim needed", no_kit)
    check("assets", files)
    check("rclpy (ROS 2 sourced)", lambda: importlib.import_module("rclpy") and True, required=False)
    check("inference_msgs (colcon build sourced)", lambda: importlib.import_module("inference_msgs.msg") and True,
          required=False)
    check("frozen shape encoder", shape_encoder)
    if arguments.runtime:
        check("InferenceRuntime", lambda: runtime(arguments))
    print("\nall required checks passed" if not failed else f"\nFAILED: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
