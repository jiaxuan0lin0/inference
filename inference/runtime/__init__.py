"""The ROS-free policy runtime of a trained AdjustOnTable checkpoint (runtime.py: frames, calibration, what is and is
not run on the real robot).

    runtime = InferenceRuntime(HubCheckpoint(repo_id, filename, revision),          # or local files
                               shape_encoder=HubCheckpoint(repo_id, encoder_filename, revision), block=2)
    runtime.set_object("object.obj")          # the metric mesh in the perception's model frame
    runtime.reset(task, reading)              # an episode start
    command = runtime.step(reading)           # every 1/60 s
"""
from .api import HubCheckpoint, Reading, RobotCommand, TaskSpec
from .runtime import InferenceRuntime

__all__ = ["HubCheckpoint", "InferenceRuntime", "Reading", "RobotCommand", "TaskSpec"]
