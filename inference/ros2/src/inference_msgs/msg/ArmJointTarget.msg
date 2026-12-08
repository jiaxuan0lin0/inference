# The FR3 joint target of one 60 Hz policy step, held until the next one. The low-level PC ramps to it linearly over
# one control step (1/60 s) and tracks the ramp with its joint PD and gravity compensation (inference.runtime).
#
# header.stamp: the policy step's time (ROS time).
std_msgs/Header header

# The policy step's index in the episode (0 at the episode start).
uint32 seq

# Joint targets [rad] in the order fr3_joint1 .. fr3_joint7.
float64[7] q_target
