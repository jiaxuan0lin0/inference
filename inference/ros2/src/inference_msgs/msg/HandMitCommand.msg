# The Sharpa Wave MIT command of one 60 Hz policy step: tau = kp (q - q_measured) + kd (qd - qd_measured) + tau_ff with
# the MIT gains of the training's hand USD (set on the low-level PC). The policy node publishes the same message four
# times per step at 240 Hz (the training's zero-order hold).
#
# header.stamp: the policy step's time (ROS time), the same in all four publications.
std_msgs/Header header

# The policy step's index in the episode; the four publications of a step share it.
uint32 seq

# In the order of manipulation.sharpa_hand.SHARPA_JOINT_NAMES: position target [rad], velocity target (zero) [rad/s],
# feed-forward torque [N m].
float32[22] q
float32[22] qd
float32[22] tau_ff
