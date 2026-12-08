# The policy node's log of one 60 Hz step.
#
# header.stamp: the step's reading (ROS time), as the commands'. Published at the hand command's first publication.
std_msgs/Header header

# The step's index in the episode and the episode time [s] (seq / 60).
uint32 seq
float64 episode_time_s

# Now minus the capture stamp of the object pose the step read [s].
float64 object_age_s
# Whether object_age_s exceeds the training's range (a diagnostic; the e-stop is the safety).
bool object_age_beyond_training

# Now minus the stamps of the arm and hand joint states the step read [s].
float64 arm_joint_state_age_s
float64 hand_joint_state_age_s

# The step's reading after its policy tick's scheduled time [s] and the time since the previous step's reading [s].
float64 start_delay_s
float64 period_s

# The wall time of the runtime's step [s] (in the node's step thread).
float64 inference_s

# The commands' first publication after the policy tick's scheduled time [s]: the ArmJointTarget's (when the step is
# computed) and the HandMitCommand's (at the first 240 Hz tick after that).
float64 arm_command_delay_s
float64 hand_command_delay_s

# The largest delay of a 240 Hz hand publication after its scheduled tick, over the ticks since the previous
# PolicyStep [s].
float64 hand_tick_delay_max_s
