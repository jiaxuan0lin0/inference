# The object pose the policy reads: the fused pose stream of inference.perception.pose_fusion (the filter's posterior
# at the newest fused capture time).
#
# header.stamp: the capture time of the image the newest fused estimate comes from (ROS time); the policy's object age
#   is now minus this stamp.
# header.frame_id: the FR3 base frame.
std_msgs/Header header

# The object frame (inference.perception.mesh_alignment: the aligned mesh's frame) in the base frame.
geometry_msgs/Pose pose

uint8 MODE_REGISTER = 0
uint8 MODE_TRACK = 1

# The camera, FoundationPose mode and score of the newest fused estimate.
int32 camera_id
uint8 mode
float32 score
