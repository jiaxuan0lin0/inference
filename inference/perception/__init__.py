"""ROS-free object onboarding, mesh alignment, segmentation and the pose stream.

The modules run in different environments (the local SAM 3 segmenter in its own venv with torch, the rest with NumPy,
SciPy and trimesh), so this package imports none of them eagerly.
"""
