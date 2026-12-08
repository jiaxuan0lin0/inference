"""ROS-free perception of the real loop: service interfaces, mesh alignment, segmentation and the pose stream.

The modules run in different environments (the local SAM 3 segmenter in its own venv with torch, the rest with NumPy,
SciPy and trimesh), so this package imports none of them eagerly.
"""
