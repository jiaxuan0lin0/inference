from glob import glob

from setuptools import find_packages, setup

package_name = "perception_nodes"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 shells over inference.perception.",
    license="BSD-3-Clause",
    entry_points={
        "console_scripts": [
            "fusion_node = perception_nodes.fusion_node:main",
            "foundationpose_selector_node = perception_nodes.foundationpose_selector_node:main",
            "segmentation_node = perception_nodes.segmentation_node:main",
            "onboard_node = perception_nodes.onboard_node:main",
        ],
    },
)
