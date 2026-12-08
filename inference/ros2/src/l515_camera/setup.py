from setuptools import find_packages, setup

package_name = "l515_camera"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Intel RealSense L515 RGB-D node.",
    license="BSD-3-Clause",
    entry_points={"console_scripts": ["camera_node = l515_camera.camera_node:main"]},
)
