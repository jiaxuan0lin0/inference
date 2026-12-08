from setuptools import find_packages, setup

package_name = "policy_node"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="The RunGrasp action server over inference.runtime.",
    license="BSD-3-Clause",
    entry_points={"console_scripts": ["policy_node = policy_node.policy_node:main"]},
)
