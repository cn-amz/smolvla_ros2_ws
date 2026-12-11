from glob import glob

from setuptools import find_packages, setup

package_name = "smolvla_policy_client"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="SmolVLA workspace",
    maintainer_email="maintainer@example.invalid",
    description="ROS 2 adapters for the existing SmolVLA edge controller.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "smolvla_policy_client = smolvla_policy_client.policy_node:main",
        ],
    },
)
