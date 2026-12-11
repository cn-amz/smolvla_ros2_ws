from glob import glob

from setuptools import find_packages, setup


package_name = "smolvla_mujoco_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    package_data={package_name: ['assets/ycb_banana/*', 'assets/softbody/*']},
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
    description="Isolated MuJoCo fruit-scene bridge for SmolVLA ROS 2 control.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "smolvla_mujoco_bridge = smolvla_mujoco_bridge.bridge_node:main",
        ],
    },
)
