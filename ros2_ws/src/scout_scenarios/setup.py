# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from pathlib import Path

from setuptools import find_packages, setup

package_name = "scout_scenarios"
config_files = sorted(str(path) for path in Path("config").glob("*.yaml"))

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", config_files),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Alex",
    maintainer_email="a.amarieicojocaru@gmail.com",
    description="Riferimenti di postura, traiettoria e path usati nella presentazione.",
    license="Proprietary",
    entry_points={"console_scripts": []},
)
