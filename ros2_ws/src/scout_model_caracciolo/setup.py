# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from setuptools import find_packages, setup

package_name = "scout_model_caracciolo"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/caracciolo_params.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Alexandru Mina Amariei Cojocaru",
    maintainer_email="a.amarieicojocaru@gmail.com",
    description="Modello dinamico Caracciolo usato nella presentazione Scout Mini.",
    license="Proprietary",
    entry_points={"console_scripts": []},
)
