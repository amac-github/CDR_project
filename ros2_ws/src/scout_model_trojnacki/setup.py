# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from setuptools import find_packages, setup

package_name = "scout_model_trojnacki"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/trojnacki_parameters.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Alex",
    maintainer_email="a.amarieicojocaru@gmail.com",
    description="Modello Trojnacki a 14 stati usato nelle simulazioni della presentazione.",
    license="Proprietary",
)
