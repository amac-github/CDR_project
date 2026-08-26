# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from setuptools import find_packages, setup

package_name = "scout_experiments"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Alex",
    maintainer_email="a.amarieicojocaru@gmail.com",
    description="Simulazioni Caracciolo e Trojnacki usate nella presentazione Scout Mini.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "genera_risultati_caracciolo = scout_experiments.caracciolo_presentation:main",
            "genera_risultati_trojnacki = scout_experiments.trojnacki_presentation:main",
            "final_comparison = scout_experiments.final_comparison:main",
        ]
    },
)
