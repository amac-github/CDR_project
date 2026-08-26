# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from setuptools import find_packages, setup

package_name = "uniciclo"

setup(
    name=package_name,
    version="2.4.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Alexandru Mina Amariei Cojocaru",
    maintainer_email="a.amarieicojocaru@gmail.com",
    description="Modello, controllori e figure dell'uniciclo usati nella presentazione.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "genera_risultati_presentazione = uniciclo.presentation_campaign:main",
        ]
    },
)
