# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from setuptools import find_packages, setup

package_name = "scout_structural_analysis"

setup(
    name=package_name,
    version="1.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Alex",
    maintainer_email="a.amarieicojocaru@gmail.com",
    description="Nodi ROS 2 per l'analisi strutturale dei tre modelli.",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "analisi_uniciclo = scout_structural_analysis.uniciclo_node:main",
            "analisi_caracciolo = scout_structural_analysis.caracciolo_node:main",
            "analisi_trojnacki = scout_structural_analysis.trojnacki_node:main",
            "genera_report_strutturale = scout_structural_analysis.report_node:main",
        ]
    },
)
