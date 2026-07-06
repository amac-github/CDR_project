# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from setuptools import find_packages, setup

package_name = "scout_structural_analysis"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="alex",
    maintainer_email="a.amarieicojocaru@gmail.com",
    description="Structural-analysis tools for the Scout rover Caracciolo and Trojnacki branches.",
    license="Proprietary",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "structural_node = scout_structural_analysis.structural_node:main",
            "caracciolo_structural_plot_report = scout_structural_analysis.caracciolo_structural_plot_report:main",
            "caracciolo_identifiability_plot_report = scout_structural_analysis.caracciolo_identifiability_plot_report:main",
            "caracciolo_pc2_plot_report = scout_structural_analysis.caracciolo_pc2_plot_report:main",
            "trojnacki_structural_plot_report = scout_structural_analysis.trojnacki_structural_plot_report:main",
        ],
    },
)
