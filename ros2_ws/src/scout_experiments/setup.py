# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

from setuptools import find_packages, setup

package_name = 'scout_experiments'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='alex',
    maintainer_email='a.amarieicojocaru@gmail.com',
    description='Closed-loop simulation, controller reports, and integrated analysis pipelines for the Scout rover project.',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'closed_loop_simulation_caracciolo = scout_experiments.closed_loop_simulation_caracciolo:main',
            'closed_loop_simulation_trojnacki = scout_experiments.closed_loop_simulation_trojnacki:main',
            'closed_loop_report_trojnacki = scout_experiments.closed_loop_report_trojnacki:main',
            'trojnacki_structural_control_report = scout_experiments.trojnacki_structural_control_report:main',
            'trojnacki_robustness_report = scout_experiments.trojnacki_robustness_report:main',
            'pc1_identifiability_sweep_trojnacki = scout_experiments.pc1_identifiability_sweep_trojnacki:main',
            'pc2_tracking_gain_sweep_trojnacki = scout_experiments.pc2_tracking_gain_sweep_trojnacki:main',
            'computed_torque_report_caracciolo = scout_experiments.computed_torque_report_caracciolo:main',
            'joint_pd_report_caracciolo = scout_experiments.joint_pd_report_caracciolo:main',
            'backstepping_report_caracciolo = scout_experiments.backstepping_report_caracciolo:main',
            'adaptive_report_caracciolo = scout_experiments.adaptive_report_caracciolo:main',
            'feedback_linearization_report_caracciolo = scout_experiments.feedback_linearization_report_caracciolo:main',
            'caracciolo_zero_dynamics_report = scout_experiments.caracciolo_zero_dynamics_report:main',
            'caracciolo_observability_gramian_report = scout_experiments.caracciolo_observability_gramian_report:main',
            'caracciolo_controllability_report = scout_experiments.caracciolo_controllability_report:main',
            'caracciolo_identification_report = scout_experiments.caracciolo_identification_report:main',
            'caracciolo_real_rover_report = scout_experiments.caracciolo_real_rover_report:main',
            'caracciolo_real_rover_identification_report = scout_experiments.caracciolo_real_rover_identification_report:main',
            'caracciolo_structural_control_report = scout_experiments.caracciolo_structural_control_report:main',
            'caracciolo_final_integrated_report = scout_experiments.caracciolo_final_integrated_report:main',
        ],
    },
)
