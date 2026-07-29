# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Nodo ROS 2 che calcola e salva l'analisi strutturale di Caracciolo."""

from .caracciolo import analyse_caracciolo
from .node_runner import run_analysis_node


def main() -> None:
    run_analysis_node(
        node_name="analisi_strutturale_caracciolo",
        model_label="Caracciolo",
        default_output="results/structural/caracciolo.json",
        analysis_function=analyse_caracciolo,
    )


if __name__ == "__main__":
    main()
