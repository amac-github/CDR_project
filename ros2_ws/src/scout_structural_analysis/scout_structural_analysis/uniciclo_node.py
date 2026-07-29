# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Nodo ROS 2 che calcola e salva l'analisi strutturale dell'uniciclo."""

from .node_runner import run_analysis_node
from .uniciclo import analyse_uniciclo


def main() -> None:
    run_analysis_node(
        node_name="analisi_strutturale_uniciclo",
        model_label="uniciclo",
        default_output="results/structural/uniciclo.json",
        analysis_function=analyse_uniciclo,
    )


if __name__ == "__main__":
    main()
