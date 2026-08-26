# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Nodo ROS 2 che calcola e salva l'analisi strutturale di Trojnacki."""

from .node_runner import run_analysis_node
from .trojnacki import analyse_trojnacki


# Punto di ingresso del nodo ROS 2 one-shot dedicato all'analisi strutturale Trojnacki. Prepara gli argomenti di
# esecuzione e delega al runner comune l'inizializzazione di rclpy, l'esecuzione di `analyse_trojnacki`, il
# salvataggio del risultato e la chiusura del nodo.
def main() -> None:
    run_analysis_node(
        node_name="analisi_strutturale_trojnacki",
        model_label="Trojnacki",
        default_output="results/structural/trojnacki.json",
        analysis_function=analyse_trojnacki,
    )


if __name__ == "__main__":
    main()
