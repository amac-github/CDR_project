# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Funzione comune usata dai tre nodi ROS 2 di analisi strutturale."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import sys
from typing import Any

from .io_utils import save_analysis_result

AnalysisFunction = Callable[[], dict[str, Any]]


# Esegue un'analisi strutturale all'interno di un nodo ROS 2 one-shot: inizializza rclpy, crea il nodo con il nome
# richiesto, richiama la funzione di analisi, salva il risultato nel file indicato e chiude correttamente nodo e
# runtime ROS 2.
def run_analysis_node(
    *,
    node_name: str,
    model_label: str,
    default_output: str,
    analysis_function: AnalysisFunction,
) -> None:
    """Esegue i conti, salva il JSON e termina il nodo ROS 2."""

    import rclpy
    from rclpy.node import Node
    from rclpy.utilities import remove_ros_args

    parser = argparse.ArgumentParser(
        description=f"Calcola l'analisi strutturale del modello {model_label}."
    )
    parser.add_argument(
        "--output-file",
        default=default_output,
        help="File JSON in cui salvare i ranghi calcolati.",
    )
    arguments = parser.parse_args(remove_ros_args(args=sys.argv)[1:])

    rclpy.init(args=sys.argv)
    node = Node(node_name)
    try:
        node.get_logger().info(f"Avvio dei conti strutturali per {model_label}")
        result = analysis_function()
        destination = save_analysis_result(
            result,
            arguments.output_file,
            node_name=node_name,
        )
        node.get_logger().info(f"Risultato salvato in {destination}")
    except Exception as error:
        node.get_logger().error(f"Analisi strutturale fallita: {error}")
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()
