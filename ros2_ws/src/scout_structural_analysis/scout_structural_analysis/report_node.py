# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""ROS 2 node that aggregates the three already-computed JSON results."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .io_utils import load_analysis_result

EXPECTED_MODELS = (
    "Uniciclo cinematico",
    "Caracciolo esteso",
    "Trojnacki completo a 14 stati",
)


# Estrae da una sezione del risultato il valore di rango già calcolato, gestendo in modo uniforme la struttura dei
# dizionari usati dalle diverse analisi prima di inserirlo nel report.
def _rank(value: int, dimension: int) -> str:
    return f"{int(value)}/{dimension}"


# Converte un valore booleano in una risposta testuale sintetica 'yes'/'no', usata per rendere leggibili nel report le
# conclusioni qualitative dei test strutturali.
def _yes_no(value: object) -> str:
    return "si" if bool(value) else "no"


# Costruisce il blocco Markdown relativo a un singolo modello, combinando nome, ranghi, proprietà verificate e note
# contenute nel risultato dell'analisi in una sezione pronta da concatenare al report finale.
def _section(result: dict[str, object], source_file: Path) -> list[str]:
    dimension = int(result["n_stati"])
    lines = [
        f"## {result['modello']}",
        "",
        f"- Nodo: `{result['generated_by']}`",
        f"- JSON: `{source_file.name}`",
        f"- Stati: `{dimension}`",
        f"- Uscita: `{result['uscita']}`",
        "- Metodi eseguiti:",
    ]
    for name, description in dict(result.get("metodi", {})).items():
        lines.append(f"  - **{name.replace('_', ' ')}**: {description}")

    lines.extend(
        [
            "",
            "| Punto | Accessibilita | Certificata | Controllabilita | Dimostrata | Osservabilita | Nota |",
            "|---|---:|:---:|---:|:---:|---:|---|",
        ]
    )
    for row in result["punti"]:
        lines.append(
            "| {point} | {access} | {access_ok} | {control} | {control_ok} | {observe} | {note} |".format(
                point=row["punto"],
                access=_rank(row["accessibilita_rank"], dimension),
                access_ok=_yes_no(row.get("accessibilita_certificata", row["accessibilita_rank"] == dimension)),
                control=_rank(row["controllabilita_rank"], dimension),
                control_ok=_yes_no(row.get("controllabilita_dimostrata", False)),
                observe=_rank(row["osservabilita_rank"], dimension),
                note=row.get("nota", ""),
            )
        )
    lines.append("")
    return lines


# Aggrega i risultati di uniciclo, Caracciolo e Trojnacki in un unico testo Markdown. Richiama `_section` per ciascun
# modello e organizza le conclusioni in una struttura omogenea, così le tre analisi possono essere confrontate nello
# stesso documento.
def build_report(input_files: list[Path]) -> str:
    """Build Markdown exclusively from the three JSON payloads."""
    results = [load_analysis_result(path) for path in input_files]
    by_model = {str(result["modello"]): (result, path) for result, path in zip(results, input_files)}
    if set(by_model) != set(EXPECTED_MODELS):
        raise ValueError(f"Modelli trovati: {sorted(by_model)}; attesi: {list(EXPECTED_MODELS)}")

    lines = [
        "# Analisi strutturale",
        "",
        "Il report e' generato soltanto dopo l'esecuzione dei tre nodi di analisi.",
        "Ogni rango proviene dal relativo JSON; questo aggregatore non esegue conti e non contiene risultati preimpostati.",
        "",
    ]
    for model in EXPECTED_MODELS:
        result, path = by_model[model]
        lines.extend(_section(result, path))
    return "\n".join(lines).rstrip() + "\n"


# Punto di ingresso del nodo ROS 2 one-shot che genera il report: legge i file JSON prodotti dalle analisi, costruisce
# il Markdown con `build_report`, salva il documento nella destinazione prevista e chiude correttamente il runtime ROS
# 2.
def main() -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.utilities import remove_ros_args

    parser = argparse.ArgumentParser(description="Unisce i tre JSON strutturali in un report Markdown.")
    parser.add_argument("--uniciclo", required=True)
    parser.add_argument("--caracciolo", required=True)
    parser.add_argument("--trojnacki", required=True)
    parser.add_argument("--output-file", default="results/analisi_strutturale.md")
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])

    rclpy.init(args=sys.argv)
    node = Node("genera_report_analisi_strutturale")
    try:
        sources = [Path(args.uniciclo), Path(args.caracciolo), Path(args.trojnacki)]
        destination = Path(args.output_file).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(build_report(sources), encoding="utf-8")
        node.get_logger().info(f"Report salvato in {destination}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
