"""
Congela el banco de consultas: escribe banco_congelado.sha256 con la huella de banco_aprobado.csv.
Creado por Claude el 23/12/2026. Ejecutar SOLO cuando el banco esté definitivo (después de la validación
institucional y de aplicar las correcciones). ejecutar_experimento.py exige este archivo en la fase 'ejecutar'.

Uso:  python congelar_banco.py --raiz C:\\tesis
No sobrescribe un congelamiento previo: si el banco cambió, renombra a mano el archivo anterior
(p. ej. banco_congelado_v1.sha256) y deja constancia del motivo en la metodología.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    a = ap.parse_args(argv)
    carpeta = Path(a.raiz) / "banco_preguntas"
    banco = carpeta / "banco_aprobado.csv"
    destino = carpeta / "banco_congelado.sha256"
    if destino.exists():
        raise SystemExit(f"Ya existe {destino.name}: el banco ya fue congelado. No se sobrescribe.")
    filas = list(csv.DictReader(open(banco, encoding="utf-8-sig"), delimiter=";"))
    ids = [q["id"] for q in filas]
    clases = Counter(q["clase"] for q in filas)
    problemas = []
    if len(filas) != 210 or len(set(ids)) != 210:
        problemas.append(f"se esperaban 210 consultas con id único (hay {len(filas)}, {len(set(ids))} ids)")
    if clases.get("con_soporte") != 180 or clases.get("sin_soporte") != 30:
        problemas.append(f"clases: {dict(clases)}")
    if any(q["estado"] != "aprobada" for q in filas):
        problemas.append("hay consultas con estado distinto de 'aprobada'")
    if problemas:
        raise SystemExit("No se congela: " + "; ".join(problemas))
    sha = hashlib.sha256(banco.read_bytes()).hexdigest()
    momento = datetime.now(timezone.utc).isoformat()
    destino.write_text(f"{sha}  banco_aprobado.csv\n# congelado {momento}; 210 consultas (180 con soporte, 30 sin soporte)\n",
                       encoding="utf-8")
    print(f"Banco congelado.\nSHA-256: {sha}\nFecha (UTC): {momento}\nArchivo: {destino}")


if __name__ == "__main__":
    main()
