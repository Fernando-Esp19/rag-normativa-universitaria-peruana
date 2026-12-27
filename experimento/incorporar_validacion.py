"""
Lee las plantillas de validación devueltas por las universidades y genera un informe de acciones.
Creado por Claude el 23/12/2026. Python 3.12+, requiere openpyxl.
NO modifica banco_aprobado.csv: las correcciones las decide y aplica el autor (con respaldo previo).

Uso:
  python incorporar_validacion.py --raiz C:\\tesis --carpeta C:\\tesis\\banco_preguntas\\validacion\\respuestas
  (en --carpeta van los Excel devueltos, con el nombre original: Validacion_banco_UNAC.xlsx, etc.)
Salidas en --carpeta:
  validacion_consolidada.csv   una fila por consulta con la opinión del revisor
  informe_validacion.md        cifras para la metodología y lista de consultas que requieren acción
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import openpyxl


def leer_hoja(ws, columnas):
    cab = [c.value for c in ws[1]]
    idx = {nombre: cab.index(nombre) for nombre in columnas if nombre in cab}
    for fila in ws.iter_rows(min_row=2, values_only=True):
        if fila and fila[idx.get("ID", 1)]:
            yield {k: (fila[i] if i < len(fila) else None) for k, i in idx.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--carpeta", required=True)
    a = ap.parse_args(argv)
    raiz, carpeta = Path(a.raiz), Path(a.carpeta)
    banco = {q["id"]: q for q in csv.DictReader(open(raiz / "banco_preguntas" / "banco_aprobado.csv", encoding="utf-8-sig"), delimiter=";")}

    filas, recibidas = [], []
    for u in ("UNAC", "UNI", "UNMSM"):
        p = carpeta / f"Validacion_banco_{u}.xlsx"
        if not p.exists():
            continue
        wb = openpyxl.load_workbook(p, data_only=True)
        recibidas.append(u)
        validador = wb["Instrucciones"]["A3"].value or ""
        for r in leer_hoja(wb["Con respuesta"], ["ID", "¿Correcta según el documento?", "¿Disposición vigente?", "Observación"]):
            filas.append({"universidad": u, "id": r["ID"], "clase": "con_soporte",
                          "correcta": (r.get("¿Correcta según el documento?") or "").strip(),
                          "vigente": (r.get("¿Disposición vigente?") or "").strip(),
                          "responde_documento": "", "observacion": (r.get("Observación") or "").strip(),
                          "validador": validador})
        for r in leer_hoja(wb["Sin respuesta"], ["ID", "¿Algún documento adjunto la responde?", "Observación (documento y artículo)"]):
            filas.append({"universidad": u, "id": r["ID"], "clase": "sin_soporte", "correcta": "", "vigente": "",
                          "responde_documento": (r.get("¿Algún documento adjunto la responde?") or "").strip(),
                          "observacion": (r.get("Observación (documento y artículo)") or "").strip(), "validador": validador})

    if not filas:
        raise SystemExit(f"No hay plantillas devueltas en {carpeta}")
    desconocidas = [f["id"] for f in filas if f["id"] not in banco]

    def accion(f):
        if f["clase"] == "con_soporte":
            if not f["correcta"] and not f["vigente"]:
                return "sin_respuesta"
            if f["correcta"] == "No" or f["vigente"] == "No":
                return "revisar: incorrecta o no vigente"
            if f["correcta"] == "Parcialmente":
                return "revisar: parcialmente correcta"
            if f["vigente"] == "No sé":
                return "revisar: vigencia incierta"
            return "confirmada" + (" (con observación)" if f["observacion"] else "")
        if not f["responde_documento"]:
            return "sin_respuesta"
        return "revisar: el revisor indica que sí tiene respuesta" if f["responde_documento"] == "Sí" else "confirmada"

    for f in filas:
        f["accion"] = accion(f)
    with open(carpeta / "validacion_consolidada.csv", "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)

    L = [f"# Informe de validación institucional", f"Generado: {datetime.now(timezone.utc).isoformat()}", "",
         f"Universidades que respondieron: {', '.join(recibidas)} ({len(recibidas)} de 3)", ""]
    for u in recibidas:
        fu = [f for f in filas if f["universidad"] == u]
        c = Counter(f["accion"].split(" (")[0] for f in fu)
        L.append(f"## {u} — {len(fu)} consultas")
        L += [f"- {k}: {v}" for k, v in sorted(c.items())]
        L.append("")
    acc = [f for f in filas if f["accion"].startswith("revisar") or f["accion"] == "sin_respuesta"]
    L.append(f"## Consultas que requieren acción ({len(acc)})")
    for f in acc:
        q = banco.get(f["id"], {})
        L.append(f"- **{f['id']}** ({f['universidad']}): {f['accion']}. Pregunta: {q.get('pregunta', '?')} "
                 f"Respuesta de referencia: {q.get('respuesta_referencia', '?').rstrip('.')}. Observación del revisor: {f['observacion'] or '—'}")
    if desconocidas:
        L += ["", f"IDs que no están en el banco (revisar la plantilla): {', '.join(desconocidas)}"]
    (carpeta / "informe_validacion.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
