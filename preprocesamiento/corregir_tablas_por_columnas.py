"""Extracción por columnas de tablas que find_tables de pdfplumber lee mal.

Generaliza corregir_tabla_fcf.py (07/12/2026) para varios documentos; con la
configuración "unmsm_cronograma_fcf_2026_2" produce exactamente la misma salida.

Motivo: tablas con celdas combinadas y resaltados de color, en las que
find_tables pega columnas, parte filas o pierde texto. Aquí las filas se
delimitan con las líneas horizontales que cruzan la primera columna y cada
celda se lee por su columna fija (caracteres cuyo centro cae en la celda).

Uso (lo llama procesar_corpus.bat después de extraer_pdf.py):
    python corregir_tablas_por_columnas.py --entrada pdfs --salida corpus_raw

Sobrescribe en corpus_raw el .txt de cada documento configurado.
Creado por Claude el 14/12/2026.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pdfplumber

# Parámetros medidos en cada PDF (en puntos).
#  columnas: límites x de cada columna.
#  borde_x0_max / borde_x1_min: una línea horizontal es borde de fila si
#      empieza antes de x0_max y termina después de x1_min (cruza la 1.ª columna).
#  margen_inferior: se ignoran líneas a menos de esta distancia del pie.
#  fusion_col2_col3: si no hay línea vertical entre las columnas 2 y 3, la
#      celda está combinada y su texto va a la columna 2.
CONFIG = {
    "unmsm_cronograma_fcf_2026_2": dict(
        columnas=[(71, 184.5), (184.5, 305), (305, 553)],
        borde_x0_max=80, borde_x1_min=180, margen_inferior=60, fusion_col2_col3=True),
    "uni_cronograma_matricula_faua_2026_2": dict(
        columnas=[(43, 142), (142, 234), (234, 730), (730, 808)],
        borde_x0_max=50, borde_x1_min=140, margen_inferior=40, fusion_col2_col3=False),
    # Calendario general UNI 2026 (RR 3678-2025-UNI): find_tables unía la fila
    # "CIERRE DE CICLO" con la anterior y perdía celdas. Las páginas 5 y 6
    # tienen la última línea vertical más a la izquierda (383 y 560).
    "uni_calendario_general_2026": dict(
        columnas=[(49, 71.5), (71.5, 199), (199, 234.5), (234.5, 397.5), (397.5, 577)],
        columnas_por_pagina={4: [(49, 71.5), (71.5, 199), (199, 234.5), (234.5, 383.5), (383.5, 562)],
                             5: [(49, 71.5), (71.5, 199), (199, 234.5), (234.5, 383.5), (383.5, 562)]},
        borde_x0_max=52, borde_x1_min=69, margen_inferior=40, fusion_col2_col3=False,
        # Algunas celdas tienen líneas internas: una franja sin número (Nº)
        # es continuación de la fila anterior.
        unir_sin_primera_columna=True,
        # Las filas resaltadas tienen rectángulos de color que pdfplumber
        # también cuenta como bordes; aquí solo cuentan los bordes finos
        # (rectángulos de menos de 1 pt de alto).
        solo_bordes_finos=True),
}


def es_firma(obj: dict) -> bool:
    return (obj.get("object_type") == "char"
            and str(obj.get("fontname", "")).split("+")[-1] == "Helvetica"
            and abs(float(obj.get("size", 0)) - 5.0) < 0.05)


def limpiar(t: str | None) -> str:
    return re.sub(r"\s+", " ", (t or "").replace("\n", " ")).strip()


def limites_filas(pagina, cfg) -> list[float]:
    """Líneas horizontales que cruzan la primera columna = bordes de fila."""
    if cfg.get("solo_bordes_finos"):
        ys = sorted(r["top"] for r in pagina.rects
                    if r["height"] < 1 and r["x0"] < cfg["borde_x0_max"]
                    and r["x1"] > cfg["borde_x1_min"]
                    and r["top"] < pagina.height - cfg["margen_inferior"])
        unidos: list[float] = []
        for y in ys:
            if not unidos or y - unidos[-1] > 3:
                unidos.append(y)
        return unidos
    ys = sorted(e["top"] for e in pagina.edges
                if e["orientation"] == "h" and e["x0"] < cfg["borde_x0_max"]
                and e["x1"] > cfg["borde_x1_min"]
                and e["top"] < pagina.height - cfg["margen_inferior"])
    unidos: list[float] = []
    for y in ys:
        if not unidos or y - unidos[-1] > 3:
            unidos.append(y)
    return unidos


def celda(pagina, x0, x1, y0, y1) -> str:
    """Texto de los caracteres cuyo centro cae dentro de la celda."""
    def adentro(o):
        if o.get("object_type") != "char":
            return False
        cx = (o["x0"] + o["x1"]) / 2
        cy = (o["top"] + o["bottom"]) / 2
        return x0 <= cx < x1 and y0 <= cy < y1
    return limpiar(pagina.filter(adentro).extract_text())


def hay_division(pagina, x: float, y0: float, y1: float) -> bool:
    """¿Hay una línea vertical en x que cruce el centro de la fila?"""
    medio = (y0 + y1) / 2
    return any(e["orientation"] == "v" and abs(e["x0"] - x) < 2
               and e["top"] <= medio <= e["bottom"] for e in pagina.edges)


def procesar(nombre: str, cfg: dict, entrada: Path, salida: Path) -> None:
    COLUMNAS = cfg["columnas"]
    ruta = entrada / f"{nombre}.pdf"
    if not ruta.exists():
        print(f"{nombre}.pdf: no está en {entrada}; se omite.")
        return
    paginas_txt: list[str] = []
    encabezados: list[str] | None = None
    n_filas = 0
    with pdfplumber.open(ruta) as pdf:
        for n_pag, pagina in enumerate(pdf.pages):
            COLUMNAS = cfg.get("columnas_por_pagina", {}).get(n_pag, cfg["columnas"])
            pagina = pagina.filter(lambda o: not es_firma(o))
            ys = limites_filas(pagina, cfg)
            partes: list[str] = []
            if not ys:
                partes.append(pagina.extract_text(layout=True) or "")
                paginas_txt.append("\n".join(partes))
                continue
            arriba = pagina.within_bbox((0, 0, pagina.width, ys[0]))
            partes.append(arriba.extract_text(layout=True) or "")
            filas: list[str] = []
            celdas_filas: list[list[str]] = []
            for y0, y1 in zip(ys, ys[1:]):
                valores = [celda(pagina, a, b, y0, y1) for a, b in COLUMNAS]
                # Celda combinada (fecha que ocupa las columnas 2 y 3).
                if (cfg["fusion_col2_col3"] and encabezados is not None
                        and not hay_division(pagina, COLUMNAS[1][1], y0, y1)):
                    valores = [valores[0], celda(pagina, COLUMNAS[1][0], COLUMNAS[2][1], y0, y1), ""]
                if not any(valores):
                    continue
                if encabezados is None:
                    encabezados = valores
                    continue
                if valores == encabezados:  # encabezado repetido en otra página
                    continue
                if cfg.get("unir_sin_primera_columna") and not valores[0] and celdas_filas:
                    previa = celdas_filas[-1]
                    for i, v in enumerate(valores):
                        if v:
                            previa[i] = f"{previa[i]} {v}".strip()
                    continue
                celdas_filas.append(valores)
            for valores in celdas_filas:
                pares = [f"{h}: {v}" for h, v in zip(encabezados, valores) if v]
                filas.append("; ".join(pares) + ("" if pares[-1].endswith(".") else "."))
                n_filas += 1
            partes.append("")
            partes.extend(filas)
            partes.append("")
            abajo = pagina.within_bbox((0, ys[-1], pagina.width, pagina.height))
            partes.append(abajo.extract_text(layout=True) or "")
            paginas_txt.append("\n".join(partes))
    destino = salida / f"{nombre}.txt"
    destino.write_text("\f".join(paginas_txt), encoding="utf-8")
    print(f"{destino.name}: {n_filas} filas extraídas por columnas.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", type=Path, default=Path("pdfs"))
    ap.add_argument("--salida", type=Path, default=Path("corpus_raw"))
    args = ap.parse_args()
    for nombre, cfg in CONFIG.items():
        procesar(nombre, cfg, args.entrada, args.salida)


if __name__ == "__main__":
    main()
