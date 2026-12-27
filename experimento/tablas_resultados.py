"""
Arma las tablas de resultados de la tesis/artículo a partir de la carpeta que genera analisis_descriptivo.py.
Creado por Claude el 23/12/2026. Python 3.12+, requiere pandas y openpyxl.

No calcula nada nuevo: solo ordena, redondea y da formato a lo que ya calculó el análisis, para que los
números de las tablas sean exactamente los del análisis.

Salidas (en la misma carpeta del análisis):
  Tablas_resultados.xlsx  una hoja por tabla, Times New Roman 11, con nota al pie
  tablas_resultados.md    las mismas tablas en markdown, para pegar en un borrador

Uso:
  python tablas_resultados.py --analisis C:\\tesis\\experimento\\analisis --metrica retrieval_accuracy
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side

NOMBRES = {
    "chunk_size": "Tamaño de fragmento (tokens)", "overlap": "Solapamiento (%)", "k_val": "k",
    "structural_type": "Tipo estructural", "university": "Universidad", "question_type": "Tipo de pregunta",
    "question_origin": "Origen de la pregunta",
    "retrieval_accuracy": "Acierto de recuperación", "retrieval_gold_coverage": "Cobertura del fragmento de referencia",
    "retrieval_reciprocal_rank": "Rango recíproco", "answer_correctness": "Corrección",
    "faithfulness_score": "Fidelidad", "abstention_correct": "Abstención correcta", "abstained": "Tasa de abstención",
    "cost_usd": "Costo por consulta (USD)", "latency_seconds": "Latencia (s)",
}
FACTORES = ["chunk_size", "overlap", "k_val"]
MODERADORES = ["structural_type", "university", "question_type"]
METRICAS = ["retrieval_accuracy", "retrieval_gold_coverage", "retrieval_reciprocal_rank", "answer_correctness",
            "faithfulness_score", "abstention_correct", "cost_usd"]


def fmt_p(p):
    if pd.isna(p):
        return "—"
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def coma(x, dec=3):
    if isinstance(x, str):
        return x.replace(".", ",")
    return "—" if pd.isna(x) else f"{x:.{dec}f}".replace(".", ",")


def tablas(carpeta: Path, metrica: str):
    rf = pd.read_csv(carpeta / "resumen_por_factor.csv")
    rc = pd.read_csv(carpeta / "resumen_por_configuracion.csv")
    cf = pd.read_csv(carpeta / "comparaciones_por_factor.csv")
    fp = pd.read_csv(carpeta / "frontera_pareto.csv")
    mets = [m for m in METRICAS if m in rf.columns]
    out = []

    # Tabla A: medias marginales por nivel de cada factor
    filas = []
    for f in FACTORES:
        for _, r in rf[rf["factor"] == f].iterrows():
            filas.append([NOMBRES[f], str(r["nivel"])] + [coma(r[m], 4 if m == "cost_usd" else 3) for m in mets])
    out.append(("Tabla_A_factores",
                "Medias marginales por nivel de cada factor (promediando los otros dos factores)",
                ["Factor", "Nivel"] + [NOMBRES[m] for m in mets], filas,
                "Cada media promedia las configuraciones que comparten ese nivel (9 por tamaño; 12 por solapamiento y por k). Acierto, cobertura y rango "
                "recíproco: solo consultas con soporte. Corrección: todas las consultas (sin soporte: 1 = se abstuvo). "
                "Fidelidad: solo respuestas no abstenidas. Abstención correcta: se abstuvo en sin soporte o respondió "
                "en con soporte."))

    # Tabla B: comparaciones de pares de niveles
    filas = [[NOMBRES.get(r["factor"], r["factor"]), f"{r['nivel_b']} − {r['nivel_a']}",
              coma(r["dif_media_b_menos_a"]), coma(r["ic90"]), fmt_p(r["p_diferencia_holm"]), fmt_p(r["p_tost_holm"]),
              r["conclusion"]] for _, r in cf.iterrows()]
    margen = coma(float(cf["margen"].iloc[0])) if len(cf) else "—"
    out.append(("Tabla_B_comparaciones", f"Comparaciones pareadas entre niveles de cada factor ({NOMBRES.get(metrica, metrica)})",
                ["Factor", "Contraste", "Diferencia media", "IC 90 %", "p diferencia (Holm)", "p TOST (Holm)", "Conclusión"],
                filas,
                f"Diferencias pareadas por consulta. Margen de equivalencia ±{margen}, fijado antes del análisis. "
                "Holm aplicado dentro de cada factor. IC 90 % corresponde al TOST con α = 0,05."))

    # Tabla C: moderadores
    filas = []
    for f in MODERADORES:
        for _, r in rf[rf["factor"] == f].iterrows():
            filas.append([NOMBRES[f], str(r["nivel"])] + [coma(r[m], 4 if m == "cost_usd" else 3) for m in mets])
    out.append(("Tabla_C_moderadores", "Resultados por tipo estructural, universidad y tipo de pregunta",
                ["Variable", "Nivel"] + [NOMBRES[m] for m in mets], filas,
                "Descriptivo. El tipo de pregunta está asociado al tipo estructural (todas las preguntas de fecha son "
                "tabulares); no interpretar estas filas como efectos independientes."))

    # Tabla D: las 10 mejores configuraciones y la frontera de Pareto
    ic = f"{metrica}_ic95"
    top = rc.sort_values(metrica, ascending=False).head(10)
    en_pareto = set(fp["config_id"])
    filas = [[r["config_id"], str(r["chunk_size"]), str(r["overlap"]), str(r["k_val"]), coma(r[metrica]),
              coma(r[ic]) if ic in rc.columns else "—", coma(r["cost_usd"], 4),
              "sí" if r["config_id"] in en_pareto else "no"] for _, r in top.iterrows()]
    out.append(("Tabla_D_configuraciones", f"Las 10 configuraciones con mayor {NOMBRES.get(metrica, metrica).lower()}",
                ["Configuración", "Tamaño", "Solapamiento", "k", NOMBRES.get(metrica, metrica), "IC 95 % (bootstrap)",
                 "Costo (USD)", "Frontera de Pareto"], filas,
                "IC 95 % por bootstrap por conglomerados (consulta). Frontera de Pareto: ninguna otra configuración es "
                "a la vez mejor en la métrica y más barata. El análisis entre configuraciones individuales es exploratorio."))
    return out


def escribir(out, carpeta: Path):
    wb = Workbook()
    wb.remove(wb.active)
    fino = Side(style="thin")
    md = []
    for nombre, titulo, cab, filas, nota in out:
        ws = wb.create_sheet(nombre[:31])
        ws["A1"] = titulo
        ws["A1"].font = Font(name="Times New Roman", size=11, italic=True)
        for j, c in enumerate(cab, 1):
            cel = ws.cell(row=3, column=j, value=c)
            cel.font = Font(name="Times New Roman", size=11, bold=True)
            cel.border = Border(top=fino, bottom=fino)
            cel.alignment = Alignment(wrap_text=True, vertical="center")
            ws.column_dimensions[cel.column_letter].width = max(12, min(30, len(c) + 2))
        for i, fila in enumerate(filas, 4):
            for j, v in enumerate(fila, 1):
                cel = ws.cell(row=i, column=j, value=v)
                cel.font = Font(name="Times New Roman", size=11)
                if i == 3 + len(filas):
                    cel.border = Border(bottom=fino)
        n = ws.cell(row=5 + len(filas), column=1, value="Nota. " + nota)
        n.font = Font(name="Times New Roman", size=10)
        md += [f"**{titulo}**", "", "| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
        md += ["| " + " | ".join(map(str, f)) + " |" for f in filas]
        md += ["", f"*Nota.* {nota}", ""]
    wb.save(carpeta / "Tablas_resultados.xlsx")
    (carpeta / "tablas_resultados.md").write_text("\n".join(md), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--analisis", required=True, help="carpeta de salida de analisis_descriptivo.py")
    ap.add_argument("--metrica", default="retrieval_accuracy")
    a = ap.parse_args(argv)
    carpeta = Path(a.analisis)
    out = tablas(carpeta, a.metrica)
    escribir(out, carpeta)
    print(f"Tablas escritas: {', '.join(o[0] for o in out)}")
    print(f"Archivos: {carpeta / 'Tablas_resultados.xlsx'} y {carpeta / 'tablas_resultados.md'}")


if __name__ == "__main__":
    main()
