"""
Mide la proporción de tokens articulados, tabulares y procedimentales de cada documento del corpus congelado
y aplica la regla de predominio (tipo con más del 50 % de los tokens clasificados).
Creado por Claude el 23/12/2026. Python 3.12+. Usa tiktoken (o200k_base) si está instalado;
si no, aproxima 1 token ≈ 4 caracteres y lo indica en la salida.

Uso:
  python medir_predominio.py --raiz C:\\tesis
Salida: predominio_estructural.csv en la carpeta raíz (no se escribe nada en el corpus congelado).

Reglas de segmentación (heurísticas, línea por línea; deben describirse así en la metodología):
  ARTICULADO     Desde una línea que empieza con «Artículo N», «ARTÍCULO N» o «Art. N» hasta la siguiente
                 línea de ese tipo, o hasta un encabezado de TÍTULO/CAPÍTULO/DISPOSICIONES.
  TABULAR        Línea con dos o más pares «CAMPO: valor» separados por «;» (formato que produce la extracción
                 de tablas fila por fila).
  PROCEDIMENTAL  Línea con una ruta de navegación («→» o « > » entre palabras), o que empieza con «Paso N»,
                 o un ítem numerado o con viñeta (1. / 1.2. / a) / - / •) fuera de un bloque articulado.
  SIN CLASIFICAR Todo lo demás (párrafos de texto corrido, títulos, definiciones).
Las líneas de un bloque articulado cuentan como articuladas aunque tengan numeración interna.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

TIPO_ACTUAL = {  # clasificación vigente del inventario (corpus v2)
    "unac_reglamento_estudios.txt": "articulado", "unac_reglamento_grados_titulos.txt": "articulado",
    "uni_estatuto_2026.txt": "articulado", "uni_reglamento_matricula_antegrado.txt": "articulado",
    "unmsm_reglamento_matricula_2026.txt": "articulado", "unmsm_reglamento_tutoria.txt": "articulado",
    "unac_manual_sga_estudiantes_mn02.txt": "procedimental", "unac_manual_tramites_sga_mn06.txt": "procedimental",
    "unac_manual_pagos_mn11.txt": "procedimental", "uni_directiva_di001_documentos_normativos.txt": "procedimental",
    "uni_manual_usuario_sgc_mu001.txt": "procedimental", "unmsm_magprof_fdcp.txt": "procedimental",
    "unac_calendario_academico_2026.txt": "tabular", "uni_calendario_fc_2026_1.txt": "tabular",
    "uni_calendario_general_2026.txt": "tabular", "uni_cronograma_matricula_faua_2026_2.txt": "tabular",
    "unmsm_cronograma_fcf_2026_2.txt": "tabular", "unmsm_cronograma_pregrado_2026.txt": "tabular",
}

RE_ART = re.compile(r"^\s*(art[íi]culo|art\.)\s*\d+", re.I)
RE_CORTE = re.compile(r"^\s*(T[ÍI]TULO|CAP[ÍI]TULO|DISPOSICIONES?\s+(COMPLEMENTARIAS?|FINALES?|TRANSITORIAS?))\b")
RE_PAR = re.compile(r"(^|;\s*)[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑa-záéíóúñ0-9 º°./()\-]{0,80}:\s")
RE_RUTA = re.compile(r"→|\w\s>\s\w")
RE_ITEM = re.compile(r"^\s*(paso\s+\d+|\d+(\.\d+)*\.?\s|[a-z]\)\s|[-•✓]\s)", re.I)


def contador_tokens():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        return (lambda t: len(enc.encode(t))), "tiktoken o200k_base"
    except Exception:  # noqa: BLE001
        return (lambda t: max(1, round(len(t) / 4))), "APROXIMADO (1 token = 4 caracteres aprox.; instalar tiktoken)"


def clasificar_lineas(texto: str) -> list[tuple[str, str]]:
    salida, en_articulo = [], False
    for linea in texto.splitlines(keepends=True):
        s = linea.strip()
        if not s:
            salida.append(("vacia", linea)); continue
        if RE_ART.match(s):
            en_articulo = True
            salida.append(("articulado", linea)); continue
        if RE_CORTE.match(s):
            en_articulo = False
            salida.append(("sin_clasificar", linea)); continue
        if len(RE_PAR.findall(s)) >= 2 and ";" in s:
            en_articulo = False
            salida.append(("tabular", linea)); continue
        if en_articulo:
            salida.append(("articulado", linea)); continue
        if RE_RUTA.search(s) or RE_ITEM.match(s):
            salida.append(("procedimental", linea)); continue
        salida.append(("sin_clasificar", linea))
    return salida


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    a = ap.parse_args(argv)
    corpus = Path(a.raiz) / "corpus_congelado_v2_2026-12-14"
    contar, metodo = contador_tokens()
    filas = []
    for p in sorted(corpus.glob("*.txt")):
        if p.name in ("sha256sums.txt", "LEEME_CONGELADO.txt"):
            continue
        tok = {"articulado": 0, "tabular": 0, "procedimental": 0, "sin_clasificar": 0}
        for tipo, linea in clasificar_lineas(p.read_text(encoding="utf-8")):
            if tipo != "vacia":
                tok[tipo] += contar(linea)
        total = sum(tok.values())
        clasif = total - tok["sin_clasificar"]
        prop = {t: (tok[t] / clasif if clasif else 0) for t in ("articulado", "tabular", "procedimental")}
        mayor = max(prop, key=prop.get)
        asignado = mayor if prop[mayor] > 0.5 else "mixto"
        filas.append({
            "documento": p.name, "tokens_total": total, "tokens_clasificados": clasif,
            "pct_sin_clasificar": round(100 * tok["sin_clasificar"] / total, 1) if total else 0,
            **{f"pct_{t}": round(100 * prop[t], 1) for t in prop},
            "tipo_regla": asignado, "tipo_actual": TIPO_ACTUAL.get(p.name, "?"),
            "coincide": "sí" if asignado == TIPO_ACTUAL.get(p.name) else "NO",
            "conteo": metodo,
        })
    dest = Path(a.raiz) / "predominio_estructural.csv"
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
    print(f"Conteo de tokens: {metodo}\n")
    print(f"{'Documento':<46} {'art%':>6} {'tab%':>6} {'proc%':>6} {'s/c%':>6}  {'regla':<13} {'actual':<13} coincide")
    for r in filas:
        print(f"{r['documento']:<46} {r['pct_articulado']:>6} {r['pct_tabular']:>6} {r['pct_procedimental']:>6} "
              f"{r['pct_sin_clasificar']:>6}  {r['tipo_regla']:<13} {r['tipo_actual']:<13} {r['coincide']}")
    print(f"\nCoinciden {sum(r['coincide'] == 'sí' for r in filas)} de {len(filas)}. Archivo: {dest}")


if __name__ == "__main__":
    main()
