#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extraer_pdf.py
==============

Convierte los reglamentos en PDF a archivos .txt (UTF-8) para luego
limpiarlos con limpieza_corpus.py.

- Usa una sola librería de Python, pdfplumber, como indica la metodología
  (sección 4.3): la versión usada queda registrada en extraccion.json.
- Separa cada página con el carácter de salto de página (\\f), que
  limpieza_corpus.py necesita para detectar encabezados y pies repetidos.
- Con --layout conserva la separación de columnas con espacios.
- Con --tablas (cambio del 07/12/2026) las tablas con líneas de cuadrícula
  se leen celda por celda con la función de tablas de pdfplumber
  (find_tables) y se escriben fila por fila, repitiendo el nombre de cada
  columna: "Columna A: valor; Columna B: valor." Así una celda de varias
  líneas no se mezcla con la celda vecina. El resto de la página se extrae
  como texto, en su orden vertical. Una tabla que sigue en la página
  siguiente sin repetir su encabezado toma el encabezado de la página
  anterior.
- Avisa si un PDF no tiene texto extraíble (probablemente escaneado),
  porque esos documentos se excluyen según los criterios de la tesis.

Instalación (una sola vez):
    pip install pdfplumber

Uso:
    python extraer_pdf.py --entrada pdfs --salida corpus_raw
    python extraer_pdf.py --entrada pdfs --salida corpus_raw --layout --tablas
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import pdfplumber
except ImportError:
    sys.exit("Falta pdfplumber. Instálalo con:  pip install pdfplumber")

# Si una página tiene menos caracteres que esto, se considera sin texto.
MIN_CARACTERES_PAGINA = 20



def es_firma(obj: dict) -> bool:
    """Carácter de un sello de firma digital (Firma Perú / ReFirma): el sello
    se dibuja en Helvetica de 5 puntos ("Firmado digitalmente por ... FAU ...
    Motivo: ... Fecha: ..."). No es texto normativo y se mezcla con él."""
    return (obj.get("object_type") == "char"
            and str(obj.get("fontname", "")).split("+")[-1] == "Helvetica"
            and abs(float(obj.get("size", 0)) - 5.0) < 0.05)


def limpiar_celda(c) -> str:
    """Una celda en una sola línea, sin espacios repetidos."""
    if c is None:
        return ""
    return re.sub(r"\s+", " ", str(c)).strip()


def fila_vacia(fila: list[str]) -> bool:
    return not any(fila)


def contenida(a: tuple, b: tuple, tol: float = 2.0) -> bool:
    """True si la caja a está dentro de la caja b."""
    return a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[2] <= b[2] + tol and a[3] <= b[3] + tol


def dentro(obj: dict, cajas: list[tuple]) -> bool:
    """True si el centro del objeto cae dentro de alguna tabla."""
    cx = (obj.get("x0", 0) + obj.get("x1", 0)) / 2
    cy = (obj.get("top", 0) + obj.get("bottom", 0)) / 2
    return any(x0 <= cx <= x1 and t <= cy <= b for (x0, t, x1, b) in cajas)


def ajustar(caja: tuple, pagina) -> tuple | None:
    """Recorta una caja a los límites de la página (algunas tablas o celdas
    se salen del borde y pdfplumber no permite recortar fuera de él)."""
    px0, ptop, px1, pbottom = pagina.bbox
    x0, top, x1, bottom = max(caja[0], px0), max(caja[1], ptop), min(caja[2], px1), min(caja[3], pbottom)
    if x1 - x0 < 1 or bottom - top < 1:
        return None
    return (x0, top, x1, bottom)


def leer_tabla(pagina, tabla) -> list[list[tuple]]:
    """Filas de la tabla; cada celda es (x0, x1, texto). El texto de cada celda
    se toma recortando la página a la celda, así entra todo lo que hay dentro
    de ella (también subtablas o celdas partidas por líneas internas)."""
    filas = []
    for fila in tabla.rows:
        celdas = []
        combinada = bool(fila.cells) and fila.cells[0] is None
        for caja in fila.cells:
            if caja is None:
                continue
            # within_bbox: solo los caracteres que caen enteros en la celda
            # (crop tomaría también letras sueltas de las celdas vecinas).
            caja_ok = ajustar(caja, pagina)
            texto = limpiar_celda(pagina.within_bbox(caja_ok).extract_text() or "") if caja_ok else ""
            celdas.append((caja[0], caja[2], texto))
        filas.append((combinada, celdas))
    return filas


def llenas(fila) -> list[tuple]:
    """Celdas con texto de una fila (acepta la fila con o sin su marca)."""
    if isinstance(fila, tuple) and len(fila) == 2 and isinstance(fila[0], bool):
        fila = fila[1]
    return [c for c in fila if c[2]]


def columna_de(x0: float, x1: float, columnas: list[list]) -> int:
    """Índice de la columna del encabezado que cubre el centro de la celda;
    si ninguna lo cubre, la más cercana."""
    cx = (x0 + x1) / 2
    for i, (a, b, _) in enumerate(columnas):
        if a - 1 <= cx <= b + 1:
            return i
    return min(range(len(columnas)), key=lambda i: abs((columnas[i][0] + columnas[i][1]) / 2 - cx))


def tabla_a_texto(filas: list, ancho_tabla: float, estado: dict, primera_de_pagina: bool,
                  forma: tuple = ()) -> list[str]:
    """Convierte la tabla en líneas 'Columna: valor; Columna: valor.'

    - Encabezado: la primera fila con dos o más celdas con texto; las filas
      siguientes con una sola celda con texto completan el nombre de la
      columna que tienen encima (encabezados en varias filas).
    - Cada celda se asigna a la columna del encabezado que tiene encima.
    - Una fila con una sola celda estrecha continúa la fila anterior (celda
      partida por líneas internas); si la celda ocupa casi todo el ancho, es un
      subtítulo y va como texto.
    - Si es la primera tabla de la página, la página anterior terminaba en
      tabla y la primera fila no repite el encabezado anterior, continúa esa
      tabla (con su encabezado), siempre que tenga la misma forma: igual número
      de columnas de la cuadrícula y los mismos bordes izquierdo y derecho.
      Si repite el encabezado, se usa y no se escribe como fila.
    - Una celda de la primera columna combinada con la de arriba toma el valor
      de la fila anterior (p. ej. el régimen o el semestre).
    """
    lineas: list[str] = []
    filas = [f for f in filas if llenas(f)]
    if not filas:
        return lineas

    previa = estado.get("ultima")
    k = next((i for i, f in enumerate(filas) if len(llenas(f)) >= 2), None)
    if k is None:  # ninguna fila con dos celdas: no es tabla de datos
        return [" ".join(c[2] for c in llenas(f)) for f in filas]

    encabezado_propio = [[a, b, t] for a, b, t in llenas(filas[k])]
    nombres_previos = [c[2] for c in previa["columnas"]] if previa else None
    misma_forma = bool(previa) and bool(forma) and previa.get("forma") is not None and (
        forma[0] == previa["forma"][0]
        and abs(forma[1] - previa["forma"][1]) < 5 and abs(forma[2] - previa["forma"][2]) < 5)
    sigue = (previa is not None and primera_de_pagina and misma_forma
             and previa.get("pagina") == estado["pagina"] - 1)
    if sigue and [c[2] for c in encabezado_propio] != nombres_previos:
        columnas = [list(c) for c in previa["columnas"]]
        inicio = 0
        estado["continuaciones"] += 1
    else:
        for f in filas[:k]:  # título de la tabla, encima del encabezado
            lineas.append(" ".join(c[2] for c in llenas(f)))
        columnas = encabezado_propio
        inicio = k + 1
        while inicio < len(filas) and len(llenas(filas[inicio])) == 1:
            a, b, t = llenas(filas[inicio])[0]
            if b - a > 0.8 * ancho_tabla:
                break  # subtítulo, no parte del encabezado
            i = columna_de(a, b, columnas)
            if t not in columnas[i][2]:  # una celda combinada repite su texto
                columnas[i][2] = (columnas[i][2] + " " + t).strip()
            inicio += 1

    nombres = [c[2] for c in columnas]
    registros: list[dict] = []
    for f in filas[inicio:]:
        combinada = f[0] if isinstance(f, tuple) else False
        cs = llenas(f)
        if [c[2] for c in cs] == nombres:
            continue  # encabezado repetido dentro de la tabla
        if len(cs) == 1 and cs[0][1] - cs[0][0] > 0.8 * ancho_tabla:
            registros.append({"_texto": cs[0][2]})
            continue
        if len(cs) == 1 and registros and "_texto" not in registros[-1]:
            i = columna_de(cs[0][0], cs[0][1], columnas)
            r = registros[-1]
            if cs[0][2] not in r.get(i, ""):
                r[i] = (r.get(i, "") + " " + cs[0][2]).strip()
            continue
        r: dict = {}
        for a, b, t in cs:
            i = columna_de(a, b, columnas)
            if t not in r.get(i, ""):
                r[i] = (r.get(i, "") + " " + t).strip()
        if combinada and 0 not in r and registros and 0 in registros[-1] and "_texto" not in registros[-1]:
            r[0] = registros[-1][0]
        registros.append(r)

    for r in registros:
        if "_texto" in r:
            lineas.append(r["_texto"])
            continue
        pares = []
        for i in sorted(r):
            nombre = columnas[i][2] or f"Columna {i + 1}"
            pares.append(f"{nombre}: {r[i]}")
        texto = "; ".join(pares)
        lineas.append(texto if texto.endswith(".") else texto + ".")
        estado["filas"] += 1
    estado["ultima"] = {"columnas": [tuple(c) for c in columnas], "pagina": estado["pagina"], "forma": forma}
    return lineas


def texto_pagina(pagina, layout: bool, usar_tablas: bool, estado: dict, quitar_firmas: bool = False) -> str:
    """Texto de una página. Con usar_tablas, las tablas van fila por fila.
    Con quitar_firmas, se omiten los sellos de firma digital (ver es_firma)."""
    if quitar_firmas:
        n = sum(1 for c in pagina.chars if es_firma(c))
        if n:
            estado["caracteres_firma"] = estado.get("caracteres_firma", 0) + n
            pagina = pagina.filter(lambda o: not es_firma(o))
    if not usar_tablas:
        return pagina.extract_text(layout=layout) or ""
    estado["pagina"] = estado.get("pagina", -1) + 1
    try:
        return _texto_pagina_con_tablas(pagina, layout, estado)
    except Exception as e:  # una tabla mal formada no debe tumbar el documento
        estado["paginas_sin_tablas"] = estado.get("paginas_sin_tablas", 0) + 1
        estado["ultima"] = None
        estado.setdefault("errores", []).append(f"pág. {estado['pagina'] + 1}: {e}")
        return pagina.extract_text(layout=layout) or ""


def _texto_pagina_con_tablas(pagina, layout: bool, estado: dict) -> str:
    """Parte de texto_pagina que lee las tablas (ver texto_pagina)."""

    encontradas = [t for t in pagina.find_tables() if len(t.rows) >= 2]
    # Una tabla dentro de otra se lee como parte de la de afuera.
    tablas = [t for t in encontradas
              if not any(o is not t and contenida(t.bbox, o.bbox) and o.bbox != t.bbox for o in encontradas)]
    if not tablas:
        estado["ultima"] = None
        return pagina.extract_text(layout=layout) or ""

    tablas.sort(key=lambda t: t.bbox[1])
    cajas = [t.bbox for t in tablas]
    base = pagina.filter(lambda o: not dentro(o, cajas))
    px0, ptop, px1, pbottom = pagina.bbox
    partes: list[str] = []
    y = ptop
    for t in tablas:
        x0, top, x1, bottom = t.bbox
        if top > y + 1:
            caja = ajustar((px0, y, px1, top), pagina)
            trozo = (base.crop(caja).extract_text(layout=layout) or "") if caja else ""
            if trozo.strip():
                partes.append(trozo)
        forma = (len(t.rows[0].cells), x0, x1)
        lineas = tabla_a_texto(leer_tabla(pagina, t), x1 - x0, estado, t is tablas[0], forma)
        if lineas:
            partes.append("\n".join(lineas))
            estado["tablas"] += 1
        y = max(y, bottom)
    if y < pbottom - 1:
        caja = ajustar((px0, y, px1, pbottom), pagina)
        trozo = (base.crop(caja).extract_text(layout=layout) or "") if caja else ""
        if trozo.strip():
            partes.append(trozo)
    return "\n\n".join(partes)


def extraer(ruta_pdf: Path, layout: bool, usar_tablas: bool, quitar_firmas: bool = False) -> tuple[str, int, int, dict]:
    """Devuelve (texto, número de páginas, páginas sin texto, conteo de tablas)."""
    paginas = []
    vacias = 0
    estado = {"ultima": None, "tablas": 0, "filas": 0, "continuaciones": 0}
    with pdfplumber.open(ruta_pdf) as pdf:
        for pagina in pdf.pages:
            texto = texto_pagina(pagina, layout, usar_tablas, estado, quitar_firmas)
            if len(texto.strip()) < MIN_CARACTERES_PAGINA:
                vacias += 1
            paginas.append(texto)
    conteo = {k: estado[k] for k in ("tablas", "filas", "continuaciones")}
    conteo["paginas_sin_tablas"] = estado.get("paginas_sin_tablas", 0)
    conteo["caracteres_firma"] = estado.get("caracteres_firma", 0)
    conteo["errores"] = estado.get("errores", [])
    return "\f".join(paginas), len(paginas), vacias, conteo


def main() -> None:
    p = argparse.ArgumentParser(description="Extrae texto de los PDF del corpus.")
    p.add_argument("--entrada", type=Path, required=True, help="Carpeta con los PDF.")
    p.add_argument("--salida", type=Path, required=True, help="Carpeta donde se guardan los .txt.")
    p.add_argument("--layout", action="store_true", help="Conservar columnas con espacios.")
    p.add_argument("--tablas", action="store_true",
                   help="Leer las tablas con cuadrícula celda por celda y escribirlas fila por fila.")
    p.add_argument("--quitar-firmas", action="store_true",
                   help="Omitir los sellos de firma digital (Helvetica de 5 pt).")
    a = p.parse_args()

    # En Windows "*.pdf" y "*.PDF" encuentran los mismos archivos; por eso se
    # filtra por extensión sin distinguir mayúsculas.
    pdfs = sorted(p for p in a.entrada.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdfs:
        sys.exit(f"No hay archivos PDF en {a.entrada}")
    a.salida.mkdir(parents=True, exist_ok=True)

    registro = []
    print(f"{'Archivo':<45} {'Páginas':>7} {'Sin texto':>9} {'Tablas':>6} {'Filas':>6}")
    for ruta in pdfs:
        try:
            texto, n, vacias, conteo = extraer(ruta, a.layout, a.tablas, a.quitar_firmas)
        except Exception as e:  # PDF dañado o protegido
            print(f"{ruta.name:<45}  ERROR: {e}")
            registro.append({"archivo": ruta.name, "error": str(e)})
            # Se deja el .txt vacío para que no se limpie un texto viejo de otra corrida.
            (a.salida / (ruta.stem + ".txt")).write_text("", encoding="utf-8", newline="\n")
            continue
        destino = a.salida / (ruta.stem + ".txt")
        destino.write_text(texto, encoding="utf-8", newline="\n")
        aviso = ""
        if vacias == n:
            aviso = "  <- sin texto extraíble: probablemente escaneado (excluir)"
        elif vacias:
            aviso = "  <- revisar: algunas páginas sin texto"
        if conteo["paginas_sin_tablas"]:
            aviso += f"  <- {conteo['paginas_sin_tablas']} págs. leídas sin tablas por un error"
        print(f"{ruta.name:<45} {n:>7} {vacias:>9} {conteo['tablas']:>6} {conteo['filas']:>6}{aviso}")
        registro.append({"archivo": ruta.name, "paginas": n, "paginas_sin_texto": vacias,
                         "tablas_leidas": conteo["tablas"], "filas_tabla": conteo["filas"],
                         "tablas_continuadas": conteo["continuaciones"],
                         "paginas_sin_tablas_por_error": conteo["paginas_sin_tablas"],
                         "caracteres_de_firma_omitidos": conteo["caracteres_firma"],
                         "errores_tablas": conteo["errores"][:20]})

    meta = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "libreria": f"pdfplumber {pdfplumber.__version__}",
        "python": platform.python_version(),
        "layout": a.layout,
        "tablas": a.tablas,
        "quitar_firmas": a.quitar_firmas,
        "documentos": registro,
    }
    (a.salida / "extraccion.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nListo. Textos en: {a.salida}  (registro en extraccion.json)")


if __name__ == "__main__":
    main()
