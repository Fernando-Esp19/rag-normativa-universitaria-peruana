#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
descargar_corpus.py
===================

Descarga los PDF que marcaste como "incluir" en inventario_documentos.csv,
los guarda en la carpeta pdfs y completa en el inventario lo que se puede
medir de forma automática:

- archivo        nombre con el que se guardó el PDF
- fecha_descarga fecha y hora de la descarga (para la tabla del anexo)
- paginas        número de páginas
- texto_extraible "sí" o "no (escaneado)", según si pdfplumber obtiene texto
- sha256_pdf     huella del PDF descargado, para documentar qué versión usaste

No decide nada por ti: solo procesa las filas cuya columna "decision" diga
incluir (también acepta "sí", "si" o "x"). El tipo estructural, la vigencia y
la exclusión de duplicados los decides tú en el inventario.

Antes de modificar el inventario guarda una copia: inventario_documentos.bak.csv

Si una página bloquea la descarga automática (por ejemplo gob.pe), el script
no intenta saltarse el bloqueo: lo anota y tienes que descargar ese PDF a mano
en tu navegador y guardarlo en pdfs con el nombre que te indica.

Instalación (una sola vez):
    pip install pdfplumber

Uso:
    python descargar_corpus.py
    python descargar_corpus.py --inventario inventario_documentos.csv --salida pdfs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

try:
    import pdfplumber
except ImportError:
    sys.exit("Falta pdfplumber. Instálalo con:  pip install pdfplumber")

SI = {"incluir", "si", "sí", "x"}
COLUMNAS_NUEVAS = ["archivo", "fecha_descarga", "paginas", "texto_extraible", "sha256_pdf", "estado_descarga"]
MIN_CARACTERES_PAGINA = 20
PAUSA_SEGUNDOS = 2  # entre descargas, para no saturar los portales


def slug(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    t = re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_").lower()
    return t[:80] or "documento"


def nombre_archivo(fila: dict) -> str:
    base = fila.get("universidad", "") + "_" + (fila.get("resolucion") or fila.get("titulo", ""))
    return slug(base) + ".pdf"


def descargar(url: str, destino: Path) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (tesis; descarga de normativa publica)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            datos = r.read()
    except urllib.error.HTTPError as e:
        return f"error HTTP {e.code}: descárgalo a mano"
    except Exception as e:  # sin conexión, certificado, etc.
        return f"error: {e}"
    if not datos.startswith(b"%PDF"):
        return "no es un PDF (probablemente una página web): ábrelo en el navegador"
    destino.write_bytes(datos)
    return "descargado"


def medir(ruta: Path) -> tuple[int, str]:
    vacias = 0
    palabras = []
    with pdfplumber.open(ruta) as pdf:
        n = len(pdf.pages)
        for p in pdf.pages:
            t = (p.extract_text() or "").strip()
            if len(t) < MIN_CARACTERES_PAGINA:
                vacias += 1
            palabras.extend(t.split())
    if vacias == n:
        return n, "no (escaneado)"
    # Un escaneado con OCR suele dar letras sueltas ("U N I V E R S I D A D") o
    # símbolos sin sentido. Si más del 40 % de las "palabras" tiene un solo
    # carácter, se marca para que lo revises: ese texto alteraría la anotación.
    if palabras and sum(len(w) == 1 for w in palabras) / len(palabras) > 0.4:
        return n, "no (texto de OCR de mala calidad)"
    if vacias:
        return n, f"parcial ({vacias} págs. sin texto)"
    return n, "sí"


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_inventario(ruta: Path) -> tuple[list[str], list[dict]]:
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        lector = csv.DictReader(f, delimiter=";")
        columnas = list(lector.fieldnames or [])
        filas = list(lector)
    for c in COLUMNAS_NUEVAS:
        if c not in columnas:
            columnas.append(c)
    return columnas, filas


def guardar_inventario(ruta: Path, columnas: list[str], filas: list[dict]) -> None:
    with open(ruta, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def verificar(a) -> None:
    """Descarga a _verificacion las filas marcadas 'candidato' y anota si tienen texto."""
    if not a.inventario.exists():
        sys.exit(f"No encuentro {a.inventario}")
    columnas, filas = leer_inventario(a.inventario)
    candidatas = [f for f in filas if (f.get("decision") or "").strip().lower() == "candidato"]
    if not candidatas:
        sys.exit("Ninguna fila tiene 'candidato' en la columna decision.")
    tmp = Path("_verificacion")
    tmp.mkdir(exist_ok=True)
    shutil.copyfile(a.inventario, a.inventario.with_suffix(".bak.csv"))
    print(f"Verificando {len(candidatas)} candidatos...\n")
    for fila in candidatas:
        url = (fila.get("url") or "").strip()
        destino = tmp / (fila.get("archivo") or nombre_archivo(fila))
        estado = descargar(url, destino) if url and not destino.exists() else ("sin URL" if not url else "descargado")
        if destino.exists():
            try:
                n, texto = medir(destino)
                fila["paginas"], fila["texto_extraible"] = str(n), texto
            except Exception as e:
                estado += f"; no se pudo abrir: {e}"
        fila["estado_descarga"] = "verificación: " + estado
        print(f"- {fila.get('universidad',''):<6} {fila.get('titulo','')[:55]:<55} {fila.get('texto_extraible','') or estado}")
        time.sleep(PAUSA_SEGUNDOS)
    guardar_inventario(a.inventario, columnas, filas)
    print("\nListo. Cambia 'candidato' por 'incluir' o 'excluir' según el resultado. La carpeta _verificacion se puede borrar.")


def main() -> None:
    p = argparse.ArgumentParser(description="Descarga los PDF marcados como 'incluir' en el inventario.")
    p.add_argument("--inventario", type=Path, default=Path("inventario_documentos.csv"))
    p.add_argument("--salida", type=Path, default=Path("pdfs"))
    p.add_argument("--solo-verificar", action="store_true",
                   help="Revisa las filas con decision 'candidato': las descarga a una carpeta temporal "
                        "(_verificacion) y anota páginas y si tienen texto, sin pasarlas a pdfs.")
    a = p.parse_args()
    if a.solo_verificar:
        verificar(a)
        return

    if not a.inventario.exists():
        sys.exit(f"No encuentro {a.inventario}")
    with open(a.inventario, encoding="utf-8-sig", newline="") as f:
        lector = csv.DictReader(f, delimiter=";")
        columnas = list(lector.fieldnames or [])
        filas = list(lector)
    for c in COLUMNAS_NUEVAS:
        if c not in columnas:
            columnas.append(c)

    elegidas = [f for f in filas if (f.get("decision") or "").strip().lower() in SI]
    if not elegidas:
        sys.exit("Ninguna fila tiene 'incluir' en la columna decision. Márcalas en Excel y vuelve a correr el script.")

    a.salida.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.inventario, a.inventario.with_suffix(".bak.csv"))

    print(f"{len(elegidas)} documentos marcados para incluir.\n")
    for fila in elegidas:
        url = (fila.get("url") or "").strip()
        nombre = fila.get("archivo") or nombre_archivo(fila)
        destino = a.salida / nombre
        fila["archivo"] = nombre
        if destino.exists():
            estado = "ya estaba en pdfs"
        elif not url:
            estado = "sin URL: descárgalo a mano"
        else:
            estado = descargar(url, destino)
            if estado == "descargado":
                fila["fecha_descarga"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            time.sleep(PAUSA_SEGUNDOS)
        if destino.exists():
            try:
                n, texto = medir(destino)
                fila["paginas"], fila["texto_extraible"] = str(n), texto
            except Exception as e:
                estado += f"; no se pudo abrir el PDF: {e}"
            fila["sha256_pdf"] = sha256(destino)
        fila["estado_descarga"] = estado
        print(f"- {nombre:<60} {estado}")

    with open(a.inventario, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)

    pendientes = [f for f in elegidas if not (a.salida / f["archivo"]).exists()]
    print(f"\nInventario actualizado: {a.inventario} (copia en {a.inventario.with_suffix('.bak.csv').name})")
    if pendientes:
        print(f"Faltan {len(pendientes)} por descargar a mano. Guárdalos en {a.salida} con el nombre de la columna 'archivo'.")
    print("Siguiente paso: python extraer_pdf.py --entrada pdfs --salida corpus_raw --layout")


if __name__ == "__main__":
    main()
