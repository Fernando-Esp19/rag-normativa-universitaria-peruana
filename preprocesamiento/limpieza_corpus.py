#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
limpieza_corpus.py
==================

Preprocesamiento del corpus normativo para el experimento RAG
("Fragmentación y recuperación en sistemas RAG aplicados a la normativa
universitaria peruana", sección 4.3).

Qué hace, en orden:
  1. Lee cada .txt de la carpeta de entrada (extraído antes desde el PDF).
  2. Normaliza Unicode (NFC) y elimina caracteres invisibles o de control.
  3. Divide en páginas (si el texto trae saltos de página \\f) y elimina
     encabezados y pies de página repetidos y números de página aislados.
  4. Detecta tablas en texto plano y las convierte fila por fila,
     repitiendo el nombre de cada columna en cada fila.
  5. Une palabras cortadas con guion al final de línea y repara saltos de
     línea irregulares dentro de un párrafo, sin tocar títulos, capítulos,
     artículos, incisos ni filas de tabla.
  6. Guarda el texto limpio en UTF-8 (sin BOM, saltos de línea LF).
  7. Calcula la huella SHA-256 de cada archivo limpio y exporta:
       - sha256sums.txt   (formato compatible con `sha256sum -c`)
       - manifiesto.csv   (archivo, sha256, caracteres, tokens, cambios)
       - manifiesto.json  (parámetros, versiones y huella de este script)
  8. Imprime un resumen con caracteres y tokens estimados por documento.

Modo verificación (después de congelar el corpus):
    python limpieza_corpus.py --verificar
  recalcula las huellas y las compara con sha256sums.txt.

Dependencias: solo la biblioteca estándar. `tiktoken` es opcional; si no
está instalado, los tokens se estiman como caracteres / 4 y el resumen lo
indica.

AVISO METODOLÓGICO: las anotaciones de la tesis usan posiciones de
caracteres. Una vez congelado el corpus, NO se debe cambiar este script ni
sus parámetros: cualquier cambio altera el texto y las huellas. El
manifiesto guarda la huella de este archivo para poder comprobarlo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuración por defecto
# ---------------------------------------------------------------------------

DIR_ENTRADA_DEFECTO = Path("corpus_raw")
DIR_SALIDA_DEFECTO = Path("corpus_clean")

# Codificación de tiktoken para estimar tokens. OpenAI no documenta el
# tokenizador interno de file_search ni confirma cuál usa cada modelo nuevo,
# así que el conteo es una ESTIMACIÓN. Registrar el valor usado.
CODIFICACION_TOKENS_DEFECTO = "o200k_base"

# Una línea se considera encabezado o pie si aparece (tras normalizar sus
# números) en al menos esta fracción de las páginas.
UMBRAL_REPETICION_DEFECTO = 0.5

# Cuántas líneas del inicio y del final de cada página se revisan como
# posibles encabezados o pies. Los formatos institucionales (código,
# versión, fecha, página) suelen ocupar 4 o 5 líneas.
LINEAS_BORDE = 5

# Mínimo de filas (incluido el encabezado) para aceptar un bloque como tabla.
MIN_FILAS_TABLA = 3


# ---------------------------------------------------------------------------
# Patrones de estructura normativa (estas líneas nunca se eliminan ni se unen)
# ---------------------------------------------------------------------------

PATRON_ESTRUCTURA = re.compile(
    r"""^\s*(
        (ART[IÍ]CULO|Art[ií]culo|Art)\.?\s*(N[°º]\.?\s*)?\d+  # Artículo 15°.- / Art. 15 / Artículo. 1° / Artículo N° 3
      | (T[IÍ]TULO|T[ií]tulo)\s+[IVXLCDM\d]+        # TÍTULO II
      | (CAP[IÍ]TULO|Cap[ií]tulo)\s+[IVXLCDM\d]+    # CAPÍTULO III
      | (SECCI[OÓ]N|Secci[oó]n)\s+[IVXLCDM\d]+      # SECCIÓN I
      | (SUBCAP[IÍ]TULO|Subcap[ií]tulo)\s+[IVXLCDM\d]+
      | (DISPOSICI[OÓ]N(ES)?|Disposici[oó]n(es)?)\b # Disposiciones finales
      | (ANEXO|Anexo)\s*[IVXLCDM\d]*
      | (PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA|SEXTA|S[EÉ]PTIMA|OCTAVA|NOVENA|D[EÉ]CIMA)\b
    )""",
    re.VERBOSE,
)

# Incisos y listas: a) b) 1. 1) 1.1 - • ▪
PATRON_INCISO = re.compile(r"^\s*([a-zñ]\)|[a-zñ]\.|\d+(\.\d+)*[.)]|[-•▪●◦])\s+")

# Línea en mayúsculas (probable título) con al menos 4 letras.
PATRON_MAYUSCULAS = re.compile(r"^[^a-záéíóúñü]*[A-ZÁÉÍÓÚÑÜ]{4,}[^a-záéíóúñü]*$")

# Números de página aislados: "12", "- 12 -", "Página 12", "Pág. 12 de 40", "12/40"
PATRON_NUM_PAGINA = re.compile(
    r"^\s*(-\s*)?((p[aá]g(ina)?\.?|page)\s*)?\d{1,4}(\s*(de|/|of)\s*\d{1,4})?(\s*-)?\s*$",
    re.IGNORECASE,
)

# Separador de celdas: tabulador, barra vertical o dos o más espacios.
SEPARADOR_CELDAS = re.compile(r"\t+|\s*\|\s*|\s{2,}")

# Caracteres invisibles o problemáticos (texto oculto, artefactos de PDF).
INVISIBLES = {
    "​": "",  # espacio de ancho cero
    "‌": "",  # no unión de ancho cero
    "‍": "",  # unión de ancho cero
    "⁠": "",  # unión de palabra
    "﻿": "",  # BOM
    "­": "",  # guion suave
    " ": " ",  # espacio duro
    " ": " ",
    " ": " ",
}
LIGADURAS = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}


@dataclass
class Informe:
    """Registro de lo que se cambió en un documento."""

    archivo: str
    codificacion_origen: str = "utf-8"
    invisibles_eliminados: int = 0
    paginas: int = 1
    encabezados_pies_eliminados: int = 0
    numeros_pagina_eliminados: int = 0
    sellos_firma_eliminados: int = 0
    tablas_convertidas: int = 0
    filas_tabla: int = 0
    guiones_unidos: int = 0
    guiones_conservados: int = 0
    preliminares_eliminados: int = 0
    lineas_unidas: int = 0
    caracteres: int = 0
    tokens: int = 0
    sha256: str = ""
    avisos: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Lectura y normalización
# ---------------------------------------------------------------------------

def leer_texto(ruta: Path, informe: Informe) -> str:
    """Lee el archivo en UTF-8; si falla, prueba cp1252 y lo registra."""
    datos = ruta.read_bytes()
    try:
        return datos.decode("utf-8-sig")  # quita BOM si existe
    except UnicodeDecodeError:
        informe.codificacion_origen = "cp1252"
        informe.avisos.append("El archivo no era UTF-8 válido; se leyó como cp1252.")
        return datos.decode("cp1252", errors="replace")


def normalizar_unicode(texto: str, informe: Informe) -> str:
    """NFC + eliminación de invisibles y caracteres de control.

    Se usa NFC y no NFKC porque NFKC convierte el indicador ordinal "º" en
    "o" y alteraría la numeración de artículos ("Artículo 15º").
    """
    texto = unicodedata.normalize("NFC", texto)
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")

    for car, reemplazo in {**INVISIBLES, **LIGADURAS}.items():
        n = texto.count(car)
        if n:
            if car in INVISIBLES and INVISIBLES[car] == "":
                informe.invisibles_eliminados += n
            texto = texto.replace(car, reemplazo)

    # Viñetas de fuentes de símbolos (área de uso privado de Unicode, p. ej.
    # U+F0B7) al inicio de línea: se convierten en "•".
    texto, n_vin = re.subn(r"(?m)^([ \t]*)[\uf000-\uf0ff](?=[ \t])", "\\1•", texto)
    if n_vin:
        informe.avisos.append(f"Se normalizaron {n_vin} viñetas de fuente de símbolos a '•'.")
    # Los demás caracteres de uso privado (p. ej. casillas de formulario
    # U+F080) no tienen representación textual: se eliminan. (07/12/2026)
    texto, resto_pua = re.subn(r"[ \t]*[\ue000-\uf8ff]+", "", texto)
    if resto_pua:
        informe.avisos.append(f"Se eliminaron {resto_pua} grupos de caracteres de uso privado "
                              "(casillas o símbolos sin texto).")

    # Caracteres de control salvo salto de línea, tabulador y salto de página.
    limpio = []
    for car in texto:
        if unicodedata.category(car) == "Cc" and car not in "\n\t\f":
            informe.invisibles_eliminados += 1
            continue
        limpio.append(car)
    if informe.invisibles_eliminados:
        informe.avisos.append(
            f"Se eliminaron {informe.invisibles_eliminados} caracteres invisibles o de control: "
            "revisar el PDF por posible texto oculto."
        )
    return "".join(limpio)


# ---------------------------------------------------------------------------
# 2. Encabezados, pies y números de página
# ---------------------------------------------------------------------------

def clave_repeticion(linea: str) -> str:
    """Normaliza una línea para comparar encabezados entre páginas
    (sustituye números por # para que 'Página 3' y 'Página 4' coincidan)."""
    return re.sub(r"\d+", "#", linea.strip().lower())


def es_estructura(linea: str) -> bool:
    return bool(PATRON_ESTRUCTURA.match(linea))


def quitar_encabezados_y_pies(texto: str, informe: Informe, umbral: float) -> str:
    """Elimina líneas que se repiten en el borde de muchas páginas y los
    números de página aislados. Requiere saltos de página (\\f); sin ellos
    solo elimina números de página aislados."""
    paginas = texto.split("\f")
    informe.paginas = len(paginas)

    repetidas: set[str] = set()
    if len(paginas) >= 3:
        conteo: Counter = Counter()
        for pag in paginas:
            lineas = [l for l in pag.split("\n") if l.strip()]
            borde = lineas[:LINEAS_BORDE] + lineas[-LINEAS_BORDE:]
            conteo.update({clave_repeticion(l) for l in borde})
        minimo = max(2, int(len(paginas) * umbral))
        repetidas = {k for k, n in conteo.items() if n >= minimo}
    else:
        informe.avisos.append(
            "Sin saltos de página (\\f): no se detectaron encabezados ni pies repetidos; "
            "revisar a mano o extraer el PDF conservando los saltos de página."
        )

    salida = []
    for pag in paginas:
        lineas = pag.split("\n")
        no_vacias = [i for i, l in enumerate(lineas) if l.strip()]
        borde = set(no_vacias[:LINEAS_BORDE] + no_vacias[-LINEAS_BORDE:])
        for i, linea in enumerate(lineas):
            if es_estructura(linea):
                salida.append(linea)  # nunca se borra la estructura normativa
                continue
            if PATRON_NUM_PAGINA.match(linea):
                informe.numeros_pagina_eliminados += 1
                continue
            if i in borde and clave_repeticion(linea) in repetidas and linea.strip():
                informe.encabezados_pies_eliminados += 1
                continue
            salida.append(linea)
        salida.append("")  # el salto de página pasa a ser un salto de párrafo
    return "\n".join(salida)


# ---------------------------------------------------------------------------
# 3. Tablas
# ---------------------------------------------------------------------------

def celdas(linea: str) -> list[str]:
    partes = [p.strip() for p in SEPARADOR_CELDAS.split(linea.strip())]
    return [p for p in partes if p]


def convertir_tablas(texto: str, informe: Informe) -> str:
    """Detecta bloques de al menos MIN_FILAS_TABLA líneas consecutivas con el
    mismo número de celdas (dos o más) y los convierte en texto fila por
    fila: 'Columna A: valor; Columna B: valor.'

    Es una heurística: no resuelve celdas que ocupan varias líneas ni
    celdas combinadas. Cada tabla convertida queda registrada para revisión
    manual, como prevé la metodología.
    """
    lineas = texto.split("\n")
    salida: list[str] = []
    i = 0
    def candidata(l: str) -> int:
        """Número de celdas si la línea puede ser fila de tabla; 0 si no.
        Se descartan estructura normativa, incisos y viñetas (las viñetas
        con varios espacios se confundían con columnas)."""
        if not l.strip() or es_estructura(l) or PATRON_INCISO.match(l.strip()):
            return 0
        cs = celdas(l)
        if any(c in "●•▪◦-" for c in cs):
            return 0
        return len(cs) if SEPARADOR_CELDAS.search(l.strip()) else 0

    while i < len(lineas):
        linea = lineas[i]
        n = candidata(linea)
        if n >= 2:
            # Recorre las filas siguientes con el mismo número de celdas.
            # Se toleran líneas en blanco entre filas, porque la extracción
            # con layout suele intercalarlas.
            bloque = [linea]
            j = i + 1
            while j < len(lineas):
                k = j
                while k < len(lineas) and not lineas[k].strip():
                    k += 1
                if k < len(lineas) and candidata(lineas[k]) == n:
                    bloque.append(lineas[k])
                    j = k + 1
                else:
                    break
            if len(bloque) >= MIN_FILAS_TABLA:
                encabezado = celdas(bloque[0])
                informe.tablas_convertidas += 1
                for fila in bloque[1:]:
                    valores = celdas(fila)
                    pares = [f"{c}: {v}" for c, v in zip(encabezado, valores)]
                    salida.append("; ".join(pares) + ".")
                    informe.filas_tabla += 1
                salida.append("")
                i = j
                continue
        salida.append(linea)
        i += 1
    if informe.tablas_convertidas:
        informe.avisos.append(
            f"Se convirtieron {informe.tablas_convertidas} tablas ({informe.filas_tabla} filas): "
            "revisar que los encabezados se hayan asignado bien."
        )
    return "\n".join(salida)


# ---------------------------------------------------------------------------
# 4. Guiones de fin de línea y saltos de línea irregulares
# ---------------------------------------------------------------------------

def unir_guiones(texto: str, informe: Informe) -> str:
    """Une palabras cortadas con guion al final de línea.

    En español el guion puede ser de corte ('regla-/mento' -> 'reglamento')
    o parte de un compuesto ('académico-/administrativas' ->
    'académico-administrativas'). Para decidir, se busca en el propio
    documento si la forma con guion aparece escrita en una sola línea; si
    aparece, se conserva el guion. Si no, se trata como corte de sílaba.
    Solo actúa si la línea siguiente empieza en minúscula.
    """
    patron = re.compile(r"(\w+)-\n[ \t]*([a-záéíóúñü]\w*)")
    vocabulario = texto  # texto completo, para buscar las formas en línea

    def decidir(m: re.Match) -> str:
        izq, der = m.group(1), m.group(2)
        unida = izq + der
        # 1) Si la palabra unida aparece en el documento, era un corte.
        if re.search(rf"\b{re.escape(unida)}\b", vocabulario):
            informe.guiones_unidos += 1
            return unida
        # 2) Si la parte izquierda aparece con guion dentro de una línea
        #    (p. ej. "académico-administrativas"), es un compuesto.
        if re.search(rf"\b{re.escape(izq)}-[^\W\d_]", vocabulario):
            informe.guiones_conservados += 1
            return f"{izq}-{der}"
        # 3) En otro caso, se asume corte de sílaba.
        informe.guiones_unidos += 1
        return unida

    return patron.sub(decidir, texto)


def es_bloque_independiente(linea: str) -> bool:
    """Líneas que deben quedar solas: estructura, incisos, títulos en
    mayúsculas y filas de tabla ya convertidas."""
    s = linea.strip()
    return (
        es_estructura(s)
        or bool(PATRON_INCISO.match(s))
        or bool(PATRON_MAYUSCULAS.match(s))
        or (": " in s and s.endswith(".") and "; " in s)  # fila de tabla
    )


def es_encabezado(s: str) -> bool:
    """Línea que cierra su propio bloque aunque no termine en punto: títulos
    en mayúsculas, 'Artículo 15°.-' sin texto y encabezados de estructura
    sin texto normativo (p. ej. 'Art. 1° Finalidad', 'CAPÍTULO II')."""
    s = s.strip()
    return (
        bool(PATRON_MAYUSCULAS.match(s))
        or s.endswith(".-")
        or (es_estructura(s) and not re.search(r"\.-\s*\S", s) and len(s) <= 80)
    )


def continua(prev: str, sig: str) -> bool:
    """True si 'sig' continúa el párrafo de 'prev'."""
    prev, sig = prev.strip(), sig.strip()
    if not prev or not sig:
        return False
    if re.search(r"[.:;!?]$", prev) or es_encabezado(prev):
        return False
    if sig[0].islower():
        return True
    return not es_bloque_independiente(sig)


def reparar_saltos(texto: str, informe: Informe) -> str:
    """Une las líneas de un mismo párrafo, incluido el texto que sigue a un
    artículo o inciso cortado por un salto de línea o de página.

    Primero se quitan las líneas en blanco que la extracción con layout y
    los saltos de página intercalan dentro de un párrafo; después se unen
    las líneas que continúan la anterior. Títulos, encabezados de artículo,
    incisos y filas de tabla nunca se unen a la línea anterior.
    """
    crudas = [l.rstrip() for l in texto.split("\n")]
    lineas: list[str] = []
    for idx, l in enumerate(crudas):
        if not l.strip() and lineas and lineas[-1].strip():
            sig = next((x for x in crudas[idx + 1:] if x.strip()), "")
            if continua(lineas[-1], sig):
                continue  # blanco dentro de un párrafo: se descarta
        lineas.append(l)

    salida: list[str] = []
    for linea in lineas:
        if salida and continua(salida[-1], linea):
            salida[-1] = salida[-1].rstrip() + " " + linea.strip()
            informe.lineas_unidas += 1
        else:
            salida.append(linea)
    return "\n".join(salida)


PATRON_ARTICULO = re.compile(r"^\s*(ART[IÍ]CULO|Art[ií]culo|Art)\.?\s*(N[°º]\.?\s*)?[°º]?\s*\d+", re.IGNORECASE)


def recortar_preliminares(texto: str, informe: Informe) -> str:
    """Elimina la parte preliminar (carátula, control de cambios, índice)
    y deja el documento desde el primer título, capítulo o artículo que
    tiene un artículo en las líneas siguientes. Así se descarta el índice,
    cuyos títulos no van seguidos de artículos. Solo se aplica con
    --recortar-preliminares."""
    lineas = texto.split("\n")
    no_vacias = [i for i, l in enumerate(lineas) if l.strip()]
    encabezado = re.compile(r"^\s*(T[IÍ]TULO|CAP[IÍ]TULO|SECCI[OÓ]N)\s+[IVXLCDM\d]+\b", re.IGNORECASE)
    # Primer intento: el inicio es el último "TÍTULO I" o "CAPÍTULO I" (o 1,
    # ÚNICO, PRELIMINAR) antes del primer artículo. Los del índice quedan
    # antes y se descartan, y así no se pierde un Capítulo I que empieza con
    # base legal o definiciones en vez de artículos.
    primer_encabezado = re.compile(
        r"^\s*(T[IÍ]TULO|CAP[IÍ]TULO)\s+(I|1|[ÚU]NICO|PRELIMINAR)\b(?!\s*\.{3,})", re.IGNORECASE)
    pos_art = next((i for i in no_vacias if PATRON_ARTICULO.match(lineas[i])), None)
    if pos_art is not None:
        candidatos = [i for i in no_vacias if i < pos_art and primer_encabezado.match(lineas[i])
                      and not re.search(r"\.{4,}", lineas[i])]
        if candidatos:
            i = candidatos[-1]
            # Si justo encima está su "TÍTULO I", el inicio es el título.
            for j in reversed(candidatos[:-1]):
                entre = [k for k in no_vacias if j < k < i]
                if re.match(r"^\s*T[IÍ]TULO", lineas[j], re.IGNORECASE) and len(entre) <= 4:
                    i = j
                break
            if "\n".join(lineas[:i]).strip():
                eliminado = "\n".join(lineas[:i])
                informe.preliminares_eliminados = len(eliminado)
                informe.avisos.append(
                    f"Se recortó la parte preliminar ({len(eliminado)} caracteres antes de "
                    f"'{lineas[i].strip()[:40]}'): revisar que no tenga contenido normativo."
                )
            return "\n".join(lineas[i:])
    for pos, i in enumerate(no_vacias):
        # Las entradas del índice terminan en número de página ("... 45"), o su
        # línea siguiente sí: esas no cuentan como inicio del articulado.
        sig = lineas[no_vacias[pos + 1]] if pos + 1 < len(no_vacias) else ""
        # El número del propio encabezado ("CAPÍTULO 1", leído así por OCR)
        # no cuenta como número de página: se mira solo lo que va después.
        resto = encabezado.sub("", lineas[i], count=1)
        es_indice = re.search(r"\.{4,}", lineas[i]) or re.search(r"\s\d{1,3}\s*$", resto) or (
            not PATRON_ARTICULO.match(sig) and re.search(r"(\.{4,}|\s\d{1,3})\s*$", sig))
        if encabezado.match(lineas[i]) and not es_indice:
            siguientes = [lineas[j] for j in no_vacias[pos:pos + 8]]
            if any(PATRON_ARTICULO.match(s) for s in siguientes):
                if "\n".join(lineas[:i]).strip():
                    eliminado = "\n".join(lineas[:i])
                    informe.preliminares_eliminados = len(eliminado)
                    informe.avisos.append(
                        f"Se recortó la parte preliminar ({len(eliminado)} caracteres antes de "
                        f"'{lineas[i].strip()[:40]}'): revisar que no tenga contenido normativo."
                    )
                return "\n".join(lineas[i:])
    # Sin títulos ni capítulos: si es una resolución, se conserva desde la
    # parte resolutiva ("SE RESUELVE:"); se descartan vistos y considerandos.
    # (Regla agregada el 07/12/2026.)
    primero = re.compile(r"^\s*(ART[IÍ]CULO|Art[ií]culo|Art\.?)\s*(1|PRIMERO)\b", re.IGNORECASE)
    resuelve = re.compile(r"^\s*(SE\s+)?RESUELVE\s*:?\s*$", re.IGNORECASE)
    pos_res = next((i for i, l in enumerate(lineas) if resuelve.match(l)), None)
    pos_uno = next((i for i, l in enumerate(lineas) if primero.match(l)), None)
    if pos_res is not None and (pos_uno is None or pos_res < pos_uno):
        if pos_res > 0:
            informe.preliminares_eliminados = len("\n".join(lineas[:pos_res]))
            informe.avisos.append(
                f"Se recortaron vistos y considerandos ({informe.preliminares_eliminados} caracteres "
                f"antes de '{lineas[pos_res].strip()}'): revisar.")
        return "\n".join(lineas[pos_res:])
    for i, l in enumerate(lineas):
        if primero.match(l):
            if i > 0:
                informe.preliminares_eliminados = len("\n".join(lineas[:i]))
                informe.avisos.append("Se recortó la parte preliminar antes del artículo 1: revisar.")
            return "\n".join(lineas[i:])
    informe.avisos.append("No se encontró el inicio del articulado; no se recortó nada.")
    return texto


def compactar_espacios(texto: str) -> str:
    """Espacios múltiples -> uno; tres o más saltos -> uno en blanco."""
    texto = "\n".join(re.sub(r"[ \t]+", " ", l).strip() for l in texto.split("\n"))
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip() + "\n"


# ---------------------------------------------------------------------------
# 5. Conteo de tokens e integridad
# ---------------------------------------------------------------------------

def preparar_contador(nombre_codificacion: str):
    """Devuelve (función_de_conteo, descripción). Si tiktoken no está
    disponible, usa la aproximación caracteres / 4 y lo declara."""
    try:
        import tiktoken  # opcional

        cod = tiktoken.get_encoding(nombre_codificacion)
        version = getattr(tiktoken, "__version__", "desconocida")
        return (lambda t: len(cod.encode(t))), f"tiktoken {version}, {nombre_codificacion}"
    except Exception:
        return (lambda t: round(len(t) / 4)), "aproximación caracteres/4 (tiktoken no disponible)"


def sha256_bytes(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 6. Proceso por documento y por corpus
# ---------------------------------------------------------------------------

PATRON_FIRMA_INICIO = re.compile(r"^\s*Firmado digitalmente por\b")
PATRON_FIRMA_FECHA = re.compile(r"^\s*Fecha:\s*\d{2,4}[./-]\d{2}[./-]\d{2,4}\s+\d{1,2}:\d{2}(:\d{2})?\s*[-+]\d{2}:?\d{2}\s*$")
PATRON_FIRMA_SUELTA = re.compile(
    r"^\s*(Motivo:\s*(Soy el autor del documento|Doy V°\s*B°)\s*"
    r"|.{0,60}\bFAU\s+\d{11}\s*(soft|hard)?\s*"
    r"|(soft|hard)\s*)$")


def quitar_sellos_firma(texto: str, informe: Informe) -> str:
    """Elimina los sellos de firma digital que quedan como líneas propias:
    'Firmado digitalmente por ...', el nombre con 'FAU <RUC> soft/hard',
    'Motivo: Soy el autor del documento' y 'Fecha: ... -05:00'. Un bloque
    empieza en 'Firmado digitalmente por' y termina en su línea 'Fecha:'
    (a lo más 7 líneas cortas). No toca líneas largas: el texto normativo que
    quedó en la misma línea que un sello se revisa a mano."""
    lineas = texto.split("\n")
    salida: list[str] = []
    i = 0
    while i < len(lineas):
        l = lineas[i]
        if PATRON_FIRMA_INICIO.match(l) and len(l.strip()) <= 70:
            fin = None
            for j in range(i + 1, min(i + 8, len(lineas))):
                if len(lineas[j].strip()) > 70:
                    break
                if PATRON_FIRMA_FECHA.match(lineas[j]):
                    fin = j
                    break
            if fin is not None:
                informe.sellos_firma_eliminados += 1
                i = fin + 1
                continue
        if (PATRON_FIRMA_SUELTA.match(l) or PATRON_FIRMA_FECHA.match(l)) and l.strip():
            informe.sellos_firma_eliminados += 1
            i += 1
            continue
        salida.append(l)
        i += 1
    if informe.sellos_firma_eliminados:
        informe.avisos.append(
            f"Se eliminaron {informe.sellos_firma_eliminados} sellos o líneas de firma digital: "
            "revisar que no quede texto de firma pegado a líneas normativas.")
    return "\n".join(salida)


def limpiar_documento(texto: str, informe: Informe, umbral: float, recortar: bool = False) -> str:
    texto = normalizar_unicode(texto, informe)
    texto = quitar_sellos_firma(texto, informe)
    texto = quitar_encabezados_y_pies(texto, informe, umbral)
    texto = convertir_tablas(texto, informe)
    texto = unir_guiones(texto, informe)
    texto = reparar_saltos(texto, informe)
    if recortar:
        texto = recortar_preliminares(texto, informe)
    return compactar_espacios(texto)


def procesar_corpus(entrada: Path, salida: Path, codificacion_tokens: str, umbral: float,
                    recortar: bool = False) -> list[Informe]:
    archivos = sorted(entrada.glob("*.txt"))
    if not archivos:
        sys.exit(f"No hay archivos .txt en {entrada}")
    salida.mkdir(parents=True, exist_ok=True)
    contar, desc_tokens = preparar_contador(codificacion_tokens)

    informes: list[Informe] = []
    for ruta in archivos:
        inf = Informe(archivo=ruta.name)
        limpio = limpiar_documento(leer_texto(ruta, inf), inf, umbral, recortar)
        datos = limpio.encode("utf-8")  # UTF-8 sin BOM, saltos LF
        destino = salida / ruta.name
        destino.write_bytes(datos)
        inf.caracteres = len(limpio)
        inf.tokens = contar(limpio)
        inf.sha256 = sha256_bytes(datos)
        informes.append(inf)

    exportar_manifiesto(salida, informes, desc_tokens, codificacion_tokens, umbral, entrada, recortar)
    imprimir_resumen(informes, desc_tokens)
    return informes


def exportar_manifiesto(salida: Path, informes: list[Informe], desc_tokens: str,
                        codificacion_tokens: str, umbral: float, entrada: Path, recortar: bool = False) -> None:
    # sha256sums.txt: verificable con `sha256sum -c sha256sums.txt` dentro de la carpeta.
    with (salida / "sha256sums.txt").open("w", encoding="utf-8", newline="\n") as f:
        for inf in informes:
            f.write(f"{inf.sha256}  {inf.archivo}\n")

    with (salida / "manifiesto.csv").open("w", encoding="utf-8", newline="") as f:
        campos = [k for k in asdict(informes[0]) if k != "avisos"] + ["avisos"]
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for inf in informes:
            fila = asdict(inf)
            fila["avisos"] = " | ".join(inf.avisos)
            w.writerow(fila)

    meta = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "sha256_script": sha256_archivo(Path(__file__)),
        "python": platform.python_version(),
        "conteo_tokens": desc_tokens,
        "parametros": {
            "entrada": str(entrada),
            "codificacion_tokens": codificacion_tokens,
            "umbral_repeticion": umbral,
            "recortar_preliminares": recortar,
            "lineas_borde": LINEAS_BORDE,
            "min_filas_tabla": MIN_FILAS_TABLA,
            "normalizacion_unicode": "NFC",
        },
        "documentos": len(informes),
        "caracteres_totales": sum(i.caracteres for i in informes),
        "tokens_totales": sum(i.tokens for i in informes),
    }
    (salida / "manifiesto.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def imprimir_resumen(informes: list[Informe], desc_tokens: str) -> None:
    ancho = max(len(i.archivo) for i in informes)
    print(f"\nConteo de tokens: {desc_tokens}\n")
    print(f"{'Archivo':<{ancho}}  {'Caracteres':>11}  {'Tokens':>9}  {'Tablas':>6}  SHA-256 (inicio)")
    print("-" * (ancho + 52))
    for i in informes:
        print(f"{i.archivo:<{ancho}}  {i.caracteres:>11,}  {i.tokens:>9,}  {i.tablas_convertidas:>6}  {i.sha256[:16]}…")
    print("-" * (ancho + 52))
    print(f"{'TOTAL':<{ancho}}  {sum(i.caracteres for i in informes):>11,}  {sum(i.tokens for i in informes):>9,}")
    avisos = [(i.archivo, a) for i in informes for a in i.avisos]
    if avisos:
        print("\nAvisos para revisión manual:")
        for archivo, aviso in avisos:
            print(f"  - {archivo}: {aviso}")


# ---------------------------------------------------------------------------
# 7. Verificación del corpus congelado
# ---------------------------------------------------------------------------

def verificar(salida: Path) -> bool:
    lista = salida / "sha256sums.txt"
    if not lista.exists():
        sys.exit(f"No existe {lista}")
    correcto = True
    for linea in lista.read_text(encoding="utf-8").splitlines():
        esperado, nombre = linea.split("  ", 1)
        ruta = salida / nombre
        actual = sha256_archivo(ruta) if ruta.exists() else "FALTA"
        ok = actual == esperado
        correcto &= ok
        print(f"{'OK   ' if ok else 'ERROR'}  {nombre}")
    print("\nCorpus íntegro." if correcto else "\nATENCIÓN: hay archivos modificados o ausentes.")
    return correcto


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Limpieza y congelación del corpus normativo.")
    p.add_argument("--entrada", type=Path, default=DIR_ENTRADA_DEFECTO, help="Carpeta con los .txt extraídos.")
    p.add_argument("--salida", type=Path, default=DIR_SALIDA_DEFECTO, help="Carpeta del corpus limpio.")
    p.add_argument("--tokens", default=CODIFICACION_TOKENS_DEFECTO, help="Codificación de tiktoken.")
    p.add_argument("--umbral", type=float, default=UMBRAL_REPETICION_DEFECTO,
                   help="Fracción de páginas en que debe repetirse una línea para tratarla como encabezado o pie.")
    p.add_argument("--recortar-preliminares", action="store_true",
                   help="Eliminar carátula, control de cambios e índice antes del articulado.")
    p.add_argument("--verificar", action="store_true", help="Solo comprobar las huellas del corpus congelado.")
    a = p.parse_args()

    if a.verificar:
        sys.exit(0 if verificar(a.salida) else 1)
    procesar_corpus(a.entrada, a.salida, a.tokens, a.umbral, a.recortar_preliminares)


if __name__ == "__main__":
    main()
