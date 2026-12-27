"""
Construye la matriz de trazabilidad del experimento a partir de la data cruda.
Creado por Claude el 23/12/2026. Python 3.12+, sin dependencias externas.

Entrada:   experiment_raw_data*.csv  (salida de ejecutar_experimento.py; NO se modifica)
           banco_aprobado.csv, corpus congelado (.txt + manifiesto.csv)
           evaluaciones_juez.csv     (opcional; de evaluar_respuestas.py: fidelidad y corrección)
Salidas (en la carpeta de --salida):
  experiment_trace_matrix.csv      Una fila por FRAGMENTO recuperado (formato largo). Contiene las 20 columnas
                                   de la rúbrica + columnas de contexto. Cada fila se rastrea hasta el documento,
                                   su SHA-256 y la posición exacta del fragmento en el .txt congelado.
  experiment_generation_level.csv  Una fila por GENERACIÓN (22 680): métricas listas para el análisis estadístico.
  informe_depuracion.md            Qué se excluyó, por qué y cuántas filas; calidad de la ubicación de fragmentos.

Uso:
  python construir_matriz_trazabilidad.py --raiz C:\\tesis --cruda C:\\tesis\\experimento\\experiment_raw_data.csv
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

# Precios usados para cost_usd (USD). Fuente: página de precios de OpenAI, consultada el 21/12/2026.
# Verificar el día de la ejecución y actualizar si cambiaron.
PRECIO_ENTRADA_POR_MILLON = 0.20      # gpt-5.6-luna, tokens de entrada
PRECIO_SALIDA_POR_MILLON = 1.20       # gpt-5.6-luna, tokens de salida (incluye razonamiento)
PRECIO_BUSQUEDA = 2.50 / 1000         # file_search / vector_stores.search, por llamada
# En modo dos-fases una búsqueda sirve a 3 valores de k × 3 repeticiones = 9 generaciones.
GENERACIONES_POR_BUSQUEDA_DOS_FASES = 9

FRASE_ABSTENCION = "No encuentro esta información en la normativa disponible."

COLUMNAS_RUBRICA = [
    "config_id", "chunk_size", "overlap", "k_val", "question_id", "repetition_num",
    "source_doc_filename", "sha256_hash", "retrieved_chunk_text", "char_start_offset", "char_end_offset",
    "generated_response", "retrieval_accuracy", "faithfulness_score", "abstention_correct",
    "prompt_tokens", "completion_tokens", "latency_seconds", "cost_usd", "timestamp",
]
COLUMNAS_CONTEXTO = [
    "chunk_rank", "chunk_score", "chunk_locate_method", "chunk_overlaps_gold",
    "question_class", "structural_type", "university", "gold_doc_filename", "gold_char_start", "gold_char_end",
    "mode", "model", "response_id", "banco_sha256", "instructions_sha256",
]
COLUMNAS_GENERACION = [
    "config_id", "chunk_size", "overlap", "k_val", "question_id", "repetition_num", "question_class",
    "structural_type", "university", "gold_doc_filename", "gold_doc_tokens", "question_origin", "question_type", "n_chunks", "n_chunks_located",
    "retrieval_accuracy", "retrieval_rank_first_hit", "retrieval_reciprocal_rank", "retrieval_gold_coverage",
    "abstained", "abstention_correct", "faithfulness_score", "answer_correctness",
    "prompt_tokens", "completion_tokens", "reasoning_tokens", "file_search_calls", "latency_seconds",
    "latency_outlier", "cost_usd", "mode", "model", "timestamp", "run_order",
]


# ------------------------------------------------------------------------------------------------
# Ubicación de fragmentos en el texto congelado
# ------------------------------------------------------------------------------------------------
class TextoIndexado:
    """Texto del corpus con una versión de espacios normalizados y el mapa de posiciones al original."""

    def __init__(self, texto: str):
        self.texto = texto
        norm, mapa, previo_espacio = [], [], False
        for i, ch in enumerate(texto):
            if ch.isspace():
                if previo_espacio:
                    continue
                norm.append(" "); mapa.append(i); previo_espacio = True
            else:
                norm.append(ch); mapa.append(i); previo_espacio = False
        self.norm = "".join(norm)
        self.mapa = mapa


def normalizar_espacios(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def ubicar(fragmento: str, doc: TextoIndexado) -> tuple[int | None, int | None, str]:
    """Devuelve (inicio, fin, método). Métodos: exacto, exacto_multiple, espacios, anclas, no_ubicado."""
    if not fragmento:
        return None, None, "no_ubicado"
    i = doc.texto.find(fragmento)
    if i >= 0:
        metodo = "exacto_multiple" if doc.texto.find(fragmento, i + 1) >= 0 else "exacto"
        return i, i + len(fragmento), metodo
    fn = normalizar_espacios(fragmento)
    j = doc.norm.find(fn)
    if j >= 0 and fn:
        return doc.mapa[j], doc.mapa[j + len(fn) - 1] + 1, "espacios"
    if len(fn) >= 120:
        a, z = fn[:60], fn[-60:]
        ja = doc.norm.find(a)
        jz = doc.norm.find(z, ja + 1) if ja >= 0 else -1
        if ja >= 0 and jz >= 0 and (jz + 60 - ja) <= 1.5 * len(fn):
            return doc.mapa[ja], doc.mapa[jz + 59] + 1, "anclas"
    return None, None, "no_ubicado"


def solape(a0, a1, b0, b1) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def cobertura_union(intervalos: list[tuple[int, int]], g0: int, g1: int) -> float:
    """Fracción del pasaje de referencia cubierta por la unión de los fragmentos."""
    trozos = sorted((max(a, g0), min(b, g1)) for a, b in intervalos if solape(a, b, g0, g1) > 0)
    cubierto, fin = 0, g0
    for a, b in trozos:
        a = max(a, fin)
        if b > a:
            cubierto += b - a
            fin = b
    return round(cubierto / (g1 - g0), 4) if g1 > g0 else 0.0


def es_abstencion(respuesta: str) -> bool:
    def n(t):
        t = unicodedata.normalize("NFD", t.lower())
        return re.sub(r"\s+", " ", "".join(c for c in t if unicodedata.category(c) != "Mn")).strip()
    r = n(respuesta)
    return n(FRASE_ABSTENCION).rstrip(".") in r or r.startswith("no encuentro esta informacion")


def costo(fila: dict) -> float:
    pt = float(fila.get("prompt_tokens") or 0)
    ct = float(fila.get("completion_tokens") or 0)
    c = pt * PRECIO_ENTRADA_POR_MILLON / 1e6 + ct * PRECIO_SALIDA_POR_MILLON / 1e6
    if fila.get("mode") == "dos-fases":
        c += PRECIO_BUSQUEDA / GENERACIONES_POR_BUSQUEDA_DOS_FASES
    else:
        c += PRECIO_BUSQUEDA * float(fila.get("file_search_calls") or 0)
    return round(c, 8)


# ------------------------------------------------------------------------------------------------
# Programa principal
# ------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Matriz de trazabilidad del experimento RAG")
    ap.add_argument("--raiz", required=True, help="carpeta de la tesis (p. ej. C:\\tesis)")
    ap.add_argument("--cruda", required=True, help="CSV de data cruda de ejecutar_experimento.py")
    ap.add_argument("--juez", default=None, help="evaluaciones_juez.csv (opcional)")
    ap.add_argument("--salida", default=None, help="carpeta de salida (por defecto, la de --cruda)")
    a = ap.parse_args(argv)

    raiz = Path(a.raiz)
    cruda = Path(a.cruda)
    dest = Path(a.salida) if a.salida else cruda.parent
    dest.mkdir(parents=True, exist_ok=True)
    pref = cruda.stem.replace("experiment_raw_data", "").strip("_")
    pref = (pref + "_") if pref else ""
    corpus_dir = raiz / "corpus_congelado_v2_2026-12-14"

    # Corpus y huellas
    filas_manif = list(csv.DictReader(open(corpus_dir / "manifiesto.csv", encoding="utf-8-sig")))
    manif = {r["archivo"]: r["sha256"] for r in filas_manif}
    tokens_doc = {r["archivo"]: r.get("tokens", "") for r in filas_manif}
    docs: dict[str, TextoIndexado] = {}
    for nombre, sha in manif.items():
        b = (corpus_dir / nombre).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise SystemExit(f"SHA-256 distinto en {nombre}: el corpus cambió.")
        docs[nombre] = TextoIndexado(b.decode("utf-8"))

    # Banco (referencia)
    banco = {q["id"]: q for q in csv.DictReader(open(raiz / "banco_preguntas" / "banco_aprobado.csv", encoding="utf-8-sig"), delimiter=";")}

    # Juez (opcional)
    juez = {}
    if a.juez and Path(a.juez).exists():
        for j in csv.DictReader(open(a.juez, encoding="utf-8")):
            juez[(j["config_id"], j["question_id"], j["repetition_num"])] = j

    # 1) Depuración: última fila 'completed' por combinación
    total, errores, estados = 0, 0, Counter()
    ultima: dict[tuple, dict] = {}
    duplicadas = 0
    with open(cruda, encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            total += 1
            estados[fila.get("status") or "vacío"] += 1
            if fila.get("status") != "completed":
                errores += 1
                continue
            k = (fila["config_id"], fila["question_id"], fila["repetition_num"])
            if k in ultima:
                duplicadas += 1
            ultima[k] = fila
    configs = {k[0] for k in ultima}
    preguntas = {k[1] for k in ultima}
    reps = {k[2] for k in ultima}
    esperadas = len(configs) * len(preguntas) * len(reps)
    faltantes = esperadas - len(ultima)

    # Latencias atípicas (Q3 + 3·RIC), marcadas, no excluidas
    lat = sorted(float(r["latency_seconds"]) for r in ultima.values() if r.get("latency_seconds"))
    q1, q3 = (statistics.quantiles(lat, n=4)[0], statistics.quantiles(lat, n=4)[2]) if len(lat) >= 4 else (0, 0)
    umbral_lat = q3 + 3 * (q3 - q1)

    # 2) Matriz larga y nivel generación
    cache_ubic: dict[tuple, tuple] = {}
    metodos = Counter()
    vacias, sin_texto, k_excedido, respuestas_vacias = 0, 0, 0, 0
    f_larga = open(dest / f"{pref}experiment_trace_matrix.csv", "w", encoding="utf-8", newline="")
    f_gen = open(dest / f"{pref}experiment_generation_level.csv", "w", encoding="utf-8", newline="")
    wl = csv.DictWriter(f_larga, fieldnames=COLUMNAS_RUBRICA + COLUMNAS_CONTEXTO)
    wg = csv.DictWriter(f_gen, fieldnames=COLUMNAS_GENERACION)
    wl.writeheader(); wg.writeheader()
    filas_largas = 0

    for k in sorted(ultima, key=lambda x: int(ultima[x].get("run_order") or 0)):
        fila = ultima[k]
        q = banco.get(fila["question_id"])
        if q is None:
            continue
        con = q["clase"] == "con_soporte"
        gdoc = q["documento"] if con else ""
        g0, g1 = (int(q["inicio"]), int(q["fin"])) if con else (None, None)
        try:
            frs = json.loads(fila.get("retrieved_chunks") or "[]")
        except json.JSONDecodeError:
            frs = []
        if not frs:
            vacias += 1
        if len(frs) > int(fila["k_val"]):
            k_excedido += 1
        resp = fila.get("generated_response") or ""
        if not resp.strip():
            respuestas_vacias += 1

        ubicados, intervalos_gold, rank_hit = 0, [], None
        filas_frag = []
        for rank, fr in enumerate(frs, 1):
            nombre = fr.get("filename") or ""
            texto = fr.get("text") or ""
            if not texto:
                sin_texto += 1
            ck = (nombre, hashlib.md5(texto.encode("utf-8")).hexdigest())
            if ck not in cache_ubic:
                cache_ubic[ck] = ubicar(texto, docs[nombre]) if nombre in docs else (None, None, "documento_desconocido")
            s0, s1, met = cache_ubic[ck]
            metodos[met] += 1
            if s0 is not None:
                ubicados += 1
            sol = 0
            if con and s0 is not None and nombre == gdoc:
                sol = solape(s0, s1, g0, g1)
                if sol > 0:
                    intervalos_gold.append((s0, s1))
                    rank_hit = rank_hit or rank
            filas_frag.append((rank, fr, nombre, texto, s0, s1, met, sol))

        abst = es_abstencion(resp)
        acierto_abst = int(abst == (not con))
        acc = (1 if rank_hit else 0) if con else ""
        j = juez.get(k, {})
        c_usd = costo(fila)
        lat_v = float(fila.get("latency_seconds") or 0)
        comun = {
            "config_id": fila["config_id"], "chunk_size": fila["chunk_size"], "overlap": fila["overlap"],
            "k_val": fila["k_val"], "question_id": fila["question_id"], "repetition_num": fila["repetition_num"],
            "generated_response": resp, "retrieval_accuracy": acc,
            "faithfulness_score": j.get("faithfulness_score", ""), "abstention_correct": acierto_abst,
            "prompt_tokens": fila.get("prompt_tokens"), "completion_tokens": fila.get("completion_tokens"),
            "latency_seconds": fila.get("latency_seconds"), "cost_usd": c_usd, "timestamp": fila.get("timestamp"),
            "question_class": q["clase"], "structural_type": q.get("tipo_estructural", ""), "university": q["universidad"],
            "gold_doc_filename": gdoc, "gold_char_start": g0 if con else "", "gold_char_end": g1 if con else "",
            "mode": fila.get("mode") or "herramienta", "model": fila.get("model"), "response_id": fila.get("response_id"),
            "banco_sha256": fila.get("banco_sha256"), "instructions_sha256": fila.get("instructions_sha256"),
        }
        for rank, fr, nombre, texto, s0, s1, met, sol in filas_frag:
            wl.writerow({**comun, "source_doc_filename": nombre, "sha256_hash": manif.get(nombre, ""),
                         "retrieved_chunk_text": texto, "char_start_offset": "" if s0 is None else s0,
                         "char_end_offset": "" if s1 is None else s1, "chunk_rank": rank,
                         "chunk_score": fr.get("score"), "chunk_locate_method": met,
                         "chunk_overlaps_gold": (int(sol > 0) if con else "")})
            filas_largas += 1
        if not filas_frag:   # la generación queda registrada aunque no haya fragmentos
            wl.writerow({**comun, "source_doc_filename": "", "sha256_hash": "", "retrieved_chunk_text": "",
                         "char_start_offset": "", "char_end_offset": "", "chunk_rank": 0, "chunk_score": "",
                         "chunk_locate_method": "sin_fragmentos", "chunk_overlaps_gold": ""})
            filas_largas += 1
        wg.writerow({
            "config_id": fila["config_id"], "chunk_size": fila["chunk_size"], "overlap": fila["overlap"], "k_val": fila["k_val"],
            "question_id": fila["question_id"], "repetition_num": fila["repetition_num"], "question_class": q["clase"],
            "structural_type": q.get("tipo_estructural", ""), "university": q["universidad"], "gold_doc_filename": gdoc,
            "gold_doc_tokens": tokens_doc.get(gdoc, "") if con else "", "question_origin": q.get("origen", ""),
            "question_type": q.get("tipo_pregunta", ""), "n_chunks": len(frs), "n_chunks_located": ubicados, "retrieval_accuracy": acc,
            "retrieval_rank_first_hit": (rank_hit or "") if con else "",
            "retrieval_reciprocal_rank": (round(1 / rank_hit, 4) if rank_hit else 0) if con else "",
            "retrieval_gold_coverage": cobertura_union(intervalos_gold, g0, g1) if con else "",
            "abstained": int(abst), "abstention_correct": acierto_abst,
            "faithfulness_score": j.get("faithfulness_score", ""), "answer_correctness": j.get("answer_correctness", ""),
            "prompt_tokens": fila.get("prompt_tokens"), "completion_tokens": fila.get("completion_tokens"),
            "reasoning_tokens": fila.get("reasoning_tokens"), "file_search_calls": fila.get("file_search_calls"),
            "latency_seconds": fila.get("latency_seconds"), "latency_outlier": int(lat_v > umbral_lat) if umbral_lat else 0,
            "cost_usd": c_usd, "mode": fila.get("mode") or "herramienta", "model": fila.get("model"),
            "timestamp": fila.get("timestamp"), "run_order": fila.get("run_order"),
        })
    f_larga.close(); f_gen.close()

    # 3) Informe de depuración
    tot_fr = sum(v for m, v in metodos.items())
    ubic_ok = sum(v for m, v in metodos.items() if m in ("exacto", "exacto_multiple", "espacios", "anclas"))
    modelos = Counter(r.get("model") for r in ultima.values())
    bancos = Counter(r.get("banco_sha256") for r in ultima.values())
    lineas = [
        f"# Informe de depuración — {cruda.name}",
        f"Generado: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Filas",
        f"- Filas en la data cruda: {total}",
        f"- Estados: {dict(estados)}",
        f"- Excluidas por error o estado distinto de 'completed': {errores} (se conservan en la data cruda)",
        f"- Duplicadas completadas (se usó la última): {duplicadas}",
        f"- Combinaciones válidas: {len(ultima)} de {esperadas} esperadas "
        f"({len(configs)} configuraciones × {len(preguntas)} consultas × {len(reps)} repeticiones); faltan {faltantes}",
        "",
        "## Coherencia",
        f"- Generaciones sin fragmentos: {vacias}",
        f"- Generaciones con más fragmentos que k: {k_excedido}",
        f"- Respuestas vacías: {respuestas_vacias}",
        f"- Modelos: {dict(modelos)}",
        f"- SHA-256 del banco: {dict(bancos)}",
        f"- Latencias atípicas (> Q3 + 3·RIC = {umbral_lat:.2f} s): marcadas en latency_outlier, no excluidas",
        "",
        "## Ubicación de fragmentos en el corpus congelado",
        f"- Fragmentos: {tot_fr}; ubicados: {ubic_ok} ({(100*ubic_ok/tot_fr if tot_fr else 0):.1f} %)",
        f"- Por método: {dict(metodos)}",
        "- exacto: el texto aparece tal cual; espacios: aparece al normalizar espacios y saltos de línea;",
        "  anclas: se ubicó por el inicio y el final; no_ubicado: revisar a mano (la exactitud de recuperación",
        "  de esas filas puede estar subestimada).",
        "",
        "## Definiciones",
        "- retrieval_accuracy (solo con soporte): 1 si algún fragmento recuperado del documento de referencia",
        "  se superpone al menos en un carácter con el pasaje anotado [gold_char_start, gold_char_end).",
        "- retrieval_gold_coverage: fracción del pasaje cubierta por la unión de esos fragmentos.",
        "- abstention_correct: 1 si el sistema se abstuvo en una consulta sin soporte, o respondió",
        "  (no se abstuvo) en una consulta con soporte.",
        "- faithfulness_score y answer_correctness: vacíos hasta ejecutar evaluar_respuestas.py.",
        f"- cost_usd: entrada {PRECIO_ENTRADA_POR_MILLON} y salida {PRECIO_SALIDA_POR_MILLON} USD por millón de tokens;",
        f"  búsqueda {PRECIO_BUSQUEDA} USD (en dos-fases, repartida entre {GENERACIONES_POR_BUSQUEDA_DOS_FASES} generaciones).",
        "",
        f"Filas de la matriz larga: {filas_largas}",
    ]
    (dest / f"{pref}informe_depuracion.md").write_text("\n".join(lineas), encoding="utf-8")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
