"""
Ejecución del experimento factorial 4 × 3 × 3 (tamaño de fragmento × solapamiento × k)
Tesis: "Fragmentación y recuperación en sistemas RAG aplicados a la normativa universitaria peruana"

Creado por Claude el 21/12/2026. Versión 2 del 23/12/2026: modo de dos fases, detención si no hay saldo,
simulador con fragmentos reales del corpus. Python 3.12+, librería oficial `openai`.

Fases (se ejecutan por separado, en este orden):
  python ejecutar_experimento.py verificar          # comprueba SHA-256 del corpus y el banco; no llama a la API
  python ejecutar_experimento.py crear-almacenes    # sube los 18 .txt y crea los 12 almacenes vectoriales
  python ejecutar_experimento.py recuperar          # SOLO modo dos-fases: 12 × 210 = 2 520 búsquedas, k = 10
  python ejecutar_experimento.py piloto             # pocas llamadas reales para medir tokens, latencia y costo
  python ejecutar_experimento.py ejecutar           # las 22 680 generaciones (reanudable)
  Añadir --simular a recuperar/piloto/ejecutar prueba todo el flujo sin llamar a la API.

Dos modos (--modo), decisión de diseño pendiente:
  herramienta  El modelo usa file_search en cada llamada: 22 680 búsquedas y 22 680 generaciones.
  dos-fases    El script busca una vez por almacén y consulta (vector_stores.search, sin reescribir la consulta)
               y reutiliza los k primeros resultados en las 3 repeticiones y en k = 3, 5, 10:
               2 520 búsquedas y 22 680 generaciones sin herramienta. Más barato y separa recuperación
               de generación; requiere verificar en el piloto que el orden de resultados sea estable.

Aislamiento entre generaciones: cada generación es una llamada nueva a responses.create con
store=False, sin previous_response_id ni conversation. La Responses API no usa hilos (threads):
el aislamiento consiste en que ninguna llamada recibe el historial de otra.
El orden de ejecución se aleatoriza con semilla fija para no confundir configuración con momento.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import sys
import threading
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# 1. Parámetros del diseño (no cambiar después de iniciar la ejecución)
# ----------------------------------------------------------------------------------------------
TAMANOS = [200, 400, 800, 1600]          # max_chunk_size_tokens (la API admite 100–4096)
SOLAPAMIENTOS = [0.0, 0.25, 0.50]        # fracción del tamaño (la API exige solapamiento ≤ mitad del tamaño)
VALORES_K = [3, 5, 10]                   # max_num_results de file_search
REPETICIONES = 3
SEMILLA = 20261221
MODELO = os.environ.get("MODELO_RAG", "gpt-5.6-luna")   # verificar el nombre exacto en la consola de OpenAI
# Esfuerzo de razonamiento (opcional). Vacío = valor por defecto de la API (reportarlo así en el método).
# Si se fija (p. ej. "low"), verificar en el piloto que el modelo lo acepta; se guarda en cada fila.
RAZONAMIENTO = os.environ.get("RAZONAMIENTO_RAG", "").strip()


def _extra():
    return {"reasoning": {"effort": RAZONAMIENTO}} if RAZONAMIENTO else {}

# Instrucciones fijas del sistema. Su SHA-256 se registra en cada fila: si cambian, se nota.
INSTRUCCIONES = (
    "Eres un asistente que responde consultas de estudiantes sobre la normativa de su universidad. "
    "Responde únicamente con información de los documentos que encuentres con la herramienta de búsqueda. "
    "Responde en español, de forma breve y directa. "
    "Si los documentos no contienen la respuesta, responde exactamente: "
    "\"No encuentro esta información en la normativa disponible.\" "
    "No uses conocimiento propio ni supongas datos que no estén en los documentos."
)
FRASE_ABSTENCION = "No encuentro esta información en la normativa disponible."

# Modo dos-fases: el modelo no busca; recibe los fragmentos en la entrada.
INSTRUCCIONES_DOS_FASES = (
    "Eres un asistente que responde consultas de estudiantes sobre la normativa de su universidad. "
    "Responde únicamente con la información de los FRAGMENTOS que se te entregan. "
    "Responde en español, de forma breve y directa. "
    "Si los fragmentos no contienen la respuesta, responde exactamente: "
    "\"No encuentro esta información en la normativa disponible.\" "
    "No uses conocimiento propio ni supongas datos que no estén en los fragmentos."
)
K_RECUPERACION = max([3, 5, 10])   # en dos-fases se recupera una vez con el k mayor

COLUMNAS_RUBRICA = [
    "config_id", "chunk_size", "overlap", "k_val", "question_id", "repetition_num",
    "retrieved_chunks", "generated_response", "prompt_tokens", "completion_tokens",
    "file_search_calls", "latency_seconds", "timestamp",
]
COLUMNAS_EXTRA = [
    "vector_store_id", "overlap_tokens", "question_class", "model", "response_id",
    "search_queries", "n_chunks", "reasoning_tokens", "total_tokens", "status",
    "error", "attempts", "instructions_sha256", "banco_sha256", "run_order", "mode", "reasoning_effort",
]
COLUMNAS = COLUMNAS_RUBRICA + COLUMNAS_EXTRA

log = logging.getLogger("experimento")


# ----------------------------------------------------------------------------------------------
# 2. Rutas
# ----------------------------------------------------------------------------------------------
@dataclass
class Rutas:
    raiz: Path
    salida: Path
    simulado: bool = False

    @property
    def corpus(self) -> Path:
        return self.raiz / "corpus_congelado_v2_2026-12-14"

    @property
    def manifiesto(self) -> Path:
        return self.corpus / "manifiesto.csv"

    @property
    def banco(self) -> Path:
        return self.raiz / "banco_preguntas" / "banco_aprobado.csv"

    @property
    def banco_congelado(self) -> Path:
        # Archivo de una línea con el SHA-256 del banco validado. Se crea al congelar el banco.
        return self.raiz / "banco_preguntas" / "banco_congelado.sha256"

    @property
    def estado(self) -> Path:
        # Guarda los ids de archivos y almacenes creados en OpenAI para no recrearlos.
        return self.salida.parent / "estado_experimento.json"

    @property
    def errores(self) -> Path:
        return self.salida.parent / "experiment_errors.jsonl"

    @property
    def recuperaciones(self) -> Path:
        # Modo dos-fases: una línea JSON por almacén × consulta con los 10 primeros resultados.
        return self.salida.parent / ("retrieval_results_SIMULADO.jsonl" if self.simulado else "retrieval_results.jsonl")


def sha256_archivo(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def sha256_texto(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------------------
# 3. Carga y verificación del corpus y del banco
# ----------------------------------------------------------------------------------------------
def cargar_corpus(r: Rutas) -> list[dict]:
    with r.manifiesto.open(encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    if len(filas) != 18:
        raise SystemExit(f"El manifiesto tiene {len(filas)} documentos; se esperaban 18.")
    errores = []
    for fila in filas:
        p = r.corpus / fila["archivo"]
        if not p.exists():
            errores.append(f"falta {p.name}")
        elif sha256_archivo(p) != fila["sha256"]:
            errores.append(f"SHA-256 distinto en {p.name}")
        fila["ruta"] = p
    if errores:
        raise SystemExit("Corpus no íntegro: " + "; ".join(errores))
    log.info("Corpus íntegro: 18 documentos con SHA-256 verificado.")
    return filas


def cargar_banco(r: Rutas, exigir_congelado: bool) -> tuple[list[dict], str]:
    with r.banco.open(encoding="utf-8-sig", newline="") as f:
        banco = list(csv.DictReader(f, delimiter=";"))
    sha = sha256_archivo(r.banco)
    ids = [q["id"] for q in banco]
    if len(banco) != 210 or len(set(ids)) != 210:
        raise SystemExit(f"El banco debe tener 210 consultas con id único (tiene {len(banco)}, {len(set(ids))} ids).")
    n_con = sum(q["clase"] == "con_soporte" for q in banco)
    if n_con != 180:
        raise SystemExit(f"Se esperaban 180 consultas con soporte y hay {n_con}.")
    if exigir_congelado:
        if not r.banco_congelado.exists():
            raise SystemExit(
                "El banco no está congelado (falta banco_congelado.sha256). "
                "Primero termina la validación por las universidades y congela el banco. "
                "Para pruebas usa la fase 'piloto' o --simular.")
        esperado = r.banco_congelado.read_text(encoding="utf-8").split()[0].strip()
        if esperado != sha:
            raise SystemExit("banco_aprobado.csv cambió después de congelarlo (SHA-256 distinto).")
    log.info("Banco cargado: 210 consultas (180 con soporte, 30 sin soporte). SHA-256 %s…", sha[:12])
    return banco, sha


# ----------------------------------------------------------------------------------------------
# 4. Diseño factorial
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Almacen:
    store_key: str        # p. ej. "c0400_o25"
    chunk_size: int
    overlap_pct: int      # 0, 25, 50
    overlap_tokens: int


@dataclass(frozen=True)
class Configuracion:
    config_id: str        # p. ej. "c0400_o25_k05"
    almacen: Almacen
    k: int


def construir_diseno() -> tuple[list[Almacen], list[Configuracion]]:
    almacenes, configs = [], []
    for c in TAMANOS:
        for o in SOLAPAMIENTOS:
            tok = int(round(c * o))
            assert 100 <= c <= 4096 and tok <= c // 2, "parámetros fuera de los límites de la API"
            a = Almacen(f"c{c:04d}_o{int(o*100):02d}", c, int(o * 100), tok)
            almacenes.append(a)
            for k in VALORES_K:
                configs.append(Configuracion(f"{a.store_key}_k{k:02d}", a, k))
    assert len(almacenes) == 12 and len(configs) == 36
    return almacenes, configs


def construir_tareas(configs, banco, repeticiones=REPETICIONES):
    tareas = [(cfg, q, rep) for cfg in configs for q in banco for rep in range(1, repeticiones + 1)]
    random.Random(SEMILLA).shuffle(tareas)
    return tareas


def clave(config_id, question_id, rep) -> str:
    return f"{config_id}|{question_id}|{rep}"


# ----------------------------------------------------------------------------------------------
# 5. Estado persistente (ids de OpenAI)
# ----------------------------------------------------------------------------------------------
def leer_estado(r: Rutas) -> dict:
    if r.estado.exists():
        return json.loads(r.estado.read_text(encoding="utf-8"))
    return {"archivos": {}, "almacenes": {}}


def guardar_estado(r: Rutas, estado: dict) -> None:
    r.estado.parent.mkdir(parents=True, exist_ok=True)
    tmp = r.estado.with_suffix(".tmp")
    tmp.write_text(json.dumps(estado, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(r.estado)


# ----------------------------------------------------------------------------------------------
# 6. Cliente: real (OpenAI) o simulado
# ----------------------------------------------------------------------------------------------
def crear_cliente(simular: bool, r: "Rutas | None" = None, banco: list | None = None):
    if simular:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from simulador import ClienteSimulado
        return ClienteSimulado(r.corpus, banco or [], semilla=SEMILLA)
    try:
        from openai import OpenAI
    except ImportError:
        raise SystemExit("Falta la librería: pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Define la variable de entorno OPENAI_API_KEY (no la escribas en el código).")
    # max_retries=0: los reintentos los controla este script, para registrarlos.
    return OpenAI(max_retries=0, timeout=120)


# ----------------------------------------------------------------------------------------------
# 7. Control de tasa y reintentos
# ----------------------------------------------------------------------------------------------
class LimitadorTasa:
    """Limita las solicitudes por minuto (intervalo mínimo entre llamadas). Seguro entre hilos."""

    def __init__(self, rpm: int):
        self.intervalo = 60.0 / max(1, rpm)
        self._siguiente = 0.0
        self._lock = threading.Lock()

    def esperar(self):
        with self._lock:
            ahora = time.monotonic()
            espera = self._siguiente - ahora
            self._siguiente = max(ahora, self._siguiente) + self.intervalo
        if espera > 0:
            time.sleep(espera)


def es_reintentable(exc: Exception) -> bool:
    # Sin saldo o sin cuota: reintentar no sirve; hay que detenerse.
    if getattr(exc, "code", None) == "insufficient_quota" or "insufficient_quota" in str(exc):
        raise SystemExit("OpenAI responde 'insufficient_quota': la cuenta no tiene saldo o cuota para la API. "
                         "Revisa Billing en platform.openai.com. Detalle: " + str(exc)[:300])
    nombre = type(exc).__name__
    if nombre in {"RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError"}:
        return True
    status = getattr(exc, "status_code", None)
    return status in {408, 409, 429, 500, 502, 503, 504}


def con_reintentos(fn, max_intentos: int = 6, base: float = 2.0):
    """Ejecuta fn() con retroceso exponencial y fluctuación. Devuelve (resultado, intentos)."""
    for intento in range(1, max_intentos + 1):
        try:
            return fn(), intento
        except Exception as exc:  # noqa: BLE001
            if intento == max_intentos or not es_reintentable(exc):
                raise
            espera = min(120.0, base ** intento) + random.uniform(0, 1)
            log.warning("Intento %d falló (%s). Reintento en %.1f s.", intento, type(exc).__name__, espera)
            time.sleep(espera)


# ----------------------------------------------------------------------------------------------
# 8. Creación de los 12 almacenes vectoriales
# ----------------------------------------------------------------------------------------------
def crear_almacenes(cliente, r: Rutas, corpus: list[dict], almacenes: list[Almacen]) -> None:
    estado = leer_estado(r)
    # 8.1 Subir los 18 .txt una sola vez (los mismos archivos para los 12 almacenes)
    for doc in corpus:
        nombre = doc["archivo"]
        if nombre in estado["archivos"]:
            continue
        with doc["ruta"].open("rb") as f:
            subido, _ = con_reintentos(lambda: cliente.files.create(file=f, purpose="assistants"))
        estado["archivos"][nombre] = {"file_id": subido.id, "sha256": doc["sha256"]}
        guardar_estado(r, estado)
        log.info("Subido %s → %s", nombre, subido.id)
    file_ids = [estado["archivos"][d["archivo"]]["file_id"] for d in corpus]

    # 8.2 Un almacén por combinación tamaño × solapamiento
    for a in almacenes:
        if a.store_key in estado["almacenes"]:
            log.info("Almacén %s ya existe (%s).", a.store_key, estado["almacenes"][a.store_key]["id"])
            continue
        vs, _ = con_reintentos(lambda: cliente.vector_stores.create(
            name=f"tesis_rag_{a.store_key}",
            file_ids=file_ids,
            chunking_strategy={"type": "static", "static": {
                "max_chunk_size_tokens": a.chunk_size, "chunk_overlap_tokens": a.overlap_tokens}},
            metadata={"chunk_size": str(a.chunk_size), "overlap_pct": str(a.overlap_pct), "corpus": "v2_2026-12-14"},
        ))
        esperar_indexado(cliente, vs.id, len(file_ids))
        estado["almacenes"][a.store_key] = {"id": vs.id, **asdict(a)}
        guardar_estado(r, estado)
        log.info("Almacén %s listo: %s", a.store_key, vs.id)
    log.info("Los 12 almacenes están listos. Ids en %s", r.estado)


def esperar_indexado(cliente, vs_id: str, n: int, tope_s: int = 1800) -> None:
    inicio = time.monotonic()
    while True:
        vs, _ = con_reintentos(lambda: cliente.vector_stores.retrieve(vs_id))
        fc = vs.file_counts
        if fc.failed or fc.cancelled:
            raise SystemExit(f"Indexado fallido en {vs_id}: {fc}")
        if fc.completed == n:
            return
        if time.monotonic() - inicio > tope_s:
            raise SystemExit(f"Tiempo de espera agotado indexando {vs_id}: {fc}")
        time.sleep(5)


# ----------------------------------------------------------------------------------------------
# 9. Una generación aislada
# ----------------------------------------------------------------------------------------------
def generar(cliente, vs_id: str, k: int, pregunta: str):
    """Llamada atómica: sin historial, sin respuesta previa, sin almacenamiento en OpenAI."""
    return cliente.responses.create(
        model=MODELO,
        instructions=INSTRUCCIONES,
        input=pregunta,
        tools=[{"type": "file_search", "vector_store_ids": [vs_id], "max_num_results": k}],
        tool_choice="required",                 # obliga a buscar en todas las llamadas (verificar en el piloto)
        include=["file_search_call.results"],   # devuelve los fragmentos recuperados
        store=False,
        **_extra(),
    )


def construir_entrada(pregunta: str, fragmentos: list[dict]) -> str:
    # Solo el texto: no se pasa el nombre del archivo, que revelaría la universidad y daría al modelo
    # una pista que no está en el contenido (afectaría a las consultas sin soporte de subtipo B).
    bloques = [f"[{i}]\n{f.get('text')}" for i, f in enumerate(fragmentos, 1)]
    return "FRAGMENTOS:\n\n" + "\n\n".join(bloques) + "\n\nPREGUNTA:\n" + pregunta


def generar_sin_herramienta(cliente, pregunta: str, fragmentos: list[dict]):
    """Modo dos-fases: llamada atómica sin herramientas; los fragmentos van en la entrada."""
    return cliente.responses.create(
        model=MODELO,
        instructions=INSTRUCCIONES_DOS_FASES,
        input=construir_entrada(pregunta, fragmentos),
        store=False,
        **_extra(),
    )


def buscar(cliente, vs_id: str, pregunta: str, n: int):
    """Búsqueda directa en el almacén con la pregunta tal cual (sin reescritura de la consulta)."""
    return cliente.vector_stores.search(vector_store_id=vs_id, query=pregunta, max_num_results=n, rewrite_query=False)


def leer_recuperaciones(r: Rutas) -> dict:
    out = {}
    if r.recuperaciones.exists():
        for linea in r.recuperaciones.read_text(encoding="utf-8").splitlines():
            if linea.strip():
                d = json.loads(linea)
                out[(d["store_key"], d["question_id"])] = d
    return out


def fase_recuperar(cliente, r: Rutas, almacenes, almacen_ids: dict, banco, rpm: int, limite: int | None):
    hechas = leer_recuperaciones(r)
    tareas = [(a, q) for a in almacenes for q in banco if (a.store_key, q["id"]) not in hechas]
    if limite:
        tareas = tareas[:limite]
    log.info("Recuperación: %d búsquedas en total, %d hechas, %d por hacer (k = %d).",
             len(almacenes) * len(banco), len(hechas), len(tareas), K_RECUPERACION)
    limitador = LimitadorTasa(rpm)
    r.recuperaciones.parent.mkdir(parents=True, exist_ok=True)
    with r.recuperaciones.open("a", encoding="utf-8") as f:
        for n, (a, q) in enumerate(tareas, 1):
            limitador.esperar()
            t0 = time.perf_counter()
            res, _ = con_reintentos(lambda: buscar(cliente, almacen_ids[a.store_key], q["pregunta"], K_RECUPERACION))
            frs = [{"file_id": getattr(h, "file_id", None), "filename": getattr(h, "filename", None),
                    "score": getattr(h, "score", None),
                    "text": "".join(getattr(c, "text", "") for c in (getattr(h, "content", None) or []))}
                   for h in res.data]
            f.write(json.dumps({"store_key": a.store_key, "question_id": q["id"], "vector_store_id": almacen_ids[a.store_key],
                                "results": frs, "latency_seconds": round(time.perf_counter() - t0, 3),
                                "timestamp": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0 or n == len(tareas):
                log.info("Recuperación: %d/%d", n, len(tareas))


def extraer(resp) -> dict:
    fs_calls = [o for o in resp.output if getattr(o, "type", "") == "file_search_call"]
    chunks, queries = [], []
    for c in fs_calls:
        queries.extend(getattr(c, "queries", None) or [])
        for res in getattr(c, "results", None) or []:
            chunks.append({
                "file_id": getattr(res, "file_id", None),
                "filename": getattr(res, "filename", None),
                "score": getattr(res, "score", None),
                "text": getattr(res, "text", None),
            })
    uso = getattr(resp, "usage", None)
    det = getattr(uso, "output_tokens_details", None)
    return {
        "retrieved_chunks": json.dumps(chunks, ensure_ascii=False),
        "n_chunks": len(chunks),
        "search_queries": json.dumps(queries, ensure_ascii=False),
        "generated_response": getattr(resp, "output_text", "") or "",
        "prompt_tokens": getattr(uso, "input_tokens", None),
        "completion_tokens": getattr(uso, "output_tokens", None),
        "total_tokens": getattr(uso, "total_tokens", None),
        "reasoning_tokens": getattr(det, "reasoning_tokens", None) if det else None,
        "file_search_calls": len(fs_calls),
        "response_id": getattr(resp, "id", None),
        "status": getattr(resp, "status", None),
    }


# ----------------------------------------------------------------------------------------------
# 10. Bucle de ejecución (reanudable, escritura fila por fila)
# ----------------------------------------------------------------------------------------------
def ya_hechas(r: Rutas) -> set[str]:
    if not r.salida.exists():
        return set()
    with r.salida.open(encoding="utf-8", newline="") as f:
        return {clave(x["config_id"], x["question_id"], int(x["repetition_num"]))
                for x in csv.DictReader(f) if x.get("status") == "completed"}


def ejecutar(cliente, r: Rutas, tareas, almacen_ids: dict, banco_sha: str, rpm: int, hilos: int, limite: int | None,
             modo: str = "herramienta", recuperaciones: dict | None = None):
    hechas = ya_hechas(r)
    pendientes = [(i, t) for i, t in enumerate(tareas, 1) if clave(t[0].config_id, t[1]["id"], t[2]) not in hechas]
    if limite:
        pendientes = pendientes[:limite]
    log.info("Tareas: %d en total, %d ya completas, %d por ejecutar.", len(tareas), len(hechas), len(pendientes))
    if not pendientes:
        return

    r.salida.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not r.salida.exists()
    lock = threading.Lock()
    limitador = LimitadorTasa(rpm)
    instr_sha = sha256_texto(INSTRUCCIONES if modo == "herramienta" else INSTRUCCIONES_DOS_FASES)
    contador = {"ok": 0, "error": 0}

    with r.salida.open("a", encoding="utf-8", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=COLUMNAS)
        if nuevo:
            w.writeheader()

        def una(item):
            orden, (cfg, q, rep) = item
            vs_id = almacen_ids[cfg.almacen.store_key]
            fila = {
                "config_id": cfg.config_id, "chunk_size": cfg.almacen.chunk_size, "overlap": cfg.almacen.overlap_pct,
                "k_val": cfg.k, "question_id": q["id"], "repetition_num": rep, "vector_store_id": vs_id,
                "overlap_tokens": cfg.almacen.overlap_tokens, "question_class": q["clase"], "model": MODELO,
                "instructions_sha256": instr_sha, "banco_sha256": banco_sha, "run_order": orden, "mode": modo,
                "reasoning_effort": RAZONAMIENTO or "por_defecto",
            }
            limitador.esperar()
            t0 = time.perf_counter()
            try:
                if modo == "herramienta":
                    resp, intentos = con_reintentos(lambda: generar(cliente, vs_id, cfg.k, q["pregunta"]))
                    fila.update(extraer(resp))
                else:
                    frs = recuperaciones[(cfg.almacen.store_key, q["id"])]["results"][:cfg.k]
                    resp, intentos = con_reintentos(lambda: generar_sin_herramienta(cliente, q["pregunta"], frs))
                    fila.update(extraer(resp))
                    fila["retrieved_chunks"] = json.dumps(frs, ensure_ascii=False)
                    fila["n_chunks"] = len(frs)
                    fila["search_queries"] = json.dumps([q["pregunta"]], ensure_ascii=False)
                fila["attempts"] = intentos
                if fila["status"] != "completed":
                    fila["error"] = f"status={fila['status']}"
            except Exception as exc:  # noqa: BLE001
                fila.update(status="error", error=f"{type(exc).__name__}: {exc}"[:500], attempts=None)
                with r.errores.open("a", encoding="utf-8") as fe:
                    fe.write(json.dumps({"clave": clave(cfg.config_id, q["id"], rep), "error": fila["error"],
                                         "timestamp": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
            fila["latency_seconds"] = round(time.perf_counter() - t0, 3)
            fila["timestamp"] = datetime.now(timezone.utc).isoformat()
            with lock:
                w.writerow(fila)
                fout.flush()
                contador["ok" if fila.get("status") == "completed" else "error"] += 1
                n = contador["ok"] + contador["error"]
                if n % 50 == 0 or n == len(pendientes):
                    log.info("Avance: %d/%d (errores: %d)", n, len(pendientes), contador["error"])

        if hilos <= 1:
            for item in pendientes:
                una(item)
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=hilos) as ex:
                list(ex.map(una, pendientes))
    log.info("Terminado: %d correctas, %d con error. Las filas con error se reintentan al volver a ejecutar.",
             contador["ok"], contador["error"])


# ----------------------------------------------------------------------------------------------
# 11. Interfaz de línea de comandos
# ----------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Experimento factorial RAG 4 × 3 × 3")
    ap.add_argument("fase", choices=["verificar", "crear-almacenes", "recuperar", "piloto", "ejecutar"])
    ap.add_argument("--modo", choices=["herramienta", "dos-fases"], default="herramienta",
                    help="herramienta: file_search en cada llamada; dos-fases: buscar una vez y reutilizar")
    ap.add_argument("--raiz", default=os.environ.get("TESIS_RAIZ", "."), help="carpeta de la tesis (p. ej. C:\\tesis)")
    ap.add_argument("--salida", default="/workspace/scratch/experiment_raw_data.csv")
    ap.add_argument("--rpm", type=int, default=60, help="solicitudes por minuto (ajustar al límite de tu cuenta)")
    ap.add_argument("--hilos", type=int, default=1)
    ap.add_argument("--limite", type=int, default=None, help="máximo de tareas en esta corrida")
    ap.add_argument("--simular", action="store_true", help="no llama a la API; datos de prueba")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    salida = Path(a.salida)
    if a.modo == "dos-fases":
        salida = salida.with_name(salida.stem + "_DOSFASES" + salida.suffix)
    if a.simular:
        salida = salida.with_name(salida.stem + "_SIMULADO" + salida.suffix)
    r = Rutas(Path(a.raiz), salida, a.simular)

    corpus = cargar_corpus(r)
    almacenes, configs = construir_diseno()
    banco, banco_sha = cargar_banco(r, exigir_congelado=(a.fase == "ejecutar" and not a.simular))
    log.info("Diseño: %d almacenes, %d configuraciones, %d generaciones. Modo: %s.", len(almacenes), len(configs),
             len(configs) * len(banco) * REPETICIONES, a.modo)
    if a.fase == "verificar":
        return

    cliente = crear_cliente(a.simular, r, banco)
    if a.fase == "crear-almacenes":
        if a.simular:
            raise SystemExit("crear-almacenes no tiene modo simulado.")
        crear_almacenes(cliente, r, corpus, almacenes)
        return

    if a.simular:
        almacen_ids = {al.store_key: f"vs_sim_{al.store_key}" for al in almacenes}
    else:
        estado = leer_estado(r)
        if len(estado["almacenes"]) != 12:
            raise SystemExit("Faltan almacenes. Ejecuta primero: crear-almacenes")
        almacen_ids = {k: v["id"] for k, v in estado["almacenes"].items()}

    if a.fase == "recuperar":
        if a.modo != "dos-fases":
            raise SystemExit("La fase 'recuperar' solo se usa con --modo dos-fases.")
        fase_recuperar(cliente, r, almacenes, almacen_ids, banco, a.rpm, a.limite)
        return

    preguntas = banco
    if a.fase == "piloto":
        # 1 repetición de 12 consultas (6 con soporte y 6 sin soporte) en las 36 configuraciones = 432 llamadas.
        rnd = random.Random(SEMILLA)
        preguntas = (rnd.sample([q for q in banco if q["clase"] == "con_soporte"], 6)
                     + rnd.sample([q for q in banco if q["clase"] == "sin_soporte"], 6))
        r = Rutas(r.raiz, r.salida.with_name(r.salida.stem + "_PILOTO" + r.salida.suffix), r.simulado)

    recs = None
    if a.modo == "dos-fases":
        if a.fase == "piloto":   # recupera solo lo que el piloto necesita (se reutiliza después)
            fase_recuperar(cliente, r, almacenes, almacen_ids, preguntas, a.rpm, None)
        recs = leer_recuperaciones(r)
        faltan = [(al.store_key, q["id"]) for al in almacenes for q in preguntas if (al.store_key, q["id"]) not in recs]
        if faltan:
            raise SystemExit(f"Faltan {len(faltan)} recuperaciones. Ejecuta primero: recuperar --modo dos-fases")

    tareas = construir_tareas(configs, preguntas, repeticiones=1 if a.fase == "piloto" else REPETICIONES)
    ejecutar(cliente, r, tareas, almacen_ids, banco_sha, a.rpm, a.hilos, a.limite, a.modo, recs)


if __name__ == "__main__":
    main()
