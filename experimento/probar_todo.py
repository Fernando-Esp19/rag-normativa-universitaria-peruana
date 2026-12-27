"""
Prueba automática de todo el flujo con el cliente simulado (no gasta saldo).
Creado por Claude el 23/12/2026.
Uso:  python probar_todo.py --raiz C:\\tesis
Crea una carpeta temporal, ejecuta piloto (dos modos), juez, matriz y análisis, y comprueba invariantes.
Termina con «TODO OK» o con el primer error encontrado.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
AQUI = Path(__file__).resolve().parent
PY = sys.executable


def correr(*args):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([PY, *map(str, args)], capture_output=True, text=True, encoding="utf-8", env=env)
    if r.returncode != 0:
        raise SystemExit(f"FALLÓ: {' '.join(map(str, args))}\n{r.stdout[-800:]}\n{r.stderr[-1500:]}")
    return r.stdout + r.stderr


def leer(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def comprobar(cond, msg):
    print(("  ok   " if cond else "  ERROR ") + msg)
    if not cond:
        raise SystemExit(f"Prueba fallida: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    raiz = Path(ap.parse_args().raiz)
    tmp = Path(tempfile.mkdtemp(prefix="prueba_rag_"))
    print(f"Carpeta de prueba: {tmp}")
    sal = tmp / "experiment_raw_data.csv"

    print("1. Verificación del corpus y del banco")
    out = correr(AQUI / "ejecutar_experimento.py", "verificar", "--raiz", raiz)
    comprobar("Corpus íntegro" in out and "22680 generaciones" in out, "corpus íntegro y diseño de 22 680 generaciones")

    for modo in ("herramienta", "dos-fases"):
        print(f"2. Piloto simulado, modo {modo}")
        correr(AQUI / "ejecutar_experimento.py", "piloto", "--simular", "--modo", modo, "--raiz", raiz,
               "--salida", sal, "--rpm", "1000000", "--limite", "20")
        out = correr(AQUI / "ejecutar_experimento.py", "piloto", "--simular", "--modo", modo, "--raiz", raiz,
                     "--salida", sal, "--rpm", "1000000")
        sufijo = "_DOSFASES" if modo == "dos-fases" else ""
        cruda = tmp / f"experiment_raw_data{sufijo}_SIMULADO_PILOTO.csv"
        filas = leer(cruda)
        claves = {(r["config_id"], r["question_id"], r["repetition_num"]) for r in filas}
        comprobar(len(filas) == 432 and len(claves) == 432, "432 generaciones únicas (reanudación sin duplicar)")
        comprobar(all(r["status"] == "completed" for r in filas), "todas completadas")
        comprobar(all(int(r["n_chunks"]) <= int(r["k_val"]) for r in filas), "ninguna generación supera k fragmentos")
        comprobar(len({r["banco_sha256"] for r in filas}) == 1, "un solo SHA-256 de banco")

        print("3. Juez simulado, matriz de trazabilidad y análisis")
        correr(AQUI / "evaluar_respuestas.py", "--raiz", raiz, "--cruda", cruda, "--simular")
        juez = tmp / cruda.name.replace("experiment_raw_data", "evaluaciones_juez")
        correr(AQUI / "construir_matriz_trazabilidad.py", "--raiz", raiz, "--cruda", cruda, "--juez", juez)
        pref = cruda.stem.replace("experiment_raw_data", "").strip("_") + "_"
        larga = leer(tmp / f"{pref}experiment_trace_matrix.csv")
        gen = leer(tmp / f"{pref}experiment_generation_level.csv")
        rubrica = ["config_id", "chunk_size", "overlap", "k_val", "question_id", "repetition_num", "source_doc_filename",
                   "sha256_hash", "retrieved_chunk_text", "char_start_offset", "char_end_offset", "generated_response",
                   "retrieval_accuracy", "faithfulness_score", "abstention_correct", "prompt_tokens", "completion_tokens",
                   "latency_seconds", "cost_usd", "timestamp"]
        comprobar(list(larga[0])[:20] == rubrica, "las 20 columnas de la rúbrica, en orden")
        comprobar(len(gen) == 432, "432 filas a nivel generación")
        ubic = sum(1 for r in larga if r["char_start_offset"] != "")
        comprobar(ubic / len(larga) > 0.99, f"fragmentos ubicados en el corpus: {100 * ubic / len(larga):.1f} %")
        sin = [r for r in gen if r["question_class"] == "sin_soporte"]
        comprobar(all(r["retrieval_accuracy"] == "" for r in sin), "sin soporte: retrieval_accuracy vacío")
        comprobar(all(r["abstention_correct"] == str(r["abstained"]) for r in sin), "sin soporte: abstención correcta = se abstuvo")
        out = correr(AQUI / "analisis_descriptivo.py", "--entrada", tmp / f"{pref}experiment_generation_level.csv",
                     "--metrica", "retrieval_accuracy", "--margen", "0.05", "--salida", tmp / f"analisis_{modo}")
        comprobar("Mejor configuración" in out, "análisis descriptivo, Pareto y TOST")
        comprobar((tmp / f"analisis_{modo}" / "comparaciones_por_factor.csv").exists(), "comparaciones por factor")
        out = correr(AQUI / "estimar_potencia.py", "--entrada", tmp / f"{pref}experiment_generation_level.csv",
                     "--nsim", "200")
        comprobar("Potencia del TOST" in out, "estimación de potencia")
        out = correr(AQUI / "tablas_resultados.py", "--analisis", tmp / f"analisis_{modo}")
        comprobar((tmp / f"analisis_{modo}" / "Tablas_resultados.xlsx").exists(), "tablas de resultados")
    print("\nTODO OK. Los datos de esta prueba son simulados y no sirven para la tesis.")


if __name__ == "__main__":
    main()
