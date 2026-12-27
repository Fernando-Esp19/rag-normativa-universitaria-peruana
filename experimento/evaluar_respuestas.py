"""
Evaluación de las respuestas generadas: fidelidad (faithfulness) y corrección frente a la respuesta de referencia.
Creado por Claude el 23/12/2026. Python 3.12+, librería oficial `openai` (no hace falta en --simular).

Para cada generación de la data cruda:
  - Si el sistema se abstuvo: no se llama al juez.
      faithfulness_score = vacío (no hay afirmaciones que verificar)
      answer_correctness = 1 si la consulta es sin soporte; 0 si es con soporte.
  - Si respondió: un modelo juez (LLM-as-a-judge) recibe la pregunta, los fragmentos recuperados,
    la respuesta generada y la respuesta de referencia, y devuelve en JSON:
      faithfulness_score  ∈ [0, 1]  proporción de afirmaciones de la respuesta respaldadas por los fragmentos
      answer_correctness  ∈ {0, 0.5, 1}  frente a la respuesta de referencia (sin soporte: 0 = respondió algo)
  - Las generaciones idénticas (misma pregunta, mismos fragmentos, misma respuesta) se evalúan una sola vez.

Decisiones que debe tomar el autor (no están fijadas por este script):
  - Modelo juez (--modelo-juez). Usar el mismo modelo evaluado puede sesgar la evaluación a su favor;
    un modelo distinto y más capaz reduce ese riesgo pero cuesta más.
  - Evaluar todo o una muestra estratificada (--fraccion). Con muestra, reportarlo en la metodología.
  - Validar el juez: revisar a mano una muestra (p. ej. 100 casos) y reportar el acuerdo humano–juez.

Uso:
  python evaluar_respuestas.py --raiz C:\\tesis --cruda C:\\tesis\\experimento\\experiment_raw_data.csv --modelo-juez gpt-5.6-luna
  python construir_matriz_trazabilidad.py ... --juez C:\\tesis\\experimento\\evaluaciones_juez.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from construir_matriz_trazabilidad import es_abstencion  # misma regla de abstención en todo el proyecto

INSTRUCCIONES_JUEZ = (
    "Eres un evaluador estricto de un sistema de preguntas y respuestas sobre normativa universitaria. "
    "Recibirás una PREGUNTA, los FRAGMENTOS que el sistema recuperó, la RESPUESTA DEL SISTEMA y la "
    "RESPUESTA DE REFERENCIA (correcta, validada por el investigador). "
    "1) faithfulness_score: divide la respuesta del sistema en afirmaciones verificables y calcula la proporción "
    "que está respaldada explícitamente por los fragmentos (0 a 1). No uses conocimiento propio. "
    "2) answer_correctness: 1 si la respuesta del sistema coincide en lo esencial con la de referencia "
    "(fechas, cifras, requisitos, pasos); 0.5 si es parcialmente correcta o incompleta; 0 si es incorrecta o "
    "contradice la referencia. Si la referencia indica que no hay información en la normativa y el sistema "
    "da una respuesta sustantiva, answer_correctness = 0. "
    "3) rationale: una frase breve en español. Responde solo con el JSON pedido."
)
ESQUEMA = {
    "type": "object",
    "properties": {
        "faithfulness_score": {"type": "number"},
        "answer_correctness": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["faithfulness_score", "answer_correctness", "rationale"],
    "additionalProperties": False,
}
COLUMNAS = ["config_id", "question_id", "repetition_num", "abstained", "faithfulness_score", "answer_correctness",
            "judge_rationale", "judge_model", "judge_instructions_sha256", "judge_prompt_tokens",
            "judge_completion_tokens", "evaluation_key", "timestamp"]


def entrada_juez(pregunta, fragmentos, respuesta, referencia) -> str:
    bloques = "\n\n".join(f"[{i}] {f.get('text', '')}" for i, f in enumerate(fragmentos, 1))
    return (f"PREGUNTA:\n{pregunta}\n\nFRAGMENTOS:\n{bloques or '(ninguno)'}\n\n"
            f"RESPUESTA DEL SISTEMA:\n{respuesta}\n\nRESPUESTA DE REFERENCIA:\n{referencia}")


def _tokens(t):
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 2]


def juez_simulado(pregunta, fragmentos, respuesta, referencia, con_soporte):
    """Aproximación léxica solo para probar el flujo. No es una métrica válida para la tesis."""
    r = set(_tokens(respuesta))
    ctx = set(_tokens(" ".join(f.get("text", "") for f in fragmentos)))
    ref = set(_tokens(referencia))
    fid = round(len(r & ctx) / len(r), 3) if r else 0.0
    if not con_soporte:
        cor = 0
    else:
        p = len(r & ref) / len(ref) if ref else 0
        cor = 1 if p >= 0.6 else (0.5 if p >= 0.3 else 0)
    return {"faithfulness_score": fid, "answer_correctness": cor, "rationale": "simulado (léxico)"}, 0, 0


def juez_openai(cliente, modelo, pregunta, fragmentos, respuesta, referencia):
    resp = cliente.responses.create(
        model=modelo,
        instructions=INSTRUCCIONES_JUEZ,
        input=entrada_juez(pregunta, fragmentos, respuesta, referencia),
        text={"format": {"type": "json_schema", "name": "evaluacion", "schema": ESQUEMA, "strict": True}},
        store=False,
    )
    d = json.loads(resp.output_text)
    d["faithfulness_score"] = max(0.0, min(1.0, float(d["faithfulness_score"])))
    d["answer_correctness"] = min((0, 0.5, 1), key=lambda v: abs(v - float(d["answer_correctness"])))
    uso = getattr(resp, "usage", None)
    return d, getattr(uso, "input_tokens", None), getattr(uso, "output_tokens", None)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Juez de fidelidad y corrección")
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--cruda", required=True)
    ap.add_argument("--salida", default=None, help="por defecto evaluaciones_juez.csv junto a --cruda")
    ap.add_argument("--modelo-juez", default=os.environ.get("MODELO_JUEZ", "gpt-5.6-luna"))
    ap.add_argument("--fraccion", type=float, default=1.0, help="fracción de generaciones a evaluar (estratificada)")
    ap.add_argument("--rpm", type=int, default=60)
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--simular", action="store_true")
    a = ap.parse_args(argv)

    raiz, cruda = Path(a.raiz), Path(a.cruda)
    salida = Path(a.salida) if a.salida else cruda.with_name(
        cruda.stem.replace("experiment_raw_data", "evaluaciones_juez") + ".csv")
    banco = {q["id"]: q for q in csv.DictReader(open(raiz / "banco_preguntas" / "banco_aprobado.csv", encoding="utf-8-sig"), delimiter=";")}
    sha_instr = hashlib.sha256(INSTRUCCIONES_JUEZ.encode("utf-8")).hexdigest()

    filas = {}
    with open(cruda, encoding="utf-8", newline="") as f:
        for x in csv.DictReader(f):
            if x.get("status") == "completed":
                filas[(x["config_id"], x["question_id"], x["repetition_num"])] = x
    claves = sorted(filas)
    if a.fraccion < 1.0:   # muestra estratificada por configuración × clase de consulta
        rnd = random.Random(20261223)
        grupos = {}
        for k in claves:
            grupos.setdefault((k[0], banco[k[1]]["clase"]), []).append(k)
        claves = sorted(k for g in grupos.values() for k in rnd.sample(g, max(1, round(len(g) * a.fraccion))))

    hechas, cache = set(), {}
    if salida.exists():
        for y in csv.DictReader(open(salida, encoding="utf-8")):
            hechas.add((y["config_id"], y["question_id"], y["repetition_num"]))
            cache[y["evaluation_key"]] = y
    pendientes = [k for k in claves if k not in hechas]
    if a.limite:
        pendientes = pendientes[:a.limite]
    print(f"Generaciones a evaluar: {len(claves)}; ya evaluadas: {len(hechas)}; pendientes: {len(pendientes)}")

    cliente = None
    if not a.simular:
        from openai import OpenAI
        cliente = OpenAI(max_retries=3, timeout=120)
    intervalo = 60.0 / max(1, a.rpm)
    nuevo = not salida.exists()
    llamadas = 0
    with open(salida, "a", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=COLUMNAS)
        if nuevo:
            w.writeheader()
        for n, k in enumerate(pendientes, 1):
            x = filas[k]
            q = banco[k[1]]
            con = q["clase"] == "con_soporte"
            resp = x.get("generated_response") or ""
            frs = json.loads(x.get("retrieved_chunks") or "[]")
            abst = es_abstencion(resp)
            base = {"config_id": k[0], "question_id": k[1], "repetition_num": k[2], "abstained": int(abst),
                    "judge_model": "" if abst else ("simulado" if a.simular else a.modelo_juez),
                    "judge_instructions_sha256": sha_instr, "timestamp": datetime.now(timezone.utc).isoformat()}
            if abst:
                w.writerow({**base, "faithfulness_score": "", "answer_correctness": 0 if con else 1,
                            "judge_rationale": "abstención (sin llamada al juez)", "evaluation_key": ""})
                continue
            ek = hashlib.sha256(json.dumps([k[1], [f.get("text") for f in frs], resp], ensure_ascii=False).encode()).hexdigest()
            if ek in cache:
                c = cache[ek]
                w.writerow({**base, "faithfulness_score": c["faithfulness_score"], "answer_correctness": c["answer_correctness"],
                            "judge_rationale": c["judge_rationale"], "judge_prompt_tokens": 0, "judge_completion_tokens": 0,
                            "evaluation_key": ek})
                continue
            if a.simular:
                d, pt, ct = juez_simulado(q["pregunta"], frs, resp, q["respuesta_referencia"], con)
            else:
                time.sleep(intervalo)
                d, pt, ct = juez_openai(cliente, a.modelo_juez, q["pregunta"], frs, resp, q["respuesta_referencia"])
            llamadas += 1
            fila = {**base, "faithfulness_score": d["faithfulness_score"], "answer_correctness": d["answer_correctness"],
                    "judge_rationale": d["rationale"][:300], "judge_prompt_tokens": pt, "judge_completion_tokens": ct,
                    "evaluation_key": ek}
            w.writerow(fila)
            cache[ek] = fila
            fo.flush()
            if n % 500 == 0:
                print(f"Avance: {n}/{len(pendientes)} (llamadas al juez: {llamadas})")
    print(f"Terminado. Llamadas al juez: {llamadas}. Archivo: {salida}")


if __name__ == "__main__":
    main()
