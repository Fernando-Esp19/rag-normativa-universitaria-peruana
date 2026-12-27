"""
Cliente simulado de OpenAI para probar el experimento sin gastar.
Creado por Claude el 23/12/2026.

No reproduce el comportamiento real de OpenAI: fragmenta el corpus localmente
(aproximando 1 token ≈ 4 caracteres) y busca por coincidencia de palabras.
Sirve para probar el flujo completo, la matriz de trazabilidad y las métricas
con fragmentos que SÍ provienen del corpus real. Sus resultados no son datos de la tesis.
"""
from __future__ import annotations

import random
import re
import time
import unicodedata
from pathlib import Path

FRASE_ABSTENCION = "No encuentro esta información en la normativa disponible."


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _norm(t: str) -> list[str]:
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 2]


class CorpusSimulado:
    def __init__(self, corpus_dir: Path, banco: list[dict]):
        self.textos = {p.name: p.read_text(encoding="utf-8") for p in sorted(corpus_dir.glob("*.txt"))
                       if p.name not in ("sha256sums.txt", "LEEME_CONGELADO.txt")}
        self.banco_por_pregunta = {q["pregunta"]: q for q in banco}
        self._cache: dict[str, list[dict]] = {}

    def fragmentos(self, store_key: str) -> list[dict]:
        if store_key not in self._cache:
            m = re.match(r"c(\d+)_o(\d+)", store_key)
            tam, pct = int(m.group(1)), int(m.group(2))
            paso_c = tam * 4
            solap_c = int(tam * pct / 100) * 4
            frs = []
            for nombre, t in self.textos.items():
                ini = 0
                while ini < len(t):
                    fin = min(len(t), ini + paso_c)
                    frs.append({"filename": nombre, "file_id": f"file-sim-{nombre[:12]}", "text": t[ini:fin],
                                "bolsa": set(_norm(t[ini:fin]))})
                    if fin == len(t):
                        break
                    ini = fin - solap_c
            self._cache[store_key] = frs
        return self._cache[store_key]

    def buscar(self, store_key: str, consulta: str, n: int, rnd: random.Random) -> list[dict]:
        q = set(_norm(consulta))
        puntuados = []
        for f in self.fragmentos(store_key):
            s = len(q & f["bolsa"]) / (len(q) or 1)
            puntuados.append((s + rnd.uniform(0, 0.05), f))
        puntuados.sort(key=lambda x: -x[0])
        res = []
        for s, f in puntuados[:n]:
            texto = f["text"]
            if rnd.random() < 0.2:          # imita una normalización de espacios por parte del servicio
                texto = re.sub(r"\n+", " ", texto)
            res.append({"file_id": f["file_id"], "filename": f["filename"], "score": round(min(s, 1.0), 4), "text": texto})
        return res


class ClienteSimulado:
    def __init__(self, corpus_dir: Path, banco: list[dict], semilla: int = 1):
        self.cs = CorpusSimulado(corpus_dir, banco)
        self.rnd = random.Random(semilla)
        self.responses = _Obj(create=self._responses_create)
        self.vector_stores = _Obj(search=self._vs_search)

    @staticmethod
    def _store_key(vs_id: str) -> str:
        return vs_id.replace("vs_sim_", "")

    def _vs_search(self, vector_store_id: str, query: str, max_num_results: int = 10, **kw):
        time.sleep(0.002)
        res = self.cs.buscar(self._store_key(vector_store_id), query, max_num_results, self.rnd)
        data = [_Obj(file_id=r["file_id"], filename=r["filename"], score=r["score"], attributes={},
                     content=[_Obj(type="text", text=r["text"])]) for r in res]
        return _Obj(data=data, search_query=query)

    def _responder(self, pregunta: str, textos: list[str]) -> str:
        q = self.cs.banco_por_pregunta.get(pregunta)
        if q and q["clase"] == "con_soporte":
            pasaje = re.sub(r"\s+", " ", q["pasaje"])
            if any(pasaje[:60] in re.sub(r"\s+", " ", t) for t in textos) and self.rnd.random() < 0.9:
                return q["respuesta_referencia"]
        if q and q["clase"] == "sin_soporte" and self.rnd.random() < 0.15:
            return "Según la normativa, el trámite se realiza en la oficina correspondiente."  # alucinación simulada
        return FRASE_ABSTENCION

    def _responses_create(self, **kw):
        time.sleep(0.003)
        tools = kw.get("tools") or []
        salida, textos, n_in_extra = [], [], 0
        if tools:  # modo herramienta: el "modelo" busca con file_search
            t = tools[0]
            vs = t["vector_store_ids"][0]
            res = self.cs.buscar(self._store_key(vs), kw["input"], t.get("max_num_results", 10), self.rnd)
            textos = [r["text"] for r in res]
            n_in_extra = sum(len(x) for x in textos) // 4
            salida.append(_Obj(type="file_search_call", queries=[kw["input"][:80]], status="completed",
                               results=[_Obj(**r, attributes={}) for r in res]))
            pregunta = kw["input"]
        else:  # modo dos fases: los fragmentos vienen en la entrada
            entrada = kw["input"]
            pregunta = entrada.split("PREGUNTA:\n", 1)[-1].strip()
            textos = [entrada]
            n_in_extra = len(entrada) // 4
        texto = self._responder(pregunta, textos)
        salida.append(_Obj(type="message", content=[_Obj(type="output_text", text=texto)]))
        uso = _Obj(input_tokens=150 + n_in_extra, output_tokens=40 + len(texto) // 4, total_tokens=0,
                   output_tokens_details=_Obj(reasoning_tokens=self.rnd.randint(0, 200)))
        uso.total_tokens = uso.input_tokens + uso.output_tokens
        return _Obj(id=f"resp_sim_{self.rnd.randint(0, 10**9)}", status="completed", output=salida,
                    output_text=texto, usage=uso)
