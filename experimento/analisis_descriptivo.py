"""
Análisis descriptivo, frontera de Pareto y prueba de equivalencia (TOST) con corrección de Holm.
Creado por Claude el 23/12/2026. Python 3.12+, requiere pandas, numpy y scipy.

Entrada:  experiment_generation_level.csv (de construir_matriz_trazabilidad.py)
Salidas (carpeta --salida):
  resumen_por_configuracion.csv   36 filas: medias e IC 95 % bootstrap por consulta (clúster)
  resumen_por_factor.csv          medias marginales por nivel de cada factor y por tipo estructural
  frontera_pareto.csv             configuraciones no dominadas (métrica de calidad ↑, costo ↓)
  tost_vs_mejor.csv               equivalencia de cada configuración frente a la mejor, con p ajustados por Holm (exploratorio)
  comparaciones_por_factor.csv    pares de niveles de cada factor (promediando los demás factores): diferencia,
                                  prueba t pareada y TOST, con Holm dentro de cada factor (análisis principal recomendado)

DECISIONES QUE EL AUTOR DEBE FIJAR ANTES DE VER LOS RESULTADOS (no tienen valor por defecto):
  --margen     margen de equivalencia del TOST, en la escala de la métrica (p. ej. 0.05 = 5 puntos porcentuales)
  --metrica    métrica de calidad principal (retrieval_accuracy, answer_correctness, ...)
Los modelos de efectos mixtos (análisis inferencial principal) están en modelos_mixtos.R.

Uso:
  python analisis_descriptivo.py --entrada experiment_generation_level.csv --metrica retrieval_accuracy --margen 0.05
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FACTORES = ["chunk_size", "overlap", "k_val"]
METRICAS = {  # métrica: subconjunto de consultas en que se calcula
    "retrieval_accuracy": "con_soporte", "retrieval_gold_coverage": "con_soporte",
    "retrieval_reciprocal_rank": "con_soporte", "answer_correctness": "todas",
    "faithfulness_score": "todas", "abstention_correct": "todas",
    "abstained": "sin_soporte", "cost_usd": "todas", "latency_seconds": "todas",
}


def holm(pvals: list[float]) -> list[float]:
    """Corrección de Holm para comparaciones múltiples (p ajustados, monótonos)."""
    m = len(pvals)
    orden = np.argsort(pvals)
    ajust = np.empty(m)
    acum = 0.0
    for i, idx in enumerate(orden):
        acum = max(acum, min(1.0, (m - i) * pvals[idx]))
        ajust[idx] = acum
    return ajust.tolist()


def tost_pareado(dif: np.ndarray, margen: float) -> tuple[float, float, float, float]:
    """TOST para diferencias pareadas (una por consulta). Devuelve (media, IC90_inf, IC90_sup, p_TOST)."""
    dif = dif[~np.isnan(dif)]
    n = len(dif)
    if n < 3:
        return np.nan, np.nan, np.nan, np.nan
    media, ee = dif.mean(), dif.std(ddof=1) / np.sqrt(n)
    if ee == 0:
        return media, media, media, (0.0 if abs(media) < margen else 1.0)
    t_inf = (media + margen) / ee
    t_sup = (media - margen) / ee
    p = max(1 - stats.t.cdf(t_inf, n - 1), stats.t.cdf(t_sup, n - 1))
    q = stats.t.ppf(0.95, n - 1)
    return media, media - q * ee, media + q * ee, p


def bootstrap_ic(df: pd.DataFrame, col: str, n_boot: int, rnd: np.random.Generator) -> tuple[float, float]:
    """IC 95 % remuestreando consultas (todas sus repeticiones juntas)."""
    por_q = df.groupby("question_id")[col].mean().dropna().to_numpy()
    if len(por_q) < 2:
        return np.nan, np.nan
    idx = rnd.integers(0, len(por_q), size=(n_boot, len(por_q)))
    medias = por_q[idx].mean(axis=1)
    return float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))


def subconjunto(df, clase):
    return df if clase == "todas" else df[df["question_class"] == clase]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--metrica", required=True, choices=[m for m in METRICAS if m not in ("cost_usd", "latency_seconds")])
    ap.add_argument("--margen", type=float, required=True, help="margen de equivalencia, fijado antes del análisis")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.entrada)
    dest = Path(a.salida) if a.salida else Path(a.entrada).parent
    dest.mkdir(parents=True, exist_ok=True)
    rnd = np.random.default_rng(20261223)
    for c in METRICAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 1) Resumen por configuración
    filas = []
    for cfg, g in df.groupby("config_id"):
        fila = {"config_id": cfg, **{f: g[f].iloc[0] for f in FACTORES}, "n_generaciones": len(g)}
        for m, clase in METRICAS.items():
            s = subconjunto(g, clase)
            fila[m] = round(s[m].mean(), 4) if s[m].notna().any() else np.nan
            if m not in ("cost_usd", "latency_seconds") and s[m].notna().any():
                lo, hi = bootstrap_ic(s, m, a.n_boot, rnd)
                fila[f"{m}_ic95"] = f"[{lo:.3f}; {hi:.3f}]"
        filas.append(fila)
    res = pd.DataFrame(filas).sort_values(FACTORES)
    res.to_csv(dest / "resumen_por_configuracion.csv", index=False)

    # 2) Medias marginales por factor y por tipo estructural
    marg = []
    for f in FACTORES + ["structural_type", "university", "question_origin", "question_type"]:
        for nivel, g in df.groupby(f):
            fila = {"factor": f, "nivel": nivel}
            for m, clase in METRICAS.items():
                s = subconjunto(g, clase)
                fila[m] = round(s[m].mean(), 4) if s[m].notna().any() else np.nan
            marg.append(fila)
    pd.DataFrame(marg).to_csv(dest / "resumen_por_factor.csv", index=False)

    # 3) Frontera de Pareto: calidad (↑) frente a costo medio (↓)
    r = res[["config_id", a.metrica, "cost_usd"]].dropna()
    pareto = []
    for _, x in r.iterrows():
        dominada = ((r[a.metrica] >= x[a.metrica]) & (r["cost_usd"] <= x["cost_usd"]) &
                    ((r[a.metrica] > x[a.metrica]) | (r["cost_usd"] < x["cost_usd"]))).any()
        if not dominada:
            pareto.append(x)
    pd.DataFrame(pareto).sort_values("cost_usd").to_csv(dest / "frontera_pareto.csv", index=False)

    # 4) TOST: cada configuración frente a la mejor en la métrica principal (pareado por consulta)
    s = subconjunto(df, METRICAS[a.metrica])
    por_q = s.groupby(["config_id", "question_id"])[a.metrica].mean().unstack("config_id")
    mejor = por_q.mean().idxmax()
    tost = []
    for cfg in por_q.columns:
        if cfg == mejor:
            continue
        dif = (por_q[cfg] - por_q[mejor]).to_numpy(dtype=float)
        media, lo, hi, p = tost_pareado(dif, a.margen)
        tost.append({"config_id": cfg, "referencia": mejor, "dif_media": round(media, 4),
                     "ic90": f"[{lo:.4f}; {hi:.4f}]", "p_tost": p})
    t = pd.DataFrame(tost)
    t["p_tost_holm"] = holm(t["p_tost"].fillna(1).tolist())
    t["equivalente"] = np.where(t["p_tost_holm"] < 0.05, "sí", "no")
    t["margen"] = a.margen
    t = t.merge(res[["config_id", "cost_usd"]], on="config_id").sort_values("cost_usd")
    t.to_csv(dest / "tost_vs_mejor.csv", index=False)

    # 5) Comparaciones por nivel de factor (pareadas por consulta, promediando los otros factores)
    from itertools import combinations
    filas_f = []
    for f in FACTORES:
        pq = s.groupby([f, "question_id"])[a.metrica].mean().unstack(f)
        pares = list(combinations(sorted(pq.columns), 2))
        res_f = []
        for x, y in pares:
            dif = (pq[y] - pq[x]).to_numpy(dtype=float)
            dif = dif[~np.isnan(dif)]
            _, p_dif = stats.ttest_1samp(dif, 0) if len(dif) > 2 else (np.nan, np.nan)
            media, lo, hi, p_eq = tost_pareado(dif, a.margen)
            res_f.append({"factor": f, "nivel_a": x, "nivel_b": y, "dif_media_b_menos_a": round(media, 4),
                          "ic90": f"[{lo:.4f}; {hi:.4f}]", "p_diferencia": p_dif, "p_tost": p_eq})
        pd_f = holm([r["p_diferencia"] for r in res_f])
        pe_f = holm([r["p_tost"] for r in res_f])
        for r, a1, a2 in zip(res_f, pd_f, pe_f):
            r.update(p_diferencia_holm=a1, p_tost_holm=a2, margen=a.margen,
                     conclusion=("diferentes" if a1 < 0.05 else ("equivalentes" if a2 < 0.05 else "no concluyente")))
        filas_f += res_f
    pd.DataFrame(filas_f).to_csv(dest / "comparaciones_por_factor.csv", index=False)

    print(f"Mejor configuración en {a.metrica}: {mejor} ({por_q[mejor].mean():.3f})")
    print(f"Configuraciones en la frontera de Pareto: {len(pareto)}")
    print(f"Equivalentes a la mejor (margen ±{a.margen}, Holm): {(t['equivalente'] == 'sí').sum()} de {len(t)}")
    cf = pd.DataFrame(filas_f)
    print("Comparaciones por factor:", dict(cf["conclusion"].value_counts()))
    print(f"Archivos en: {dest}")


if __name__ == "__main__":
    main()
