"""
Estimación de potencia por simulación a partir de los datos del piloto.
Creado por Claude el 23/12/2026. Python 3.12+, requiere numpy, pandas y scipy.

Pregunta que responde: con 180 consultas con soporte y 3 repeticiones, ¿qué probabilidad hay de detectar
una diferencia de Δ puntos en la métrica principal entre dos configuraciones, y de declarar equivalentes
dos configuraciones que no difieren, con corrección por m comparaciones?

Supuestos (declararlos si se reporta):
  - La heterogeneidad entre consultas del piloto representa la del banco completo.
  - Comparación pareada por consulta (media de las repeticiones), prueba t pareada bilateral.
  - Corrección conservadora: alfa / m (el peor caso de Holm).
Es una aproximación; no reemplaza un análisis de potencia del modelo mixto completo.

Uso:
  python estimar_potencia.py --entrada PILOTO_experiment_generation_level.csv --comparaciones 35 --margen 0.05
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--metrica", default="retrieval_accuracy")
    ap.add_argument("--n-consultas", type=int, default=180)
    ap.add_argument("--repeticiones", type=int, default=3)
    ap.add_argument("--comparaciones", type=int, default=35, help="m para la corrección (p. ej. 35 = cada config. vs la mejor)")
    ap.add_argument("--margen", type=float, default=0.05, help="margen de equivalencia para la potencia del TOST")
    ap.add_argument("--deltas", default="0.03,0.05,0.10")
    ap.add_argument("--nsim", type=int, default=2000)
    ap.add_argument("--promediar", type=int, default=1,
                    help="configuraciones promediadas por nivel (p. ej. 9 para comparar dos tamaños de fragmento)")
    ap.add_argument("--sigma", type=float, default=None, help="desviación entre consultas (logit) si no se estima del piloto")
    ap.add_argument("--determinista", action="store_true",
                    help="las repeticiones dan el mismo resultado (p. ej. retrieval_accuracy en modo dos-fases)")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.entrada)
    df = df[df["question_class"] == "con_soporte"].copy()
    df[a.metrica] = pd.to_numeric(df[a.metrica], errors="coerce")
    por_q = df.groupby("question_id")[a.metrica].mean().dropna()
    if por_q.size < 30:
        print(f"AVISO: solo hay {por_q.size} consultas con soporte en la entrada. La estimación de la heterogeneidad\n"
              "entre consultas será muy imprecisa. Recomendación: un piloto de las 180 consultas con soporte en 2 o 3\n"
              "configuraciones y 1 repetición (en modo dos-fases cuesta pocos dólares), o usar --sigma con un valor\n"
              "justificado.\n")
    p0 = float(df.groupby("config_id")[a.metrica].mean().median())
    # Heterogeneidad entre consultas en escala logit (con corrección por el ruido binomial aproximada)
    var_obs = float(np.var(logit(por_q.to_numpy()), ddof=1))
    n_por_q = df.groupby("question_id").size().mean()
    var_ruido = float(np.mean(1 / (n_por_q * np.clip(por_q, 0.02, 0.98) * (1 - np.clip(por_q, 0.02, 0.98)))))
    sigma_q = float(np.sqrt(max(var_obs - var_ruido, 0.05))) if a.sigma is None else a.sigma
    alfa = 0.05 / a.comparaciones
    rnd = np.random.default_rng(20261223)
    print(f"Piloto: {por_q.size} consultas con soporte; {a.metrica} mediana por configuración = {p0:.3f}; "
          f"desviación entre consultas (logit) = {sigma_q:.2f}")
    print(f"Supuesto: {a.n_consultas} consultas × {a.repeticiones} repeticiones × {a.promediar} configuración(es) promediada(s) por lado; alfa corregido = 0,05/{a.comparaciones} = {alfa:.4f}\n")

    def simular(delta):
        u = rnd.normal(0, sigma_q, size=(a.nsim, a.n_consultas))
        pa = expit(logit(p0) + u)
        pb = expit(logit(min(max(p0 + delta, 0.001), 0.999)) + u)
        r = (1 if a.determinista else a.repeticiones) * a.promediar
        ya = rnd.binomial(r, pa) / r
        yb = rnd.binomial(r, pb) / r
        return yb - ya

    print(f"{'Δ':>6}  {'potencia (diferencia)':>22}")
    for d in [float(x) for x in a.deltas.split(",")]:
        dif = simular(d)
        _, p = stats.ttest_1samp(dif, 0, axis=1)
        print(f"{d:>6.2f}  {np.mean(p < alfa):>22.2f}")

    dif = simular(0.0)   # configuraciones sin diferencia real: ¿se declaran equivalentes?
    n = dif.shape[1]
    m, ee = dif.mean(axis=1), dif.std(axis=1, ddof=1) / np.sqrt(n)
    p_tost = np.maximum(1 - stats.t.cdf((m + a.margen) / ee, n - 1), stats.t.cdf((m - a.margen) / ee, n - 1))
    print(f"\nPotencia del TOST (diferencia real 0, margen ±{a.margen}): {np.mean(p_tost < alfa):.2f}")
    print("\nLectura: una potencia de 0,80 o más suele considerarse adecuada. Si es menor para el Δ que te interesa,")
    print("decide con tu asesor si se acepta, si se reducen las comparaciones o si se aumentan repeticiones.")


if __name__ == "__main__":
    main()
