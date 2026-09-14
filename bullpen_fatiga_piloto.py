#!/usr/bin/env python3
"""
Ronda 17 (piloto barato, Statcast/clima/alineacion/fatiga eran las 3 lineas
pendientes de la Ronda 13): fatiga de bullpen de CORTO PLAZO -- no es la
misma señal que el ERA rolling de 20 partidos ya probado y descartado
(Ronda 11): esa mide CALIDAD del bullpen a mediano plazo, esta mide
DESCANSO reciente (cuantas entradas tiro el bullpen en su(s) ultimo(s)
partido(s) y cuantos dias de descanso tuvo), sin necesidad de ninguna
fuente nueva -- ya esta en data/raw/mlb_boxscores/ (Ronda 11).

Antes de meter esto al modelo de carreras completo (que exigiria diseñar
un factor multiplicativo nuevo), se prueba primero si la señal EXISTE:
para cada partido con suficiente historial, se calcula cuanto se desvia
el ERA real del bullpen de HOY respecto a su propio ERA rolling de
calidad (residual = era_hoy - era_rolling_previo) y se correlaciona ese
residual con la carga reciente (entradas tiradas por el bullpen en su
ultimo partido / ultimos 2 partidos) y con los dias de descanso. Si la
fatiga fuera real, un bullpen sobrecargado recientemente deberia
desviarse hacia PEOR (residual positivo, mas carreras de las que su
calidad de base predice).

Uso:
    python bullpen_fatiga_piloto.py
"""
import sys
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR
MIN_OUTS_HOY = 3  # al menos 1 entrada de bullpen para que el ERA de hoy tenga algun sentido


def era_de(outs: float, er: float) -> float:
    return 27.0 * er / outs if outs > 0 else 0.0


def construir_registros():
    juegos = mbd.cargar_todas()  # ya ordenados por (date, gamePk)
    rolling_bp = defaultdict(lambda: deque(maxlen=ROLLING_N))
    ult_fecha = {}
    ult_outs = defaultdict(lambda: None)
    penult_outs = defaultdict(lambda: None)

    registros = []
    for g in juegos:
        fecha = datetime.strptime(g["date"], "%Y%m%d")
        for lado, rival in (("home", "away"), ("away", "home")):
            team = g[f"{lado}_code"]
            outs_hoy = g[f"{lado}_bullpen_outs"]
            er_hoy = g[f"{lado}_bullpen_er"]

            rolling = rolling_bp[team]
            if (len(rolling) >= MIN_ROLLING and outs_hoy >= MIN_OUTS_HOY
                    and team in ult_fecha and ult_outs[team] is not None):
                tot_outs = sum(o for o, _ in rolling)
                tot_er = sum(e for _, e in rolling)
                era_base = era_de(tot_outs, tot_er)
                era_hoy = era_de(outs_hoy, er_hoy)
                dias_descanso = (fecha - ult_fecha[team]).days
                carga_ultimo = ult_outs[team]
                carga_ultimos2 = ult_outs[team] + (penult_outs[team] or 0)
                registros.append({
                    "team": team, "date": g["date"], "residual": era_hoy - era_base,
                    "era_base": era_base, "era_hoy": era_hoy,
                    "dias_descanso": dias_descanso,
                    "carga_ultimo": carga_ultimo, "carga_ultimos2": carga_ultimos2,
                })

            rolling.append((outs_hoy, er_hoy))
            penult_outs[team] = ult_outs[team]
            ult_outs[team] = outs_hoy
            ult_fecha[team] = fecha

    return registros


def _pearson(x, y):
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    return float(np.corrcoef(x, y)[0, 1])


def _bootstrap_diff_medias(a, b, n_boot=5000, seed=17):
    rng = np.random.default_rng(seed)
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = a[rng.integers(0, len(a), len(a))]
        sb = b[rng.integers(0, len(b), len(b))]
        diffs[i] = sa.mean() - sb.mean()
    return diffs


def analizar(registros):
    n = len(registros)
    print(f"Partidos-equipo evaluados: {n}")
    resid = [r["residual"] for r in registros]
    print(f"Residual promedio general: {np.mean(resid):+.3f} (deberia ser ~0 si el rolling no tiene sesgo)")

    for clave, nombre in [("carga_ultimo", "carga bullpen ultimo partido (outs)"),
                           ("carga_ultimos2", "carga bullpen ultimos 2 partidos (outs)"),
                           ("dias_descanso", "dias de descanso desde el partido anterior")]:
        r = _pearson([x[clave] for x in registros], resid)
        print(f"  correlacion residual vs {nombre}: r={r:+.4f}")

    print("\n-- Back-to-back (0-1 dias descanso) vs con descanso (>=2 dias) --")
    b2b = [r["residual"] for r in registros if r["dias_descanso"] <= 1]
    descansado = [r["residual"] for r in registros if r["dias_descanso"] >= 2]
    print(f"  back-to-back: n={len(b2b)} residual_prom={np.mean(b2b):+.4f}")
    print(f"  descansado:   n={len(descansado)} residual_prom={np.mean(descansado):+.4f}")
    diffs = _bootstrap_diff_medias(b2b, descansado)
    print(f"  diferencia (b2b - descansado): {np.mean(diffs):+.4f} "
          f"[{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]")

    print("\n-- Carga ultimos 2 partidos: tercil alto vs tercil bajo --")
    cargas = sorted(r["carga_ultimos2"] for r in registros)
    p33, p67 = cargas[len(cargas)//3], cargas[2*len(cargas)//3]
    bajo = [r["residual"] for r in registros if r["carga_ultimos2"] <= p33]
    alto = [r["residual"] for r in registros if r["carga_ultimos2"] >= p67]
    print(f"  tercil bajo (<={p33} outs): n={len(bajo)} residual_prom={np.mean(bajo):+.4f}")
    print(f"  tercil alto (>={p67} outs): n={len(alto)} residual_prom={np.mean(alto):+.4f}")
    diffs2 = _bootstrap_diff_medias(alto, bajo)
    print(f"  diferencia (alto - bajo): {np.mean(diffs2):+.4f} "
          f"[{np.percentile(diffs2,2.5):+.4f}, {np.percentile(diffs2,97.5):+.4f}]")


if __name__ == "__main__":
    registros = construir_registros()
    analizar(registros)
