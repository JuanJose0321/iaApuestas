#!/usr/bin/env python3
"""
Primer backtest real de Over/Under de MLB contra mercado real -- lo que
no se pudo hacer en la Ronda 2 porque el dataset de cuotas 2011-2021
solo traía UNA cuota combinada de total (ni over ni under por separado,
ver Ronda 2, Paso 3). La fuente nueva de la Ronda 7
(`ArnavSaraogi/mlb-odds-scraper`) SÍ trae `overOdds`/`underOdds` por
separado, por casa de apuestas, con apertura y cierre.

Continúa el walk-forward de tasas de anotación rolling y de dispersión
de la Binomial Negativa exactamente donde había quedado en
backtest_mlb_confirmar_reciente.py (Ronda 7) -- mismo estado, sin
reiniciar nada, evaluando ahora Over/Under en vez de run line para
2022-2025.

Standalone, no toca produccion.

Uso:
    python backtest_mlb_over_under_confirmar.py
"""
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
from backtest_mlb_confirmar_reciente import (
    FULLNAME_A_CODIGO_RETROSHEET,
    NICK_A_CODIGO_RETROSHEET,
    NUEVO_DATASET_PATH,
    ORDEN_LIBROS_PREFERIDO,
)


def cargar_cuotas_totales_2022_2025() -> dict:
    """{(fecha YYYYMMDD str, home_code, away_code) -> {"total","over_odds","under_odds","home_score","away_score"}}"""
    with open(NUEVO_DATASET_PATH, encoding="utf-8") as f:
        crudo = json.load(f)

    indice = {}
    for date_str, partidos in crudo.items():
        if int(date_str[:4]) < 2022:
            continue
        rs_date = date_str.replace("-", "")
        for g in partidos:
            gv = g.get("gameView", {})
            if gv.get("gameType") != "R":
                continue
            home_full, away_full = gv.get("homeTeam", {}).get("fullName"), gv.get("awayTeam", {}).get("fullName")
            hc, ac = FULLNAME_A_CODIGO_RETROSHEET.get(home_full), FULLNAME_A_CODIGO_RETROSHEET.get(away_full)
            hs, aws = gv.get("homeTeamScore"), gv.get("awayTeamScore")
            if hc is None or ac is None or hs is None or aws is None:
                continue
            totals = g.get("odds", {}).get("totals", [])
            elegido = None
            for libro in ORDEN_LIBROS_PREFERIDO:
                cands = [p for p in totals if p["sportsbook"] == libro]
                if cands:
                    elegido = cands[0]
                    break
            if elegido is None:
                continue
            indice[(rs_date, hc, ac)] = {
                "total": elegido["currentLine"]["total"],
                "over_odds": elegido["currentLine"]["overOdds"],
                "under_odds": elegido["currentLine"]["underOdds"],
                "home_score": hs, "away_score": aws,
            }
    return indice


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    cuotas_totales = cargar_cuotas_totales_2022_2025()
    print(f"Cuotas de totales 2022-2025 indexadas: {len(cuotas_totales)} partidos")

    # Reusa el mismo cargador de partidos 2022-2025 (equipos/marcador ya
    # verificados contra Retrosheet) del backtest de run line -- evita
    # duplicar esa verificación.
    from backtest_mlb_confirmar_reciente import cargar_partidos_2022_2025
    partidos_2022_2025 = cargar_partidos_2022_2025()

    anotadas = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    dispersion = bm.DispersionCarreras()

    for g in partidos_2011_2021:
        home = NICK_A_CODIGO_RETROSHEET.get(g["home"], g["home"])
        away = NICK_A_CODIGO_RETROSHEET.get(g["away"], g["away"])
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"]))
        dispersion.actualizar(float(g["away_runs"]))

    print(f"Estado tras replicar 2011-2021: r_nb={dispersion.r_actual():.2f}")

    registros = []
    n_sin_cuota_totales = 0
    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok = (len(anotadas[home]) >= bm.MIN_ROLLING_PARA_CONFIAR and len(permitidas[home]) >= bm.MIN_ROLLING_PARA_CONFIAR
              and len(anotadas[away]) >= bm.MIN_ROLLING_PARA_CONFIAR and len(permitidas[away]) >= bm.MIN_ROLLING_PARA_CONFIAR)
        cuota = cuotas_totales.get((str(g["date"]), home, away))
        if ok and cuota is not None:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            defensa_away = np.mean(permitidas[away]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home = np.mean(permitidas[home]) / liga_avg
            lh = max(0.5, liga_avg * ataque_home * defensa_away)
            la = max(0.5, liga_avg * ataque_away * defensa_home)
            r_nb = dispersion.r_actual()
            matriz_poisson = bm.generar_matriz_poisson_carreras(lh, la)
            matriz_nb = bm.generar_matriz_nb_carreras(lh, la, r_nb)

            linea = cuota["total"]
            real_total = g["home_runs"] + g["away_runs"]
            if real_total != linea:  # push exacto -- no se puede evaluar ganador/perdedor
                p_over_poisson = bm.prob_over(matriz_poisson, linea)
                p_over_nb = bm.prob_over(matriz_nb, linea)
                p_over_mkt, _ = bm.mercado_2vias(cuota["over_odds"], cuota["under_odds"])
                fue_over = 1 if real_total > linea else 0
                registros.append({
                    "season": g["season"], "p_poisson": p_over_poisson, "p_nb": p_over_nb,
                    "p_mercado": p_over_mkt, "y": fue_over,
                })
        elif ok and cuota is None:
            n_sin_cuota_totales += 1

        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"]))
        dispersion.actualizar(float(g["away_runs"]))

    print(f"2022-2025 sin cuota de totales en el dataset nuevo: {n_sin_cuota_totales}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p), np.array(y)
    acc = float(((p >= 0.5).astype(int) == y).mean())
    brier = float(((p - y) ** 2).mean())
    return acc, brier


def _bootstrap_vs_mercado(p_variante, p_mkt, y, n_boot=5000, seed=17):
    rng = np.random.default_rng(seed)
    n = len(y)
    p_variante, p_mkt, y = np.array(p_variante), np.array(p_mkt), np.array(y)
    acc_v = (p_variante >= 0.5).astype(int) == y
    acc_m = (p_mkt >= 0.5).astype(int) == y
    brier_v = (p_variante - y) ** 2
    brier_m = (p_mkt - y) ** 2
    d_acc, d_brier = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_v[idx].mean() - acc_m[idx].mean())
        d_brier.append(brier_v[idx].mean() - brier_m[idx].mean())
    return np.array(d_acc), np.array(d_brier)


if __name__ == "__main__":
    registros = ejecutar()
    n = len(registros)
    y = [r["y"] for r in registros]

    print(f"\nOVER/UNDER 2022-2025 contra mercado REAL (cuotas separadas por primera vez) -- n={n}")
    print(f"{'Variante':30} {'Accuracy':>10} {'Brier':>10}")
    resultados = {}
    for clave, nombre in [("p_poisson", "Poisson"), ("p_nb", "Binomial Negativa"), ("p_mercado", "Mercado real (vig-removed)")]:
        acc, brier = _acc_brier([r[clave] for r in registros], y)
        resultados[clave] = (acc, brier)
        print(f"{nombre:30} {acc*100:9.2f}% {brier:10.4f}")

    for clave, nombre in [("p_poisson", "Poisson"), ("p_nb", "Binomial Negativa")]:
        d_acc, d_brier = _bootstrap_vs_mercado([r[clave] for r in registros], [r["p_mercado"] for r in registros], y)
        acc_diff = (resultados[clave][0] - resultados["p_mercado"][0]) * 100
        brier_diff = resultados[clave][1] - resultados["p_mercado"][1]
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"\n{nombre} vs. mercado: accuracy {acc_diff:+.2f}pp "
              f"[{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  "
              f"gana_ambas={gana}")
