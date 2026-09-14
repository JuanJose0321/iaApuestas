#!/usr/bin/env python3
"""
Ronda 24 -- version completa del historial bateador-vs-abridor (BvP). El
piloto (`bvp_piloto.py`, n=83-140) encontro la correlacion mas fuerte de
todo el proyecto (r=+0.28 a +0.33) y sobrevivio un control de confusion
serio (`bvp_control_confusion.py`): el OPS historico contra el abridor
especifico de hoy sigue prediciendo carreras DESPUES de controlar por la
calidad general de bateo del equipo (coeficiente +6.52, IC[+3.29,+9.68]
en la muestra chica del piloto). Descarga completa en
`mlb_bvp_data.py` (1,022 bateadores, 106,538 pares bateador-abridor,
2022-2025).

Diseño: para cada equipo cada partido, `team_ops_bvp` = OPS promedio de
los titulares de HOY contra el abridor especifico rival, usando SOLO
temporadas anteriores a la actual (sin lookahead, mismo criterio que el
xERA de la Ronda 13) -- requiere al menos 5 de los 9 titulares con >=5
PA de historial previo contra ese pitcher (mismo umbral que el piloto).
El ajuste es aditivo sobre `lh`/`la` (igual patron que la Ronda 17/22):
BETA calibrado por regresion de `runs_reales - lh_base` contra
`team_ops_bvp`, sobre TODO el dataset 2022-2025 (mucho mas robusto que
el n=83 del piloto).

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez, con bootstrap. Standalone, no toca produccion.

Uso:
    python backtest_mlb_bvp.py
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd
import mlb_lineup_data as mld
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025
from backtest_mlb_moneyline_pitcher_confirmar import cargar_cuotas_moneyline_2022_2025
from backtest_mlb_over_under_confirmar import cargar_cuotas_totales_2022_2025
from mlb_bvp_data import ops_previo

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR
MIN_PA_HISTORIAL = 5
MIN_BATEADORES_CON_HISTORIAL = 5


def _indexar_bullpen() -> dict:
    return {(g["date"], g["home_code"], g["away_code"]): g for g in mbd.cargar_todas()}


def _team_ops_bvp(batters: list[int], pitcher_id: int | None, season: int) -> float | None:
    if pitcher_id is None:
        return None
    opss = []
    for b in batters:
        r = ops_previo(b, pitcher_id, antes_de_temporada=season, min_pa=MIN_PA_HISTORIAL)
        if r is not None:
            opss.append(r)
    if len(opss) >= MIN_BATEADORES_CON_HISTORIAL:
        return float(np.mean(opss))
    return None


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    bullpen_idx = _indexar_bullpen()
    lineup_idx = mld.cargar_todas()

    anotadas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    dispersion = bm.DispersionCarreras()

    for g in partidos_2011_2021:
        home = NICK_A_CODIGO_RETROSHEET.get(g["home"], g["home"])
        away = NICK_A_CODIGO_RETROSHEET.get(g["away"], g["away"])
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

    pre = []  # (residual, ops_bvp) para calibrar BETA
    registros_meta = []
    n_sin_box = n_sin_lineup = n_sin_ops = 0

    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        box = bullpen_idx.get((str(g["date"]), home, away))
        if box is None:
            n_sin_box += 1
        lineup = lineup_idx.get(box["gamePk"]) if box else None
        if box is not None and lineup is None:
            n_sin_lineup += 1

        if ok_base and box is not None and lineup is not None:
            ops_home = _team_ops_bvp(lineup["home_batters"], box.get("away_starter_id"), g["season"])
            ops_away = _team_ops_bvp(lineup["away_batters"], box.get("home_starter_id"), g["season"])

            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()
            ataque_home_base = np.mean(anotadas[home]) / liga_avg
            ataque_away_base = np.mean(anotadas[away]) / liga_avg

            lh_base = max(0.5, liga_avg * ataque_home_base * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away_base * defensa_home_base)

            if ops_home is not None:
                pre.append((g["home_runs"] - lh_base, ops_home))
            else:
                n_sin_ops += 1
            if ops_away is not None:
                pre.append((g["away_runs"] - la_base, ops_away))
            else:
                n_sin_ops += 1

            registros_meta.append({
                "g": g, "home": home, "away": away, "liga_avg": liga_avg, "r_nb": r_nb,
                "lh_base": lh_base, "la_base": la_base, "ops_home": ops_home, "ops_away": ops_away,
            })

        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

    # ---- Calibracion sobre TODO el dataset (mucho mas robusto que el piloto n=83) ----
    resid_arr = np.array([p[0] for p in pre])
    ops_arr = np.array([p[1] for p in pre])
    ops_prom_liga = float(ops_arr.mean())
    r = float(np.corrcoef(ops_arr, resid_arr)[0, 1])
    beta, intercepto = np.polyfit(ops_arr, resid_arr, 1)
    print(f"\nCalibracion BvP -- n={len(pre)} lado-partido (de {len(registros_meta)*2} posibles, "
          f"{n_sin_ops} sin historial suficiente)")
    print(f"  correlacion ops_bvp vs residual (sobre baseline de equipo): r={r:+.4f}")
    print(f"  regresion: residual = {intercepto:+.4f} + {beta:+.4f}*ops_bvp  (ops_bvp promedio liga: {ops_prom_liga:.3f})")
    p33, p67 = np.percentile(ops_arr, 33), np.percentile(ops_arr, 67)
    bajo, alto = resid_arr[ops_arr <= p33], resid_arr[ops_arr >= p67]
    rng = np.random.default_rng(24)
    diffs = np.array([alto[rng.integers(0, len(alto), len(alto))].mean() - bajo[rng.integers(0, len(bajo), len(bajo))].mean()
                       for _ in range(5000)])
    print(f"  tercil bajo OPS_bvp (<={p33:.3f}): n={len(bajo)} resid_prom={bajo.mean():+.4f}")
    print(f"  tercil alto OPS_bvp (>={p67:.3f}): n={len(alto)} resid_prom={alto.mean():+.4f}")
    print(f"  diferencia (alto-bajo): {diffs.mean():+.4f} [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]\n")

    # ---- Modelo completo ----
    registros = []
    for rm in registros_meta:
        g, home, away = rm["g"], rm["home"], rm["away"]
        lh_base, la_base = rm["lh_base"], rm["la_base"]
        ops_home, ops_away = rm["ops_home"], rm["ops_away"]

        ajuste_h = beta * (ops_home - ops_prom_liga) if ops_home is not None else 0.0
        ajuste_a = beta * (ops_away - ops_prom_liga) if ops_away is not None else 0.0
        lh_bvp = max(0.5, lh_base + ajuste_h)
        la_bvp = max(0.5, la_base + ajuste_a)

        m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, rm["r_nb"])
        m_bvp = bm.generar_matriz_nb_carreras(lh_bvp, la_bvp, rm["r_nb"])

        registro = {
            "season": g["season"], "home": home, "away": away,
            "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
            "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
        }
        for tag, m in (("base", m_base), ("bvp", m_bvp)):
            registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
            registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

        cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
        if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
            registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

        cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
        if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
            for tag, m in (("base", m_base), ("bvp", m_bvp)):
                registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
            registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
            registro["total_line"] = cuota_tot["total"]

        registros.append(registro)

    print(f"2022-2025 evaluados con ajuste BvP: {len(registros)} "
          f"(sin boxscore: {n_sin_box}, sin lineup: {n_sin_lineup})")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=241):
    rng = np.random.default_rng(seed)
    n = len(y)
    p_v, p_ref, y = np.array(p_v), np.array(p_ref), np.array(y)
    acc_v, acc_r = (p_v >= 0.5).astype(int) == y, (p_ref >= 0.5).astype(int) == y
    br_v, br_r = (p_v - y) ** 2, (p_ref - y) ** 2
    d_acc, d_brier = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_v[idx].mean() - acc_r[idx].mean())
        d_brier.append(br_v[idx].mean() - br_r[idx].mean())
    return np.array(d_acc), np.array(d_brier)


def _reportar(nombre_mercado, registros, prefijo, clave_mkt, margen_fn):
    filtrados = [r for r in registros if f"{prefijo}_bvp" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 78}\n{nombre_mercado} -- n={n}\n{'=' * 78}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in [("base", "Solo equipo (baseline)"), ("bvp", "+ BvP (bateador vs abridor)")]:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:35} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':35} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    for clave, nombre in [("base", "Baseline"), ("bvp", "+BvP")]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre} vs mercado: acc {acc_diff:+.2f}pp brier {brier_diff:+.4f} gana_ambas={gana}")
    d_acc_b, d_brier_b = _bootstrap([r[f"{prefijo}_bvp"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
    acc_diff_b = (resultados["bvp"][0] - resultados["base"][0]) * 100
    brier_diff_b = resultados["bvp"][1] - resultados["base"][1]
    gana_b = np.percentile(d_acc_b, 2.5) > 0 and np.percentile(d_brier_b, 97.5) < 0
    print(f"    +BvP vs baseline: acc {acc_diff_b:+.2f}pp [{100*np.percentile(d_acc_b,2.5):+.2f},{100*np.percentile(d_acc_b,97.5):+.2f}]  "
          f"brier {brier_diff_b:+.4f} [{np.percentile(d_brier_b,2.5):+.4f},{np.percentile(d_brier_b,97.5):+.4f}]  gana_ambas={gana_b}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
