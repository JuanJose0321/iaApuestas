#!/usr/bin/env python3
"""
Ronda 16: el usuario pidio combinar TODO lo que alguna vez ayudo o casi
ayudo -- localia/park factor (Ronda 10), split abridor/bullpen (Ronda 11)
y xERA de abridor de temporada anterior (Ronda 13, la unica variable que
mejoro el baseline sola) -- en un solo modelo, y si no gana, ir sacando
piezas una por una para ver cual aporta y cual resta.

Importante: las Rondas 10-13 evaluaron cada pieza sobre muestras distintas
(cada una exige que sus propios datos esten disponibles). Para que la
comparacion sea justa, este script filtra a la INTERSECCION de todos los
requisitos (rolling de equipo, bullpen rolling, park_id conocido, xERA de
temporada anterior de ambos abridores) y recalcula las 6 variantes sobre
exactamente el mismo conjunto de partidos:

  base        -- solo equipo (rolling de carreras anotadas/permitidas)
  park        -- base * park factor                              (Ronda 10)
  bullpen     -- split abridor(ERA rolling generico)/bullpen(ERA)  (Ronda 11)
  xera        -- split abridor(xERA temporada anterior)/bullpen(ERA) (Ronda 13)
  park_bullpen -- bullpen * park factor                           (Ronda 12 "combo")
  full        -- xera * park factor  (localia + bullpen + xERA, TODO junto -- NUNCA probado)

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez (bootstrap). Standalone, no toca produccion.

Uso:
    python backtest_mlb_combinado_total.py
"""
import csv as csv_mod
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd
from backtest_mlb_bullpen import era_de
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025
from backtest_mlb_moneyline_pitcher_confirmar import cargar_cuotas_moneyline_2022_2025
from backtest_mlb_over_under_confirmar import cargar_cuotas_totales_2022_2025
from backtest_mlb_variables_adicionales import ParkFactor, cargar_todo_2011_2025_con_park

REPO = Path(__file__).resolve().parent
ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR
XERA_TEMPORADAS = (2021, 2022, 2023, 2024, 2025)


def _cargar_xera(year: int) -> dict:
    path = REPO / "data" / "raw" / f"statcast_xera_pitcher_{year}.csv"
    out = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8-sig") as f:
        for row in csv_mod.DictReader(f):
            try:
                out[int(row["player_id"])] = float(row["xera"])
            except (ValueError, KeyError):
                continue
    return out


def _liga_avg_xera(xera_por_pitcher: dict) -> float:
    vals = list(xera_por_pitcher.values())
    return float(np.mean(vals)) if vals else 4.30


def _indexar_bullpen() -> dict:
    return {(g["date"], g["home_code"], g["away_code"]): g for g in mbd.cargar_todas()}


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    partidos_todo_park = cargar_todo_2011_2025_con_park()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    bullpen_idx = _indexar_bullpen()
    park_por_partido = {(g["date"], g["home_code"], g["away_code"]): g["park_id"] for g in partidos_todo_park}

    xera_por_temporada = {y: _cargar_xera(y) for y in XERA_TEMPORADAS}
    liga_xera_por_temporada = {y: _liga_avg_xera(d) for y, d in xera_por_temporada.items()}

    anotadas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    dispersion = bm.DispersionCarreras()
    park = ParkFactor()

    for g in partidos_todo_park:
        if g["season"] > 2021:
            break
        park.actualizar(g["park_id"], g["home_score"] + g["away_score"])

    for g in partidos_2011_2021:
        home = NICK_A_CODIGO_RETROSHEET.get(g["home"], g["home"])
        away = NICK_A_CODIGO_RETROSHEET.get(g["away"], g["away"])
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

    outs_er_abridor = defaultdict(lambda: deque(maxlen=ROLLING_N))
    outs_er_bullpen = defaultdict(lambda: deque(maxlen=ROLLING_N))
    tot_outs_ab, tot_er_ab, tot_outs_bp, tot_er_bp = 0.0, 0.0, 0.0, 0.0

    registros = []
    n_sin_park = n_sin_bullpen_roll = n_sin_xera = 0

    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        box = bullpen_idx.get((str(g["date"]), home, away))
        ok_bullpen = (ok_base and box is not None
                      and len(outs_er_abridor[home]) >= MIN_ROLLING and len(outs_er_bullpen[home]) >= MIN_ROLLING
                      and len(outs_er_abridor[away]) >= MIN_ROLLING and len(outs_er_bullpen[away]) >= MIN_ROLLING
                      and tot_outs_ab > 0 and tot_outs_bp > 0)
        park_id = park_por_partido.get((str(g["date"]), home, away))

        xera_prev = xera_por_temporada.get(g["season"] - 1, {})
        liga_xera_prev = liga_xera_por_temporada.get(g["season"] - 1, 4.30)
        h_sp_id = box["home_starter_id"] if box else None
        a_sp_id = box["away_starter_id"] if box else None
        h_xera = xera_prev.get(h_sp_id) if h_sp_id else None
        a_xera = xera_prev.get(a_sp_id) if a_sp_id else None

        if ok_bullpen and park_id is None:
            n_sin_park += 1
        elif ok_bullpen and park_id is not None and (h_xera is None or a_xera is None):
            n_sin_xera += 1
        elif not ok_bullpen and box is not None:
            n_sin_bullpen_roll += 1

        if ok_bullpen and park_id is not None and h_xera is not None and a_xera is not None:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()
            pf = park.factor(park_id)

            era_ab_h = era_de(*map(sum, zip(*outs_er_abridor[home])))
            era_ab_a = era_de(*map(sum, zip(*outs_er_abridor[away])))
            era_bp_h = era_de(*map(sum, zip(*outs_er_bullpen[home])))
            era_bp_a = era_de(*map(sum, zip(*outs_er_bullpen[away])))
            liga_era_ab = era_de(tot_outs_ab, tot_er_ab)
            liga_era_bp = era_de(tot_outs_bp, tot_er_bp)

            outs_ab_h = sum(o for o, _ in outs_er_abridor[home]); outs_bp_h = sum(o for o, _ in outs_er_bullpen[home])
            outs_ab_a = sum(o for o, _ in outs_er_abridor[away]); outs_bp_a = sum(o for o, _ in outs_er_bullpen[away])
            frac_h = outs_ab_h / (outs_ab_h + outs_bp_h) if (outs_ab_h + outs_bp_h) > 0 else 0.58
            frac_a = outs_ab_a / (outs_ab_a + outs_bp_a) if (outs_ab_a + outs_bp_a) > 0 else 0.58

            defensa_home_bp = frac_h * (era_ab_h / liga_era_ab) + (1 - frac_h) * (era_bp_h / liga_era_bp)
            defensa_away_bp = frac_a * (era_ab_a / liga_era_ab) + (1 - frac_a) * (era_bp_a / liga_era_bp)

            factor_xera_h = h_xera / liga_xera_prev
            factor_xera_a = a_xera / liga_xera_prev
            defensa_home_xera = frac_h * factor_xera_h + (1 - frac_h) * (era_bp_h / liga_era_bp)
            defensa_away_xera = frac_a * factor_xera_a + (1 - frac_a) * (era_bp_a / liga_era_bp)

            lh_base = max(0.5, liga_avg * ataque_home * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away * defensa_home_base)
            lh_park = max(0.5, lh_base * pf)
            la_park = max(0.5, la_base * pf)
            lh_bullpen = max(0.5, liga_avg * ataque_home * defensa_away_bp)
            la_bullpen = max(0.5, liga_avg * ataque_away * defensa_home_bp)
            lh_xera = max(0.5, liga_avg * ataque_home * defensa_away_xera)
            la_xera = max(0.5, liga_avg * ataque_away * defensa_home_xera)
            lh_park_bullpen = max(0.5, lh_bullpen * pf)
            la_park_bullpen = max(0.5, la_bullpen * pf)
            lh_full = max(0.5, lh_xera * pf)
            la_full = max(0.5, la_xera * pf)

            variantes_lh_la = {
                "base": (lh_base, la_base), "park": (lh_park, la_park),
                "bullpen": (lh_bullpen, la_bullpen), "xera": (lh_xera, la_xera),
                "park_bullpen": (lh_park_bullpen, la_park_bullpen), "full": (lh_full, la_full),
            }

            registro = {
                "season": g["season"], "home": home, "away": away,
                "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
                "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
            }
            matrices = {}
            for tag, (lh, la) in variantes_lh_la.items():
                m = bm.generar_matriz_nb_carreras(lh, la, r_nb)
                matrices[tag] = m
                registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
                registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

            cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
            if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
                registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

            cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
            if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
                for tag, m in matrices.items():
                    registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
                registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
                registro["total_line"] = cuota_tot["total"]

            registros.append(registro)

        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))
        if park_id is not None:
            park.actualizar(park_id, g["home_runs"] + g["away_runs"])
        if box is not None:
            outs_er_abridor[home].append((box["home_starter_outs"], box["home_starter_er"]))
            outs_er_bullpen[home].append((box["home_bullpen_outs"], box["home_bullpen_er"]))
            outs_er_abridor[away].append((box["away_starter_outs"], box["away_starter_er"]))
            outs_er_bullpen[away].append((box["away_bullpen_outs"], box["away_bullpen_er"]))
            tot_outs_ab += box["home_starter_outs"] + box["away_starter_outs"]
            tot_er_ab += box["home_starter_er"] + box["away_starter_er"]
            tot_outs_bp += box["home_bullpen_outs"] + box["away_bullpen_outs"]
            tot_er_bp += box["home_bullpen_er"] + box["away_bullpen_er"]

    print(f"2022-2025 evaluados con TODAS las piezas disponibles (localia+bullpen+xERA): {len(registros)}")
    print(f"  bullpen rolling aun no caliente: {n_sin_bullpen_roll} | sin park_id: {n_sin_park} | "
          f"con park pero sin xERA de temporada anterior: {n_sin_xera}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=97):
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


VARIANTES = [
    ("base", "Solo equipo (baseline)"),
    ("park", "+ localia"),
    ("bullpen", "+ bullpen (ERA split, sin xERA)"),
    ("xera", "+ xERA abridor + bullpen"),
    ("park_bullpen", "+ localia + bullpen"),
    ("full", "+ localia + bullpen + xERA (TODO junto)"),
]


def _reportar(nombre_mercado, registros, prefijo, clave_mkt, margen_fn):
    filtrados = [r for r in registros if f"{prefijo}_full" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 88}\n{nombre_mercado} -- n={n}\n{'=' * 88}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in VARIANTES:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:45} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':45} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    print("  -- vs mercado --")
    for clave, nombre in VARIANTES:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre:45} acc {acc_diff:+.2f}pp  brier {brier_diff:+.4f}  gana_ambas={gana}")
    print("  -- vs baseline --")
    for clave, nombre in VARIANTES[1:]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - resultados["base"][0]) * 100
        brier_diff = resultados[clave][1] - resultados["base"][1]
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre:45} acc {acc_diff:+.2f}pp [{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  gana_ambas={gana}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
