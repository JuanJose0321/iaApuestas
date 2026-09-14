#!/usr/bin/env python3
"""
El usuario preguntó lo obvio que ninguna ronda anterior había probado
directamente: si abridor (Ronda 2/8), localía/park factor (Ronda 10) y
bullpen (Ronda 11) no ganan por separado, ¿sumados sí cierran la brecha?

Este script combina, dentro del MISMO modelo de carreras (Binomial
Negativa), los dos ajustes que viven en ese framework: park factor
(multiplica lh/la) + split abridor/bullpen (reemplaza defensa_home/away).
El abridor-Elo de la Ronda 2/8 NO entra aca -- es un modelo de clasificación
binaria (Elo -> probabilidad de ganar) completamente aparte del modelo de
carreras, combinarlo requeriría inventar una conversión Elo->carreras nunca
validada (ver nota al final de la ejecución). Lo que SÍ se puede combinar
sin inventar nada nuevo es localía + bullpen, así que es lo que se prueba
aca, sobre el mismo backtest walk-forward de siempre.

Standalone, no toca produccion.

Uso:
    python backtest_mlb_combinado.py
"""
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

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR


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

        if ok_bullpen and park_id is not None:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()
            pf = park.factor(park_id)

            era_ab_h = era_de(*map(sum, zip(*outs_er_abridor[home])))
            era_bp_h = era_de(*map(sum, zip(*outs_er_bullpen[home])))
            era_ab_a = era_de(*map(sum, zip(*outs_er_abridor[away])))
            era_bp_a = era_de(*map(sum, zip(*outs_er_bullpen[away])))
            liga_era_ab = era_de(tot_outs_ab, tot_er_ab)
            liga_era_bp = era_de(tot_outs_bp, tot_er_bp)
            outs_ab_h = sum(o for o, _ in outs_er_abridor[home]); outs_bp_h = sum(o for o, _ in outs_er_bullpen[home])
            outs_ab_a = sum(o for o, _ in outs_er_abridor[away]); outs_bp_a = sum(o for o, _ in outs_er_bullpen[away])
            frac_h = outs_ab_h / (outs_ab_h + outs_bp_h) if (outs_ab_h + outs_bp_h) > 0 else 0.58
            frac_a = outs_ab_a / (outs_ab_a + outs_bp_a) if (outs_ab_a + outs_bp_a) > 0 else 0.58
            defensa_home_bp = frac_h * (era_ab_h / liga_era_ab) + (1 - frac_h) * (era_bp_h / liga_era_bp)
            defensa_away_bp = frac_a * (era_ab_a / liga_era_ab) + (1 - frac_a) * (era_bp_a / liga_era_bp)

            # ---- variantes ----
            lh_base = max(0.5, liga_avg * ataque_home * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away * defensa_home_base)
            lh_bp = max(0.5, liga_avg * ataque_home * defensa_away_bp)
            la_bp = max(0.5, liga_avg * ataque_away * defensa_home_bp)
            lh_park = max(0.5, lh_base * pf)
            la_park = max(0.5, la_base * pf)
            lh_combo = max(0.5, lh_bp * pf)
            la_combo = max(0.5, la_bp * pf)

            m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, r_nb)
            m_park = bm.generar_matriz_nb_carreras(lh_park, la_park, r_nb)
            m_bp = bm.generar_matriz_nb_carreras(lh_bp, la_bp, r_nb)
            m_combo = bm.generar_matriz_nb_carreras(lh_combo, la_combo, r_nb)

            registro = {
                "season": g["season"], "home": home, "away": away, "date": g["date"],
                "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
                "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
            }
            for tag, m in (("base", m_base), ("park", m_park), ("bullpen", m_bp), ("combo", m_combo)):
                registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
                registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

            cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
            if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
                registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

            cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
            if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
                for tag, m in (("base", m_base), ("park", m_park), ("bullpen", m_bp), ("combo", m_combo)):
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

    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_mkt, y, n_boot=5000, seed=7):
    rng = np.random.default_rng(seed)
    n = len(y)
    p_v, p_mkt, y = np.array(p_v), np.array(p_mkt), np.array(y)
    acc_v, acc_m = (p_v >= 0.5).astype(int) == y, (p_mkt >= 0.5).astype(int) == y
    br_v, br_m = (p_v - y) ** 2, (p_mkt - y) ** 2
    d_acc, d_brier = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_v[idx].mean() - acc_m[idx].mean())
        d_brier.append(br_v[idx].mean() - br_m[idx].mean())
    return np.array(d_acc), np.array(d_brier)


def _reportar(nombre_mercado, registros, prefijo, clave_mkt, margen_fn):
    filtrados = [r for r in registros if f"{prefijo}_combo" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 78}\n{nombre_mercado} -- n={n}\n{'=' * 78}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    variantes = [("base", "Solo equipo (baseline)"), ("park", "+ localia"),
                 ("bullpen", "+ bullpen"), ("combo", "+ localia + bullpen (combinado)")]
    resultados = {}
    for clave, nombre in variantes:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:35} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':35} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    for clave, nombre in variantes:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre} vs mercado: acc {acc_diff:+.2f}pp brier {brier_diff:+.4f} gana_ambas={gana}")


if __name__ == "__main__":
    registros = ejecutar()
    print(f"Partidos evaluados (bullpen caliente Y park_id conocido): {len(registros)}")

    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
