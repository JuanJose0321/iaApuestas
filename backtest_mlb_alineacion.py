#!/usr/bin/env python3
"""
Ronda 19 -- alineacion real (version acotada): split ofensivo de EQUIPO
segun la mano del abridor rival (zurdo/derecho), en vez de la alineacion
completa de bateadores (que exigiria re-descargar cada boxscore para
`battingOrder` + handedness de cada bateador -- mucho mas pesado y con
ventana de disponibilidad real de solo 1-3 horas antes del partido, ver
Ronda 13). El split de plataforma a nivel de equipo es una señal de
sabermetria bien establecida, mucho mas barata de probar primero.

Fuente: `mlb_pitcher_hand_data.py` (mano de cada abridor, cacheable para
siempre) cruzada con `home_starter_id`/`away_starter_id` de
`data/raw/mlb_boxscores/` (Ronda 11/13).

Diseño: en vez de `ataque_home_base` (promedio rolling de carreras
anotadas SIN distinguir la mano del abridor rival), se usa
`ataque_home_split` -- promedio rolling de carreras anotadas
ESPECIFICAMENTE contra abridores de la misma mano que el abridor de HOY,
normalizado por el promedio de liga contra esa mano (no el promedio de
liga general, para no mezclar escalas). Requiere minimo
`MIN_ROLLING_SPLIT` partidos contra esa mano especifica antes de confiar
(las ventanas contra zurdos tardan mas en calentar -- solo ~30% de los
abridores son zurdos).

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez, con bootstrap. Standalone, no toca produccion.

Uso:
    python backtest_mlb_alineacion.py
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd
import mlb_pitcher_hand_data as mphd
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025
from backtest_mlb_moneyline_pitcher_confirmar import cargar_cuotas_moneyline_2022_2025
from backtest_mlb_over_under_confirmar import cargar_cuotas_totales_2022_2025

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR
ROLLING_N_SPLIT = 25
MIN_ROLLING_SPLIT = 8


def _indexar_bullpen() -> dict:
    return {(g["date"], g["home_code"], g["away_code"]): g for g in mbd.cargar_todas()}


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    bullpen_idx = _indexar_bullpen()
    mano = mphd.cargar()
    print(f"Pitchers con mano cacheada: {len(mano)}")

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

    anotadas_vs_mano = defaultdict(lambda: {"L": deque(maxlen=ROLLING_N_SPLIT), "R": deque(maxlen=ROLLING_N_SPLIT)})
    suma_liga_mano = {"L": 0.0, "R": 0.0}
    n_liga_mano = {"L": 0, "R": 0}

    registros = []
    n_sin_box = n_sin_mano = n_sin_split_calentado = 0

    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        box = bullpen_idx.get((str(g["date"]), home, away))
        if box is None:
            n_sin_box += 1
        h_hand = mano.get(box["home_starter_id"]) if box else None
        a_hand = mano.get(box["away_starter_id"]) if box else None
        if box is not None and (h_hand is None or a_hand is None):
            n_sin_mano += 1
        h_hand = h_hand if h_hand in ("L", "R") else None  # descarta switch-pitchers ambiguos (rarisimo)
        a_hand = a_hand if a_hand in ("L", "R") else None

        ok_split = (ok_base and h_hand is not None and a_hand is not None
                    and len(anotadas_vs_mano[home][a_hand]) >= MIN_ROLLING_SPLIT
                    and len(anotadas_vs_mano[away][h_hand]) >= MIN_ROLLING_SPLIT
                    and n_liga_mano[a_hand] > 0 and n_liga_mano[h_hand] > 0)
        if ok_base and box is not None and h_hand is not None and a_hand is not None and not ok_split:
            n_sin_split_calentado += 1

        if ok_split:
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()

            ataque_home_base = np.mean(anotadas[home]) / liga_avg
            ataque_away_base = np.mean(anotadas[away]) / liga_avg

            liga_avg_vs_a = suma_liga_mano[a_hand] / n_liga_mano[a_hand]
            liga_avg_vs_h = suma_liga_mano[h_hand] / n_liga_mano[h_hand]
            ataque_home_split = np.mean(anotadas_vs_mano[home][a_hand]) / liga_avg_vs_a
            ataque_away_split = np.mean(anotadas_vs_mano[away][h_hand]) / liga_avg_vs_h

            lh_base = max(0.5, liga_avg * ataque_home_base * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away_base * defensa_home_base)
            lh_split = max(0.5, liga_avg * ataque_home_split * defensa_away_base)
            la_split = max(0.5, liga_avg * ataque_away_split * defensa_home_base)

            m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, r_nb)
            m_split = bm.generar_matriz_nb_carreras(lh_split, la_split, r_nb)

            registro = {
                "season": g["season"], "home": home, "away": away,
                "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
                "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
            }
            for tag, m in (("base", m_base), ("split", m_split)):
                registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
                registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

            cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
            if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
                registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

            cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
            if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
                for tag, m in (("base", m_base), ("split", m_split)):
                    registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
                registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
                registro["total_line"] = cuota_tot["total"]

            registros.append(registro)

        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))
        if a_hand is not None:
            anotadas_vs_mano[home][a_hand].append(g["home_runs"])
        if h_hand is not None:
            anotadas_vs_mano[away][h_hand].append(g["away_runs"])
        if a_hand is not None:
            suma_liga_mano[a_hand] += g["home_runs"]; n_liga_mano[a_hand] += 1
        if h_hand is not None:
            suma_liga_mano[h_hand] += g["away_runs"]; n_liga_mano[h_hand] += 1

    print(f"2022-2025 evaluados con split de plataforma: {len(registros)}")
    print(f"  sin boxscore: {n_sin_box} | sin mano de algun abridor: {n_sin_mano} | "
          f"con mano pero split aun no calentado: {n_sin_split_calentado}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=191):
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
    filtrados = [r for r in registros if f"{prefijo}_split" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 78}\n{nombre_mercado} -- n={n}\n{'=' * 78}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in [("base", "Solo equipo (baseline)"), ("split", "+ split plataforma (zurdo/derecho)")]:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:42} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':42} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    for clave, nombre in [("base", "Baseline"), ("split", "+Split")]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre} vs mercado: acc {acc_diff:+.2f}pp brier {brier_diff:+.4f} gana_ambas={gana}")
    d_acc_b, d_brier_b = _bootstrap([r[f"{prefijo}_split"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
    acc_diff_b = (resultados["split"][0] - resultados["base"][0]) * 100
    brier_diff_b = resultados["split"][1] - resultados["base"][1]
    gana_b = np.percentile(d_acc_b, 2.5) > 0 and np.percentile(d_brier_b, 97.5) < 0
    print(f"    +Split vs baseline: acc {acc_diff_b:+.2f}pp [{100*np.percentile(d_acc_b,2.5):+.2f},{100*np.percentile(d_acc_b,97.5):+.2f}]  "
          f"brier {brier_diff_b:+.4f} [{np.percentile(d_brier_b,2.5):+.4f},{np.percentile(d_brier_b,97.5):+.4f}]  gana_ambas={gana_b}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
