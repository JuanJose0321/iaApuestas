#!/usr/bin/env python3
"""
Ronda 23: combina las dos variables que mejoraron el Brier con
significancia en los 3 mercados por separado -- split de plataforma por
equipo (Ronda 19) y descanso largo del abridor especifico (Ronda 22) --
para ver si sumadas cruzan el umbral que ninguna cruzo sola. Mismo patron
de ablation que la Ronda 16: 4 variantes sobre la MISMA muestra exacta
(la de la Ronda 19, que es la mas restrictiva de las dos porque exige
rolling de plataforma calentado) para que la comparacion sea justa.

  base     -- solo equipo (rolling de carreras anotadas/permitidas)
  split    -- ataque ajustado por mano del abridor rival           (Ronda 19)
  descanso -- defensa ajustada por descanso largo (>=7d) del abridor (Ronda 22)
  combo    -- split + descanso juntos (NUNCA probado)

DELTA_DESCANSO reusa el valor ya calibrado en la Ronda 22 (+0.2133
carreras, escalon en dias_descanso>=7) -- no se recalibra aca, es la
misma constante fisica.

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez, con bootstrap. Standalone, no toca produccion.

Uso:
    python backtest_mlb_split_descanso.py
"""
import sys
from collections import defaultdict, deque
from datetime import datetime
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
DELTA_DESCANSO = 0.2133  # calibrado en la Ronda 22


def _indexar_bullpen() -> dict:
    return {(g["date"], g["home_code"], g["away_code"]): g for g in mbd.cargar_todas()}


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    bullpen_idx = _indexar_bullpen()
    mano = mphd.cargar()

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
    ultima_fecha_pitcher = {}

    registros = []
    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        box = bullpen_idx.get((str(g["date"]), home, away))
        fecha = datetime.strptime(str(g["date"]), "%Y%m%d")
        h_pid = box["home_starter_id"] if box else None
        a_pid = box["away_starter_id"] if box else None
        h_hand = mano.get(h_pid) if h_pid else None
        a_hand = mano.get(a_pid) if a_pid else None
        h_hand = h_hand if h_hand in ("L", "R") else None
        a_hand = a_hand if a_hand in ("L", "R") else None

        ok_split = (ok_base and h_hand is not None and a_hand is not None
                    and len(anotadas_vs_mano[home][a_hand]) >= MIN_ROLLING_SPLIT
                    and len(anotadas_vs_mano[away][h_hand]) >= MIN_ROLLING_SPLIT
                    and n_liga_mano[a_hand] > 0 and n_liga_mano[h_hand] > 0)

        dias_h = (fecha - ultima_fecha_pitcher[h_pid]).days if h_pid in ultima_fecha_pitcher else None
        dias_a = (fecha - ultima_fecha_pitcher[a_pid]).days if a_pid in ultima_fecha_pitcher else None
        dias_h = dias_h if (dias_h is not None and 1 <= dias_h <= 30) else None
        dias_a = dias_a if (dias_a is not None and 1 <= dias_a <= 30) else None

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

            ajuste_h = DELTA_DESCANSO if (dias_h is not None and dias_h >= 7) else 0.0
            ajuste_a = DELTA_DESCANSO if (dias_a is not None and dias_a >= 7) else 0.0

            lh_base = max(0.5, liga_avg * ataque_home_base * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away_base * defensa_home_base)
            lh_split = max(0.5, liga_avg * ataque_home_split * defensa_away_base)
            la_split = max(0.5, liga_avg * ataque_away_split * defensa_home_base)
            lh_descanso = max(0.5, lh_base + ajuste_a)
            la_descanso = max(0.5, la_base + ajuste_h)
            lh_combo = max(0.5, liga_avg * ataque_home_split * defensa_away_base + ajuste_a)
            la_combo = max(0.5, liga_avg * ataque_away_split * defensa_home_base + ajuste_h)

            variantes_lh_la = {
                "base": (lh_base, la_base), "split": (lh_split, la_split),
                "descanso": (lh_descanso, la_descanso), "combo": (lh_combo, la_combo),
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
        if a_hand is not None:
            anotadas_vs_mano[home][a_hand].append(g["home_runs"])
            suma_liga_mano[a_hand] += g["home_runs"]; n_liga_mano[a_hand] += 1
        if h_hand is not None:
            anotadas_vs_mano[away][h_hand].append(g["away_runs"])
            suma_liga_mano[h_hand] += g["away_runs"]; n_liga_mano[h_hand] += 1
        if h_pid is not None:
            ultima_fecha_pitcher[h_pid] = fecha
        if a_pid is not None:
            ultima_fecha_pitcher[a_pid] = fecha

    print(f"2022-2025 evaluados con split+descanso: {len(registros)}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=231):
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


VARIANTES = [("base", "Solo equipo (baseline)"), ("split", "+ split plataforma (Ronda 19)"),
             ("descanso", "+ descanso abridor (Ronda 22)"), ("combo", "+ split + descanso (TODO junto)")]


def _reportar(nombre_mercado, registros, prefijo, clave_mkt, margen_fn):
    filtrados = [r for r in registros if f"{prefijo}_combo" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 88}\n{nombre_mercado} -- n={n}\n{'=' * 88}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in VARIANTES:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:40} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':40} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    print("  -- vs mercado --")
    for clave, nombre in VARIANTES:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre:40} acc {acc_diff:+.2f}pp  brier {brier_diff:+.4f}  gana_ambas={gana}")
    print("  -- vs baseline --")
    for clave, nombre in VARIANTES[1:]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - resultados["base"][0]) * 100
        brier_diff = resultados[clave][1] - resultados["base"][1]
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre:40} acc {acc_diff:+.2f}pp [{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  gana_ambas={gana}")
    print("  -- combo vs split / combo vs descanso --")
    for otro, nombre in [("split", "combo vs split"), ("descanso", "combo vs descanso")]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_combo"] for r in filtrados], [r[f"{prefijo}_{otro}"] for r in filtrados], y)
        acc_diff = (resultados["combo"][0] - resultados[otro][0]) * 100
        brier_diff = resultados["combo"][1] - resultados[otro][1]
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre:40} acc {acc_diff:+.2f}pp [{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  gana_ambas={gana}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
