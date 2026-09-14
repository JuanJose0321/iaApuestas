#!/usr/bin/env python3
"""
Ronda 22 -- dias de descanso del ABRIDOR especifico (no del bullpen de
equipo, Ronda 17, que no tenia señal). El piloto 1
(`abridor_descanso_piloto.py`) encontro una señal real contra el ERA del
propio abridor: descanso largo (>=7 dias, tipicamente regreso de
lesion/IL, All-Star break o rotacion saltada) rinde peor que el descanso
estandar de 4-5 dias (+0.32 ERA, IC[+0.14,+0.51]). El descanso corto
(<=3 dias) practicamente no existe en la rotacion moderna de 5 hombres
(n=22 en 4 temporadas) -- no hay señal aprovechable ahi, solo en el
extremo de descanso largo.

Este script repite la validacion contra el target real (leccion de la
Ronda 17: un proxy -- el ERA del propio abridor -- puede no sobrevivir
contra lo que de verdad importa, las carreras que permite el EQUIPO
completo) y, si sobrevive, integra el ajuste al modelo completo como capa
aditiva sobre `defensa_home/away`, igual patron que la Ronda 17/18.

Fuente: ya esta en `data/raw/mlb_boxscores/` (Ronda 11/13), sin descarga
nueva -- `home_starter_id`/`away_starter_id` + date, rastreados por
pitcher_id (no por equipo, para no perder el track si un abridor es
canjeado).

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez, con bootstrap. Standalone, no toca produccion.

Uso:
    python backtest_mlb_descanso_abridor.py
"""
import sys
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025
from backtest_mlb_moneyline_pitcher_confirmar import cargar_cuotas_moneyline_2022_2025
from backtest_mlb_over_under_confirmar import cargar_cuotas_totales_2022_2025

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR
DESCANSO_ESTANDAR = 5  # centro de la ventana 4-5 dias, sin efecto medido


def _indexar_bullpen() -> dict:
    return {(g["date"], g["home_code"], g["away_code"]): g for g in mbd.cargar_todas()}


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    bullpen_idx = _indexar_bullpen()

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

    ultima_fecha_pitcher = {}

    pre = []  # (residual_runs, dias_descanso) para calibrar el ajuste
    registros_meta = []

    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        box = bullpen_idx.get((str(g["date"]), home, away))
        fecha = datetime.strptime(str(g["date"]), "%Y%m%d")

        h_pid = box["home_starter_id"] if box else None
        a_pid = box["away_starter_id"] if box else None
        dias_h = (fecha - ultima_fecha_pitcher[h_pid]).days if h_pid in ultima_fecha_pitcher else None
        dias_a = (fecha - ultima_fecha_pitcher[a_pid]).days if a_pid in ultima_fecha_pitcher else None
        dias_h = dias_h if (dias_h is not None and 1 <= dias_h <= 30) else None
        dias_a = dias_a if (dias_a is not None and 1 <= dias_a <= 30) else None

        if ok_base:
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            ataque_home_base = np.mean(anotadas[home]) / liga_avg
            ataque_away_base = np.mean(anotadas[away]) / liga_avg
            r_nb = dispersion.r_actual()

            lh_base = max(0.5, liga_avg * ataque_home_base * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away_base * defensa_home_base)

            if dias_h is not None:
                pre.append((g["away_runs"] - la_base, dias_h))  # dias_h afecta cuanto anota AWAY (defensa de home)
            if dias_a is not None:
                pre.append((g["home_runs"] - lh_base, dias_a))

            registros_meta.append({
                "g": g, "home": home, "away": away, "liga_avg": liga_avg, "r_nb": r_nb,
                "lh_base": lh_base, "la_base": la_base, "dias_h": dias_h, "dias_a": dias_a,
            })

        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))
        if h_pid is not None:
            ultima_fecha_pitcher[h_pid] = fecha
        if a_pid is not None:
            ultima_fecha_pitcher[a_pid] = fecha

    # ---- Piloto 2: ¿sobrevive contra el target real (carreras del equipo)? ----
    resid_arr = np.array([p[0] for p in pre])
    dias_arr = np.array([p[1] for p in pre], dtype=float)
    r = float(np.corrcoef(dias_arr, resid_arr)[0, 1])
    print(f"\nPiloto 2 -- n={len(pre)} lado-partido, correlacion dias_descanso vs residual de carreras permitidas: r={r:+.4f}")
    largo_mask = dias_arr >= 7
    estandar_mask = (dias_arr >= 4) & (dias_arr <= 6)
    print(f"  estandar (4-6d): n={estandar_mask.sum()} resid_prom={resid_arr[estandar_mask].mean():+.4f}")
    print(f"  largo (>=7d):    n={largo_mask.sum()} resid_prom={resid_arr[largo_mask].mean():+.4f}")
    rng = np.random.default_rng(221)
    a, b = resid_arr[largo_mask], resid_arr[estandar_mask]
    diffs = np.array([a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
                       for _ in range(5000)])
    print(f"  diferencia (largo-estandar): {diffs.mean():+.4f} [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]")

    # La señal es un SALTO a partir de 7+ dias (visto en el piloto 1: ERA
    # practicamente plana entre 5-6 dias, salta con 7+), no una rampa
    # lineal continua -- DELTA es la diferencia de medias de arriba.
    delta = float(resid_arr[largo_mask].mean() - resid_arr[estandar_mask].mean())
    print(f"  ajuste (salto en dias>=7): DELTA={delta:+.4f} carreras\n")

    # ---- Modelo completo ----
    registros = []
    for rm in registros_meta:
        g, home, away = rm["g"], rm["home"], rm["away"]
        lh_base, la_base = rm["lh_base"], rm["la_base"]
        dias_h, dias_a = rm["dias_h"], rm["dias_a"]

        ajuste_h = delta if (dias_h is not None and dias_h >= 7) else 0.0
        ajuste_a = delta if (dias_a is not None and dias_a >= 7) else 0.0
        lh_desc = max(0.5, lh_base + ajuste_a)   # dias_a (abridor away) afecta cuanto anota home
        la_desc = max(0.5, la_base + ajuste_h)   # dias_h (abridor home) afecta cuanto anota away

        m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, rm["r_nb"])
        m_desc = bm.generar_matriz_nb_carreras(lh_desc, la_desc, rm["r_nb"])

        registro = {
            "season": g["season"], "home": home, "away": away,
            "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
            "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
        }
        for tag, m in (("base", m_base), ("desc", m_desc)):
            registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
            registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

        cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
        if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
            registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

        cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
        if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
            for tag, m in (("base", m_base), ("desc", m_desc)):
                registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
            registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
            registro["total_line"] = cuota_tot["total"]

        registros.append(registro)

    print(f"2022-2025 evaluados con ajuste de descanso de abridor: {len(registros)}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=222):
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
    filtrados = [r for r in registros if f"{prefijo}_desc" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 78}\n{nombre_mercado} -- n={n}\n{'=' * 78}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in [("base", "Solo equipo (baseline)"), ("desc", "+ descanso de abridor")]:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:35} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':35} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    for clave, nombre in [("base", "Baseline"), ("desc", "+Descanso")]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre} vs mercado: acc {acc_diff:+.2f}pp brier {brier_diff:+.4f} gana_ambas={gana}")
    d_acc_b, d_brier_b = _bootstrap([r[f"{prefijo}_desc"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
    acc_diff_b = (resultados["desc"][0] - resultados["base"][0]) * 100
    brier_diff_b = resultados["desc"][1] - resultados["base"][1]
    gana_b = np.percentile(d_acc_b, 2.5) > 0 and np.percentile(d_brier_b, 97.5) < 0
    print(f"    +Descanso vs baseline: acc {acc_diff_b:+.2f}pp [{100*np.percentile(d_acc_b,2.5):+.2f},{100*np.percentile(d_acc_b,97.5):+.2f}]  "
          f"brier {brier_diff_b:+.4f} [{np.percentile(d_brier_b,2.5):+.4f},{np.percentile(d_brier_b,97.5):+.4f}]  gana_ambas={gana_b}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
