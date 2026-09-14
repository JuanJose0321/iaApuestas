#!/usr/bin/env python3
"""
Ronda 17 -- fatiga de bullpen de corto plazo, la ultima de las 3 lineas
pendientes de la Ronda 13 que se prueba de forma completa (clima y
alineacion real quedan para otra ronda). No requiere ninguna fuente
nueva -- toda la carga de trabajo del bullpen ya esta en
data/raw/mlb_boxscores/ (Ronda 11).

Piloto 1 (`bullpen_fatiga_piloto.py`, corrido antes de este script) probo
la fatiga contra el ERA del bullpen del PROPIO partido de hoy: señal casi
nula (r~0.01, solo el contraste de terciles extremos fue apenas
significativo). Este script repite el chequeo pero contra lo que
realmente importa para el modelo -- CARRERAS PERMITIDAS reales del
partido completo (abridor+bullpen, el mismo target que usa
backtest_mlb.py) -- y si hay señal, la integra como un ajuste ADITIVO
sobre `defensa_home/away` de siempre (no reemplaza el split
abridor/bullpen de la Ronda 11, que la Ronda 16 confirmo que perjudica
solo; esto se prueba como una capa extra sobre el baseline de equipo, que
sigue siendo el mas fuerte de todos los probados).

Diseño del ajuste: BETA = pendiente de una regresion lineal de
`runs_permitidas_hoy - liga_avg*defensa_base` (residual del baseline)
contra `carga_ultimos2` (outs de bullpen en los ultimos 2 partidos del
equipo), calculada sobre el mismo set 2022-2025 que se evalua (aviso
explicito: BETA no es walk-forward, se calibra una sola vez sobre todo el
periodo evaluado -- limitacion menor, mismo tipo de atajo que otras
constantes del proyecto como PITCHES_POR_ENTRADA).

    defensa_fatiga_X = defensa_base_X + BETA * (carga_ultimos2_X - liga_avg_carga) / liga_avg_carreras

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez, con bootstrap. Standalone, no toca produccion.

Uso:
    python backtest_mlb_fatiga_bullpen.py
"""
import sys
from collections import defaultdict, deque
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

    ult_outs_bp = defaultdict(lambda: None)
    penult_outs_bp = defaultdict(lambda: None)

    pre = []  # (defensa_base, carga_ultimos2, runs_permitidas, liga_avg) por lado, para calibrar BETA
    registros_meta = []  # guarda todo lo necesario para reconstruir el backtest sin recorrer 2 veces

    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        box = bullpen_idx.get((str(g["date"]), home, away))
        ok_carga = (ult_outs_bp[home] is not None and ult_outs_bp[away] is not None)

        if ok_base and ok_carga:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()
            carga_home = ult_outs_bp[home] + (penult_outs_bp[home] or 0)
            carga_away = ult_outs_bp[away] + (penult_outs_bp[away] or 0)

            pre.append((defensa_home_base, carga_home, g["away_runs"], liga_avg))
            pre.append((defensa_away_base, carga_away, g["home_runs"], liga_avg))

            registros_meta.append({
                "g": g, "home": home, "away": away, "liga_avg": liga_avg, "r_nb": r_nb,
                "ataque_home": ataque_home, "ataque_away": ataque_away,
                "defensa_home_base": defensa_home_base, "defensa_away_base": defensa_away_base,
                "carga_home": carga_home, "carga_away": carga_away,
            })

        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))
        if box is not None:
            penult_outs_bp[home] = ult_outs_bp[home]; ult_outs_bp[home] = box["home_bullpen_outs"]
            penult_outs_bp[away] = ult_outs_bp[away]; ult_outs_bp[away] = box["away_bullpen_outs"]

    # ---- Piloto 2: señal contra carreras permitidas reales (el target de verdad) ----
    defensa_base_arr = np.array([p[0] for p in pre])
    carga_arr = np.array([p[1] for p in pre], dtype=float)
    runs_arr = np.array([p[2] for p in pre], dtype=float)
    liga_avg_arr = np.array([p[3] for p in pre])
    residual_runs = runs_arr - liga_avg_arr * defensa_base_arr
    liga_avg_carga = float(carga_arr.mean())

    r = float(np.corrcoef(carga_arr, residual_runs)[0, 1])
    beta_runs, intercepto = np.polyfit(carga_arr, residual_runs, 1)
    print(f"Piloto 2 -- n={len(pre)} lado-partido, correlacion carga_ultimos2 vs residual de carreras permitidas: r={r:+.4f}")
    print(f"  regresion: residual_runs = {intercepto:+.4f} + {beta_runs:+.5f} * carga_ultimos2_outs")
    print(f"  carga_ultimos2 promedio liga: {liga_avg_carga:.2f} outs")

    cargas_ord = np.sort(carga_arr)
    p33, p67 = cargas_ord[len(cargas_ord)//3], cargas_ord[2*len(cargas_ord)//3]
    bajo = residual_runs[carga_arr <= p33]
    alto = residual_runs[carga_arr >= p67]
    rng = np.random.default_rng(17)
    diffs = np.array([bajo[rng.integers(0, len(bajo), len(bajo))].mean() * -1
                       + alto[rng.integers(0, len(alto), len(alto))].mean() for _ in range(5000)])
    print(f"  tercil bajo (<={p33:.0f}): n={len(bajo)} residual_prom={bajo.mean():+.4f} | "
          f"tercil alto (>={p67:.0f}): n={len(alto)} residual_prom={alto.mean():+.4f}")
    print(f"  diferencia (alto-bajo): {diffs.mean():+.4f} [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]\n")

    # ---- Modelo completo con el ajuste de fatiga calibrado (BETA de arriba) ----
    registros = []
    for rm in registros_meta:
        g, home, away = rm["g"], rm["home"], rm["away"]
        liga_avg, r_nb = rm["liga_avg"], rm["r_nb"]
        defensa_home_fatiga = rm["defensa_home_base"] + beta_runs * (rm["carga_home"] - liga_avg_carga) / liga_avg
        defensa_away_fatiga = rm["defensa_away_base"] + beta_runs * (rm["carga_away"] - liga_avg_carga) / liga_avg

        lh_base = max(0.5, liga_avg * rm["ataque_home"] * rm["defensa_away_base"])
        la_base = max(0.5, liga_avg * rm["ataque_away"] * rm["defensa_home_base"])
        lh_fat = max(0.5, liga_avg * rm["ataque_home"] * defensa_away_fatiga)
        la_fat = max(0.5, liga_avg * rm["ataque_away"] * defensa_home_fatiga)

        m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, r_nb)
        m_fat = bm.generar_matriz_nb_carreras(lh_fat, la_fat, r_nb)

        registro = {
            "season": g["season"], "home": home, "away": away,
            "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
            "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
        }
        for tag, m in (("base", m_base), ("fat", m_fat)):
            registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
            registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

        cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
        if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
            registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

        cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
        if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
            for tag, m in (("base", m_base), ("fat", m_fat)):
                registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
            registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
            registro["total_line"] = cuota_tot["total"]

        registros.append(registro)

    print(f"2022-2025 evaluados con ajuste de fatiga de bullpen: {len(registros)}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=71):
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
    filtrados = [r for r in registros if f"{prefijo}_fat" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 78}\n{nombre_mercado} -- n={n}\n{'=' * 78}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in [("base", "Solo equipo (baseline)"), ("fat", "+ fatiga de bullpen")]:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:35} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':35} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    for clave, nombre in [("base", "Baseline"), ("fat", "+Fatiga")]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre} vs mercado: acc {acc_diff:+.2f}pp brier {brier_diff:+.4f} gana_ambas={gana}")
    d_acc_b, d_brier_b = _bootstrap([r[f"{prefijo}_fat"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
    acc_diff_b = (resultados["fat"][0] - resultados["base"][0]) * 100
    brier_diff_b = resultados["fat"][1] - resultados["base"][1]
    gana_b = np.percentile(d_acc_b, 2.5) > 0 and np.percentile(d_brier_b, 97.5) < 0
    print(f"    +Fatiga vs baseline: acc {acc_diff_b:+.2f}pp [{100*np.percentile(d_acc_b,2.5):+.2f},{100*np.percentile(d_acc_b,97.5):+.2f}]  "
          f"brier {brier_diff_b:+.4f} [{np.percentile(d_brier_b,2.5):+.4f},{np.percentile(d_brier_b,97.5):+.4f}]  gana_ambas={gana_b}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
