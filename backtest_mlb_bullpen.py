#!/usr/bin/env python3
"""
Primer backtest de un rating de BULLPEN aislado para MLB -- nunca se habia
probado por separado (Ronda 10 confirmo que el Elo de equipo mezcla
abridor+bullpen+ofensiva por igual, sin forma de aislar el bullpen).

Fuente: boxscores de la MLB Stats API (gratis, sin API key, cacheados en
data/raw/mlb_boxscores/{season}.jsonl via mlb_bullpen_data.py), que separan
carreras/entradas de ABRIDOR vs. BULLPEN por partido usando el flag
`gamesStarted` de cada pitcher. Solo cubre 2022-2025 (no hay boxscores
cacheados de temporadas anteriores) -- el warm-up de bullpen arranca recien
en 2022 y usa el mismo umbral MIN_ROLLING_PARA_CONFIAR que el resto del
proyecto antes de confiar en el rolling de un equipo.

Diseño del ajuste (variante "+bullpen"): en vez de reemplazar `defensa_X`
(carreras permitidas rolling del EQUIPO, que ya mezcla abridor+bullpen sin
distinguir) por un solo numero, se separa en dos componentes -- ERA rolling
de abridores del equipo y ERA rolling de bullpen del equipo -- y se
recombinan ponderando por la fraccion de entradas que ese equipo le da
tipicamente a cada uno (tambien rolling, especifico de cada equipo):

    defensa_combinada_X = frac_abridor_X * (ERA_abridor_X / liga_ERA_abridor)
                         + frac_bullpen_X * (ERA_bullpen_X / liga_ERA_bullpen)

Todo lo demas (ataque, dispersion Binomial Negativa, matriz conjunta de
carreras, blend con mercado) es exactamente el mismo mecanismo ya validado
en backtest_mlb.py / mlb_live_tracking.py -- el unico cambio es como se
calcula defensa_home/defensa_away.

Mismo criterio de siempre: solo cuenta como mejora si le gana al mercado
real en accuracy Y Brier a la vez, con bootstrap de intervalos de
confianza. Standalone, no toca produccion.

Uso:
    python backtest_mlb_bullpen.py
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd
from backtest_mlb_confirmar_reciente import cargar_partidos_2022_2025
from backtest_mlb_moneyline_pitcher_confirmar import cargar_cuotas_moneyline_2022_2025
from backtest_mlb_over_under_confirmar import cargar_cuotas_totales_2022_2025

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR
OUTS_POR_ENTRADA = 3.0


def _indexar_bullpen() -> dict:
    """{(fecha str, home_code, away_code) -> registro de mlb_bullpen_data}"""
    idx = {}
    for g in mbd.cargar_todas():
        idx[(g["date"], g["home_code"], g["away_code"])] = g
    return idx


def era_de(outs: float, er: float) -> float:
    return 27.0 * er / outs if outs > 0 else 0.0


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    bullpen_idx = _indexar_bullpen()
    print(f"Boxscores con split abridor/bullpen indexados: {len(bullpen_idx)}")

    # ---- Fase 1: calienta ataque/permitidas/liga_avg/dispersion 2011-2021 (igual que siempre) ----
    anotadas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    dispersion = bm.DispersionCarreras()

    from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET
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

    # ---- Fase 2: 2022-2025, con el rating de bullpen recien arrancando aqui ----
    outs_er_abridor = defaultdict(lambda: deque(maxlen=ROLLING_N))   # (outs, er) por partido
    outs_er_bullpen = defaultdict(lambda: deque(maxlen=ROLLING_N))
    tot_outs_ab, tot_er_ab = 0.0, 0.0
    tot_outs_bp, tot_er_bp = 0.0, 0.0

    registros = []
    n_sin_boxscore = n_sin_rolling_bullpen = 0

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
        if box is None:
            n_sin_boxscore += 1
        elif not ok_bullpen and ok_base:
            n_sin_rolling_bullpen += 1

        if ok_base:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()

            lh_base = max(0.5, liga_avg * ataque_home * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away * defensa_home_base)
            matriz_base = bm.generar_matriz_nb_carreras(lh_base, la_base, r_nb)

            p_ml_base = bm.prob_home_cubre_runline(matriz_base, 0.0)
            p_rl_base = bm.prob_home_cubre_runline(matriz_base, g["home_spread"])
            p_tot_base = None
            cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
            if cuota_tot is not None:
                p_tot_base = bm.prob_over(matriz_base, cuota_tot["total"])

            registro = {
                "season": g["season"], "date": g["date"], "home": home, "away": away,
                "home_runs": g["home_runs"], "away_runs": g["away_runs"],
                "home_spread": g["home_spread"],
                "p_rl_base": p_rl_base, "p_ml_base": p_ml_base,
                "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
            }

            cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
            if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
                registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

            if p_tot_base is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
                registro["p_tot_base"] = p_tot_base
                registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
                registro["total_line"] = cuota_tot["total"]

            if ok_bullpen:
                era_ab_h = era_de(*map(sum, zip(*outs_er_abridor[home])))
                era_bp_h = era_de(*map(sum, zip(*outs_er_bullpen[home])))
                era_ab_a = era_de(*map(sum, zip(*outs_er_abridor[away])))
                era_bp_a = era_de(*map(sum, zip(*outs_er_bullpen[away])))
                liga_era_ab = era_de(tot_outs_ab, tot_er_ab)
                liga_era_bp = era_de(tot_outs_bp, tot_er_bp)

                outs_ab_h_sum = sum(o for o, _ in outs_er_abridor[home])
                outs_bp_h_sum = sum(o for o, _ in outs_er_bullpen[home])
                frac_ab_h = outs_ab_h_sum / (outs_ab_h_sum + outs_bp_h_sum) if (outs_ab_h_sum + outs_bp_h_sum) > 0 else 0.58
                outs_ab_a_sum = sum(o for o, _ in outs_er_abridor[away])
                outs_bp_a_sum = sum(o for o, _ in outs_er_bullpen[away])
                frac_ab_a = outs_ab_a_sum / (outs_ab_a_sum + outs_bp_a_sum) if (outs_ab_a_sum + outs_bp_a_sum) > 0 else 0.58

                defensa_home_bp = frac_ab_h * (era_ab_h / liga_era_ab) + (1 - frac_ab_h) * (era_bp_h / liga_era_bp)
                defensa_away_bp = frac_ab_a * (era_ab_a / liga_era_ab) + (1 - frac_ab_a) * (era_bp_a / liga_era_bp)

                lh_bp = max(0.5, liga_avg * ataque_home * defensa_away_bp)
                la_bp = max(0.5, liga_avg * ataque_away * defensa_home_bp)
                matriz_bp = bm.generar_matriz_nb_carreras(lh_bp, la_bp, r_nb)

                registro["p_rl_bullpen"] = bm.prob_home_cubre_runline(matriz_bp, g["home_spread"])
                registro["p_ml_bullpen"] = bm.prob_home_cubre_runline(matriz_bp, 0.0)
                if "p_tot_base" in registro:
                    registro["p_tot_bullpen"] = bm.prob_over(matriz_bp, registro["total_line"])

            registros.append(registro)

        # ---- actualizar rolling SIEMPRE, con el resultado real de este partido ----
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"]))
        dispersion.actualizar(float(g["away_runs"]))

        if box is not None:
            outs_er_abridor[home].append((box["home_starter_outs"], box["home_starter_er"]))
            outs_er_bullpen[home].append((box["home_bullpen_outs"], box["home_bullpen_er"]))
            outs_er_abridor[away].append((box["away_starter_outs"], box["away_starter_er"]))
            outs_er_bullpen[away].append((box["away_bullpen_outs"], box["away_bullpen_er"]))
            tot_outs_ab += box["home_starter_outs"] + box["away_starter_outs"]
            tot_er_ab += box["home_starter_er"] + box["away_starter_er"]
            tot_outs_bp += box["home_bullpen_outs"] + box["away_bullpen_outs"]
            tot_er_bp += box["home_bullpen_er"] + box["away_bullpen_er"]

    print(f"2022-2025 evaluados (baseline): {len(registros)}")
    print(f"  sin boxscore de bullpen encontrado: {n_sin_boxscore}")
    print(f"  con boxscore pero rolling de bullpen aun no caliente: {n_sin_rolling_bullpen}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    acc = float(((p >= 0.5).astype(int) == y).mean())
    brier = float(((p - y) ** 2).mean())
    return acc, brier


def _bootstrap_vs_mercado(p_variante, p_mkt, y, n_boot=5000, seed=29):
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


def _reportar_mercado(nombre_mercado: str, registros: list[dict], clave_base: str, clave_bullpen: str,
                       clave_mkt: str, clave_y_home_gt_away: bool = False, margen_fn=None):
    filtrados = [r for r in registros if clave_bullpen in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 70}\n{nombre_mercado} -- n={n} (subgrupo con bullpen caliente Y cuota real)\n{'=' * 70}")
    if n < 30:
        print("  muestra muy chica, no se evalua con confianza")
        return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in [(clave_base, "Solo equipo (baseline)"), (clave_bullpen, "Equipo + bullpen aislado"), (clave_mkt, "Mercado real (vig-removed)")]:
        acc, brier = _acc_brier([r[clave] for r in filtrados], y)
        resultados[clave] = (acc, brier)
        print(f"  {nombre:30} accuracy={acc*100:6.2f}%  brier={brier:.4f}")
    for clave, nombre in [(clave_base, "Baseline"), (clave_bullpen, "+bullpen")]:
        d_acc, d_brier = _bootstrap_vs_mercado([r[clave] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - resultados[clave_mkt][0]) * 100
        brier_diff = resultados[clave][1] - resultados[clave_mkt][1]
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"  {nombre} vs. mercado: accuracy {acc_diff:+.2f}pp "
              f"[{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  "
              f"gana_ambas={gana}")


if __name__ == "__main__":
    registros = ejecutar()

    _reportar_mercado("RUN LINE", registros, "p_rl_base", "p_rl_bullpen", "p_rl_mkt",
                       margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar_mercado("MONEYLINE", registros, "p_ml_base", "p_ml_bullpen", "p_ml_mkt",
                       margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar_mercado("TOTALES (over)", registros, "p_tot_base", "p_tot_bullpen", "p_tot_mkt",
                       margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
