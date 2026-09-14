#!/usr/bin/env python3
"""
Ronda 20: escala la Ronda 19 (split de plataforma a nivel de EQUIPO,
promedio de todo el roster) a la alineacion REAL -- los 9 bateadores
especificos que arrancaron cada partido. La Ronda 19 ya captura "este
equipo rinde distinto contra zurdos que contra derechos" pero asume que
la composicion tipica del roster juega siempre; esta ronda prueba si
SABER QUIENES juegan hoy especificamente (mas o menos zurdos/switch de lo
usual en esa alineacion) agrega señal por encima de eso.

Fuente: `mlb_lineup_data.py` (los 9 titulares reales de cada equipo,
identificados por `battingOrder`) + `mlb_batter_hand_data.py` (mano de
bateo de cada uno, cacheable para siempre) + la mano del abridor rival ya
cacheada en la Ronda 19.

Diseño (piloto + modelo completo en un solo script, mismo patron que
`backtest_mlb_clima.py`/`backtest_mlb_fatiga_bullpen.py`):

  lineup_platoon_score_equipo_hoy = fraccion de los 9 titulares con
  matchup FAVORABLE contra la mano del abridor rival de hoy (switch-
  hitter = siempre favorable; bateador de mano opuesta al abridor =
  favorable; misma mano = desfavorable).

Piloto: se corre el modelo de la Ronda 19 (split por equipo) para cada
partido y se mide el RESIDUAL (carreras reales - carreras predichas por
esa Ronda 19) contra `lineup_platoon_score_hoy` -- si el lineup especifico
de hoy agrega señal mas alla del promedio de equipo, el residual deberia
correlacionar con el score. Si hay señal, se calibra un ajuste adicional
(regresion lineal, igual metodologia que Ronda 17/18) y se corre el
backtest completo de las 3 variantes (base equipo / +split Ronda19 /
+lineup Ronda20) con bootstrap vs baseline, vs Ronda19, y vs mercado.

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez. Standalone, no toca produccion.

Uso:
    python backtest_mlb_lineup_completo.py
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_batter_hand_data as mbhd
import mlb_bullpen_data as mbd
import mlb_lineup_data as mld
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


def _lineup_score(batter_ids: list[int], mano_bateadores: dict, mano_abridor_rival: str) -> float | None:
    favorables = []
    for bid in batter_ids:
        bh = mano_bateadores.get(bid)
        if bh is None:
            continue
        favorables.append(1.0 if (bh == "S" or bh != mano_abridor_rival) else 0.0)
    return float(np.mean(favorables)) if len(favorables) >= 7 else None  # tolera 1-2 bateadores sin mano cacheada


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    bullpen_idx = _indexar_bullpen()
    lineup_idx = mld.cargar_todas()
    mano_abridores = mphd.cargar()
    mano_bateadores = mbhd.cargar()
    print(f"Abridores con mano: {len(mano_abridores)} | Bateadores con mano: {len(mano_bateadores)} | "
          f"Partidos con lineup: {len(lineup_idx)}")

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

    pre = []  # (residual_split, lineup_score) para calibrar el ajuste de lineup
    registros_meta = []

    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        box = bullpen_idx.get((str(g["date"]), home, away))
        h_hand = mano_abridores.get(box["home_starter_id"]) if box else None
        a_hand = mano_abridores.get(box["away_starter_id"]) if box else None
        h_hand = h_hand if h_hand in ("L", "R") else None
        a_hand = a_hand if a_hand in ("L", "R") else None

        ok_split = (ok_base and h_hand is not None and a_hand is not None
                    and len(anotadas_vs_mano[home][a_hand]) >= MIN_ROLLING_SPLIT
                    and len(anotadas_vs_mano[away][h_hand]) >= MIN_ROLLING_SPLIT
                    and n_liga_mano[a_hand] > 0 and n_liga_mano[h_hand] > 0)

        lineup = lineup_idx.get(box["gamePk"]) if box else None
        score_home = _lineup_score(lineup["home_batters"], mano_bateadores, a_hand) if (lineup and a_hand) else None
        score_away = _lineup_score(lineup["away_batters"], mano_bateadores, h_hand) if (lineup and h_hand) else None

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

            lh_split = max(0.5, liga_avg * ataque_home_split * defensa_away_base)
            la_split = max(0.5, liga_avg * ataque_away_split * defensa_home_base)

            if score_home is not None:
                pre.append((g["home_runs"] - lh_split, score_home))
            if score_away is not None:
                pre.append((g["away_runs"] - la_split, score_away))

            registros_meta.append({
                "g": g, "home": home, "away": away, "liga_avg": liga_avg, "r_nb": r_nb,
                "ataque_home_base": ataque_home_base, "ataque_away_base": ataque_away_base,
                "defensa_home_base": defensa_home_base, "defensa_away_base": defensa_away_base,
                "lh_split": lh_split, "la_split": la_split,
                "score_home": score_home, "score_away": score_away,
            })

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

    # ---- Piloto: ¿el lineup especifico de hoy agrega señal sobre el split de equipo (Ronda 19)? ----
    resid_arr = np.array([p[0] for p in pre])
    score_arr = np.array([p[1] for p in pre])
    r = float(np.corrcoef(score_arr, resid_arr)[0, 1])
    beta, intercepto = np.polyfit(score_arr, resid_arr, 1)
    score_prom = float(score_arr.mean())
    print(f"\nPiloto -- n={len(pre)} lado-partido, correlacion lineup_score vs residual (sobre Ronda 19): r={r:+.4f}")
    print(f"  regresion: residual = {intercepto:+.4f} + {beta:+.4f} * lineup_score  (score promedio liga: {score_prom:.3f})")
    p33, p67 = np.percentile(score_arr, 33), np.percentile(score_arr, 67)
    bajo, alto = resid_arr[score_arr <= p33], resid_arr[score_arr >= p67]
    rng = np.random.default_rng(20)
    diffs = np.array([alto[rng.integers(0, len(alto), len(alto))].mean() - bajo[rng.integers(0, len(bajo), len(bajo))].mean()
                       for _ in range(5000)])
    print(f"  tercil bajo (<={p33:.2f}): n={len(bajo)} resid_prom={bajo.mean():+.4f} | "
          f"tercil alto (>={p67:.2f}): n={len(alto)} resid_prom={alto.mean():+.4f}")
    print(f"  diferencia (alto-bajo): {diffs.mean():+.4f} [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]\n")

    # ---- Modelo completo: 3 variantes (base equipo / +split Ronda19 / +lineup Ronda20) ----
    registros = []
    for rm in registros_meta:
        g, home, away = rm["g"], rm["home"], rm["away"]
        liga_avg, r_nb = rm["liga_avg"], rm["r_nb"]
        lh_base = max(0.5, liga_avg * rm["ataque_home_base"] * rm["defensa_away_base"])
        la_base = max(0.5, liga_avg * rm["ataque_away_base"] * rm["defensa_home_base"])
        lh_split, la_split = rm["lh_split"], rm["la_split"]
        lh_lineup = max(0.5, lh_split + beta * ((rm["score_home"] if rm["score_home"] is not None else score_prom) - score_prom))
        la_lineup = max(0.5, la_split + beta * ((rm["score_away"] if rm["score_away"] is not None else score_prom) - score_prom))

        m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, r_nb)
        m_split = bm.generar_matriz_nb_carreras(lh_split, la_split, r_nb)
        m_lineup = bm.generar_matriz_nb_carreras(lh_lineup, la_lineup, r_nb)

        registro = {
            "season": g["season"], "home": home, "away": away,
            "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
            "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
        }
        for tag, m in (("base", m_base), ("split", m_split), ("lineup", m_lineup)):
            registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
            registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

        cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
        if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
            registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

        cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
        if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
            for tag, m in (("base", m_base), ("split", m_split), ("lineup", m_lineup)):
                registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
            registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
            registro["total_line"] = cuota_tot["total"]

        registros.append(registro)

    print(f"2022-2025 evaluados: {len(registros)}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=201):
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


VARIANTES = [("base", "Solo equipo (baseline)"), ("split", "+ split plataforma equipo (Ronda 19)"),
             ("lineup", "+ lineup real bateador-por-bateador (Ronda 20)")]


def _reportar(nombre_mercado, registros, prefijo, clave_mkt, margen_fn):
    filtrados = [r for r in registros if f"{prefijo}_lineup" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 88}\n{nombre_mercado} -- n={n}\n{'=' * 88}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in VARIANTES:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:48} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':48} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    print("  -- vs mercado --")
    for clave, nombre in VARIANTES:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre:48} acc {acc_diff:+.2f}pp  brier {brier_diff:+.4f}  gana_ambas={gana}")
    print("  -- vs baseline --")
    for clave, nombre in VARIANTES[1:]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - resultados["base"][0]) * 100
        brier_diff = resultados[clave][1] - resultados["base"][1]
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre:48} acc {acc_diff:+.2f}pp [{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  gana_ambas={gana}")
    print("  -- lineup vs split (Ronda 20 vs Ronda 19) --")
    d_acc, d_brier = _bootstrap([r[f"{prefijo}_lineup"] for r in filtrados], [r[f"{prefijo}_split"] for r in filtrados], y)
    acc_diff = (resultados["lineup"][0] - resultados["split"][0]) * 100
    brier_diff = resultados["lineup"][1] - resultados["split"][1]
    gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
    print(f"    lineup vs split  acc {acc_diff:+.2f}pp [{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
          f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  gana_ambas={gana}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
