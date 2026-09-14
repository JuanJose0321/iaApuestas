#!/usr/bin/env python3
"""
Version completa del piloto de la Ronda 13: en vez de un xERA fijo de la
temporada ANTERIOR (un solo numero por pitcher por año), usa Statcast
pitch-por-pitch real (`delta_pitcher_run_exp`, ver statcast_pitch_data.py)
con un rating walk-forward que se actualiza partido a partido DENTRO de la
misma temporada -- la version que el piloto barato de la Ronda 13 dijo que
"probablemente tenga mas jugo".

Fuente ya descargada y agregada a nivel (gamePk, pitcher_id):
data/raw/statcast_pitcher_game/{season}.jsonl (ver statcast_pitch_data.py).
Para saber a que EQUIPO perteneció cada pitcher_id de un partido (Statcast
no lo guarda en el agregado), se cruza con
data/raw/mlb_boxscores/{season}.jsonl, que ahora tambien guarda
`home_pitcher_ids`/`away_pitcher_ids` (todos los pitchers que usó cada
equipo ese partido) ademas del abridor especifico.

Diseño del rating (misma estructura de siempre: defensa_combinada =
frac_abridor*componente_abridor + frac_bullpen*componente_bullpen, pero
ahora los componentes vienen de Statcast en vez de ERA):

  1. Componente abridor: rolling walk-forward DEL PITCHER ESPECIFICO de
     hoy (identidad, no promedio de equipo) sobre sus ultimos
     N_STARTS_ROLLING arranques -- tasa = suma(delta_pitcher_run_exp) /
     suma(pitches).
  2. Componente bullpen: rolling walk-forward del EQUIPO (igual que
     Ronda 11, pero la tasa viene de Statcast en vez de ERA real) sobre
     sus ultimos ROLLING_N partidos.
  3. Conversion a escala ERA (para que el factor multiplicativo sea
     comparable al resto del modelo, que ya trabaja en esa escala):
     era_equivalente = liga_avg_carreras - tasa_por_pitch * PITCHES_POR_ENTRADA * 9
     (PITCHES_POR_ENTRADA=16.5, promedio real de MLB, constante razonable
     no ajustada a este dataset -- mismo criterio que el resto del
     proyecto). factor = era_equivalente / liga_avg_carreras.

Mismo criterio de siempre para decidir: solo cuenta si le gana al mercado
real en accuracy Y Brier a la vez. Standalone, no toca produccion.

Uso:
    python backtest_mlb_statcast_full.py [N_STARTS_ROLLING]
    (Ronda 14 probo N_STARTS_ROLLING=5; Ronda 15 lo reprueba con 10 y 15
    para ver si una ventana mas ancha reduce el ruido de muestra chica.)
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd
import statcast_pitch_data as spd
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025
from backtest_mlb_moneyline_pitcher_confirmar import cargar_cuotas_moneyline_2022_2025
from backtest_mlb_over_under_confirmar import cargar_cuotas_totales_2022_2025

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR
N_STARTS_ROLLING = int(sys.argv[1]) if len(sys.argv) > 1 else 5  # arranques recientes del abridor especifico (identidad)
MIN_STARTS_PITCHER = max(3, round(N_STARTS_ROLLING * 0.6))       # minimo de arranques con datos antes de confiar en su rating
PITCHES_POR_ENTRADA = 16.5  # promedio real de MLB, constante razonable no ajustada


def _indexar_boxscores() -> tuple[dict, dict]:
    """({(date,home,away) -> box}, {gamePk -> box})"""
    por_fecha, por_gamepk = {}, {}
    for g in mbd.cargar_todas():
        por_fecha[(g["date"], g["home_code"], g["away_code"])] = g
        por_gamepk[g["gamePk"]] = g
    return por_fecha, por_gamepk


def _indexar_statcast() -> dict:
    """{gamePk -> {pitcher_id -> (n_pitches, sum_run_exp)}}"""
    idx = defaultdict(dict)
    for r in spd.cargar_todas():
        idx[r["game_pk"]][r["pitcher_id"]] = (r["n_pitches"], r["sum_run_exp"])
    return idx


def _tasa(n_pitches: float, sum_run_exp: float) -> float | None:
    return sum_run_exp / n_pitches if n_pitches > 0 else None


def _factor_desde_tasa(tasa_por_pitch: float, liga_avg: float) -> float:
    era_equiv = liga_avg - tasa_por_pitch * PITCHES_POR_ENTRADA * 9.0
    return max(0.1, era_equiv) / liga_avg


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    box_por_fecha, box_por_gamepk = _indexar_boxscores()
    statcast_por_gamepk = _indexar_statcast()
    print(f"Boxscores indexados: {len(box_por_fecha)} | Partidos con datos Statcast: {len(statcast_por_gamepk)}")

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

    rolling_pitcher = defaultdict(lambda: deque(maxlen=N_STARTS_ROLLING))   # pitcher_id -> (n_pitches, run_exp) de sus arranques
    rolling_bullpen_team = defaultdict(lambda: deque(maxlen=ROLLING_N))     # team -> (n_pitches, run_exp) de bullpen ese partido
    rolling_starter_pitches_team = defaultdict(lambda: deque(maxlen=ROLLING_N))  # team -> pitches del abridor ese partido (para frac)

    registros = []
    n_sin_box = n_sin_statcast = n_sin_rolling = 0

    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)

        box = box_por_fecha.get((str(g["date"]), home, away))
        sc = statcast_por_gamepk.get(box["gamePk"]) if box else None
        if box is None:
            n_sin_box += 1
        elif not sc:
            n_sin_statcast += 1

        h_sp_id = box["home_starter_id"] if box else None
        a_sp_id = box["away_starter_id"] if box else None
        ok_pitchers = (ok_base and sc is not None and h_sp_id is not None and a_sp_id is not None
                       and len(rolling_pitcher[h_sp_id]) >= MIN_STARTS_PITCHER
                       and len(rolling_pitcher[a_sp_id]) >= MIN_STARTS_PITCHER
                       and len(rolling_bullpen_team[home]) >= MIN_ROLLING and len(rolling_bullpen_team[away]) >= MIN_ROLLING)
        if box is not None and sc is not None and not ok_pitchers:
            n_sin_rolling += 1

        if ok_pitchers:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()

            tasa_ab_h = sum(re for _, re in rolling_pitcher[h_sp_id]) / sum(p for p, _ in rolling_pitcher[h_sp_id])
            tasa_ab_a = sum(re for _, re in rolling_pitcher[a_sp_id]) / sum(p for p, _ in rolling_pitcher[a_sp_id])
            tasa_bp_h = sum(re for _, re in rolling_bullpen_team[home]) / sum(p for p, _ in rolling_bullpen_team[home])
            tasa_bp_a = sum(re for _, re in rolling_bullpen_team[away]) / sum(p for p, _ in rolling_bullpen_team[away])

            factor_ab_h = _factor_desde_tasa(tasa_ab_h, liga_avg)
            factor_ab_a = _factor_desde_tasa(tasa_ab_a, liga_avg)
            factor_bp_h = _factor_desde_tasa(tasa_bp_h, liga_avg)
            factor_bp_a = _factor_desde_tasa(tasa_bp_a, liga_avg)

            pitches_ab_h = sum(rolling_starter_pitches_team[home]); pitches_bp_h = sum(p for p, _ in rolling_bullpen_team[home])
            pitches_ab_a = sum(rolling_starter_pitches_team[away]); pitches_bp_a = sum(p for p, _ in rolling_bullpen_team[away])
            frac_h = pitches_ab_h / (pitches_ab_h + pitches_bp_h) if (pitches_ab_h + pitches_bp_h) > 0 else 0.58
            frac_a = pitches_ab_a / (pitches_ab_a + pitches_bp_a) if (pitches_ab_a + pitches_bp_a) > 0 else 0.58

            defensa_home_sc = frac_h * factor_ab_h + (1 - frac_h) * factor_bp_h
            defensa_away_sc = frac_a * factor_ab_a + (1 - frac_a) * factor_bp_a

            lh_base = max(0.5, liga_avg * ataque_home * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away * defensa_home_base)
            lh_sc = max(0.5, liga_avg * ataque_home * defensa_away_sc)
            la_sc = max(0.5, liga_avg * ataque_away * defensa_home_sc)

            m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, r_nb)
            m_sc = bm.generar_matriz_nb_carreras(lh_sc, la_sc, r_nb)

            registro = {
                "season": g["season"], "home": home, "away": away,
                "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
                "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
            }
            for tag, m in (("base", m_base), ("sc", m_sc)):
                registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
                registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

            cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
            if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
                registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

            cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
            if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
                for tag, m in (("base", m_base), ("sc", m_sc)):
                    registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
                registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
                registro["total_line"] = cuota_tot["total"]

            registros.append(registro)

        # ---- actualizar rolling SIEMPRE con lo real de este partido ----
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

        if box is not None and sc is not None:
            home_pids = set(box.get("home_pitcher_ids", []))
            away_pids = set(box.get("away_pitcher_ids", []))
            if h_sp_id is not None and h_sp_id in sc:
                rolling_pitcher[h_sp_id].append(sc[h_sp_id])
                rolling_starter_pitches_team[home].append(sc[h_sp_id][0])
            if a_sp_id is not None and a_sp_id in sc:
                rolling_pitcher[a_sp_id].append(sc[a_sp_id])
                rolling_starter_pitches_team[away].append(sc[a_sp_id][0])
            bp_h_pitches = sum(n for pid, (n, _) in sc.items() if pid in home_pids and pid != h_sp_id)
            bp_h_re = sum(re for pid, (_, re) in sc.items() if pid in home_pids and pid != h_sp_id)
            bp_a_pitches = sum(n for pid, (n, _) in sc.items() if pid in away_pids and pid != a_sp_id)
            bp_a_re = sum(re for pid, (_, re) in sc.items() if pid in away_pids and pid != a_sp_id)
            if bp_h_pitches > 0:
                rolling_bullpen_team[home].append((bp_h_pitches, bp_h_re))
            if bp_a_pitches > 0:
                rolling_bullpen_team[away].append((bp_a_pitches, bp_a_re))

    print(f"2022-2025 evaluados con rating Statcast completo: {len(registros)}")
    print(f"  sin boxscore: {n_sin_box} | sin datos Statcast del partido: {n_sin_statcast} | "
          f"con datos pero rolling aun no caliente: {n_sin_rolling}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_mkt, y, n_boot=5000, seed=53):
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
    filtrados = [r for r in registros if f"{prefijo}_sc" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 78}\n{nombre_mercado} -- n={n}\n{'=' * 78}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in [("base", "Solo equipo (baseline)"), ("sc", "+ Statcast walk-forward (abridor+bullpen)")]:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:45} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':45} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    for clave, nombre in [("base", "Baseline"), ("sc", "+Statcast")]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre} vs mercado: acc {acc_diff:+.2f}pp "
              f"[{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  "
              f"gana_ambas={gana}")
    d_acc_sb, d_brier_sb = _bootstrap([r[f"{prefijo}_sc"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
    acc_diff_sb = (resultados["sc"][0] - resultados["base"][0]) * 100
    brier_diff_sb = resultados["sc"][1] - resultados["base"][1]
    gana_sb = np.percentile(d_acc_sb, 2.5) > 0 and np.percentile(d_brier_sb, 97.5) < 0
    print(f"    +Statcast vs baseline: acc {acc_diff_sb:+.2f}pp "
          f"[{100*np.percentile(d_acc_sb,2.5):+.2f},{100*np.percentile(d_acc_sb,97.5):+.2f}]  "
          f"brier {brier_diff_sb:+.4f} [{np.percentile(d_brier_sb,2.5):+.4f},{np.percentile(d_brier_sb,97.5):+.4f}]  "
          f"gana_ambas={gana_sb}")


if __name__ == "__main__":
    print(f"N_STARTS_ROLLING={N_STARTS_ROLLING}  MIN_STARTS_PITCHER={MIN_STARTS_PITCHER}")
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
