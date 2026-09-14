#!/usr/bin/env python3
"""
Primer backtest real de moneyline con rating de abridor contra mercado
real -- lo que no se pudo hacer en la Ronda 2 porque el dataset de cuotas
2011-2021 no se podía cruzar de forma confiable con Retrosheet (0% de
coincidencia por fecha, ver Ronda 2/3/5 de mlb_diagnostico_y_diseño.md).

Con la fuente nueva de la Ronda 7 (`ArnavSaraogi/mlb-odds-scraper`,
sportsbookreview.com activo, verificada 97.92% contra Retrosheet) el
cruce SÍ es confiable para 2022-2025 -- y como Retrosheet ya tiene el
abridor de cada partido en la misma fila que el resultado, no hace falta
ningún cruce adicional para el abridor en sí, solo para pegarle la cuota
real de mercado a cada partido de Retrosheet.

Metodología: el Elo de equipo Y el Elo de abridor se calculan igual que
en backtest_mlb_pitcher.py (Ronda 2) -- puramente sobre Retrosheet,
walk-forward 2011-2025, sin tocar ningún dataset de cuotas para el
estado. La diferencia con la Ronda 2 es que ACÁ, para los partidos de
2022-2025, además se busca la cuota real de moneyline en el dataset
nuevo (ya verificado) y se compara la predicción contra el mercado real
-- algo que en la Ronda 2 no se pudo hacer (esa vez solo se comparó
modelo contra resultado real, sin mercado).

Standalone, no toca produccion.

Uso:
    python backtest_mlb_moneyline_pitcher_confirmar.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import backtest_mlb_pitcher as bmp

NUEVO_DATASET_PATH = Path(__file__).resolve().parent / "data" / "raw" / "mlb_odds_dataset_2021_2025.json"

FULLNAME_A_CODIGO_RETROSHEET = {
    "Los Angeles Angels": "ANA", "Houston Astros": "HOU", "Oakland Athletics": "OAK",
    "Athletics": "OAK", "Toronto Blue Jays": "TOR", "Atlanta Braves": "ATL",
    "Milwaukee Brewers": "MIL", "Chicago Cubs": "CHN", "St. Louis Cardinals": "SLN",
    "Arizona Diamondbacks": "ARI", "Los Angeles Dodgers": "LAN",
    "Cleveland Guardians": "CLE", "Cleveland Indians": "CLE", "Kansas City Royals": "KCA",
    "Seattle Mariners": "SEA", "Miami Marlins": "MIA", "New York Mets": "NYN",
    "Washington Nationals": "WAS", "Baltimore Orioles": "BAL",
    "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT",
    "Texas Rangers": "TEX", "Boston Red Sox": "BOS", "Cincinnati Reds": "CIN",
    "Colorado Rockies": "COL", "San Diego Padres": "SDN", "San Francisco Giants": "SFN",
    "Tampa Bay Rays": "TBA", "Detroit Tigers": "DET", "Minnesota Twins": "MIN",
    "Chicago White Sox": "CHA", "New York Yankees": "NYA",
}
ORDEN_LIBROS_PREFERIDO = ("fanduel", "draftkings", "caesars", "bet365", "betmgm", "bet_rivers_ny")


def cargar_cuotas_moneyline_2022_2025() -> dict:
    """{(fecha YYYYMMDD str, home_code, away_code) -> {"home_odds","away_odds","home_score","away_score","sportsbook"}}
    -- solo temporada regular, con marcador que va a verificarse contra
    Retrosheet en el loop principal (igual criterio que Ronda 7)."""
    with open(NUEVO_DATASET_PATH, encoding="utf-8") as f:
        crudo = json.load(f)

    indice = {}
    for date_str, partidos in crudo.items():
        if int(date_str[:4]) < 2022:
            continue
        rs_date = date_str.replace("-", "")
        for g in partidos:
            gv = g.get("gameView", {})
            if gv.get("gameType") != "R":
                continue
            home_full, away_full = gv.get("homeTeam", {}).get("fullName"), gv.get("awayTeam", {}).get("fullName")
            hc, ac = FULLNAME_A_CODIGO_RETROSHEET.get(home_full), FULLNAME_A_CODIGO_RETROSHEET.get(away_full)
            hs, aws = gv.get("homeTeamScore"), gv.get("awayTeamScore")
            if hc is None or ac is None or hs is None or aws is None:
                continue
            ml = g.get("odds", {}).get("moneyline", [])
            elegido = None
            for libro in ORDEN_LIBROS_PREFERIDO:
                cands = [p for p in ml if p["sportsbook"] == libro]
                if cands:
                    elegido = cands[0]
                    break
            if elegido is None:
                continue
            indice[(rs_date, hc, ac)] = {
                "home_odds": elegido["currentLine"]["homeOdds"],
                "away_odds": elegido["currentLine"]["awayOdds"],
                "home_score": hs, "away_score": aws,
                "sportsbook": elegido["sportsbook"],
            }
    return indice


def ejecutar():
    partidos = bmp.cargar_todas_las_temporadas()  # Retrosheet 2011-2025, ya incluye abridores
    cuotas_idx = cargar_cuotas_moneyline_2022_2025()
    print(f"Cuotas de moneyline 2022-2025 indexadas: {len(cuotas_idx)} partidos")

    team_elo = defaultdict(lambda: bmp.ELO_INICIAL)
    pitcher_elo = defaultdict(lambda: bmp.ELO_INICIAL)

    registros = []  # solo 2022-2025 con cuota real encontrada y marcador verificado
    n_verificado_ok, n_marcador_no_coincide, n_sin_cuota = 0, 0, 0

    for g in partidos:
        home, away = g["home_code"], g["away_code"]
        home_sp, away_sp = g["home_sp_id"], g["away_sp_id"]
        home_gano = 1 if g["home_score"] > g["away_score"] else 0

        p_team = bmp.prob_elo_local(team_elo[home], team_elo[away])
        tiene_ambos = bool(home_sp) and bool(away_sp)
        if tiene_ambos:
            comb_home = team_elo[home] + bmp.PITCHER_ELO_WEIGHT * (pitcher_elo[home_sp] - bmp.ELO_INICIAL)
            comb_away = team_elo[away] + bmp.PITCHER_ELO_WEIGHT * (pitcher_elo[away_sp] - bmp.ELO_INICIAL)
        else:
            comb_home, comb_away = team_elo[home], team_elo[away]
        p_pitcher = 1.0 / (1.0 + 10 ** (-((comb_home + bmp.HOME_ADV_ELO - comb_away) / 400.0)))

        if g["season"] >= 2022:
            cuota = cuotas_idx.get((str(g["date"]), home, away))
            if cuota is not None:
                if cuota["home_score"] != g["home_score"] or cuota["away_score"] != g["away_score"]:
                    n_marcador_no_coincide += 1
                else:
                    n_verificado_ok += 1
                    p_home_mkt, _ = bm.mercado_2vias(cuota["home_odds"], cuota["away_odds"])
                    registros.append({
                        "season": g["season"], "p_team": p_team, "p_pitcher": p_pitcher,
                        "p_mercado": p_home_mkt, "y": home_gano,
                    })
            else:
                n_sin_cuota += 1

        team_elo[home] += bmp.TEAM_ELO_K * (home_gano - p_team)
        team_elo[away] -= bmp.TEAM_ELO_K * (home_gano - p_team)
        if tiene_ambos:
            pitcher_elo[home_sp] += bmp.PITCHER_ELO_K * (home_gano - p_pitcher)
            pitcher_elo[away_sp] -= bmp.PITCHER_ELO_K * (home_gano - p_pitcher)

    print(f"2022-2025 con cuota real verificada (marcador coincide): {n_verificado_ok}")
    print(f"2022-2025 con cuota pero marcador NO coincide (descartado): {n_marcador_no_coincide}")
    print(f"2022-2025 sin cuota en el dataset nuevo: {n_sin_cuota}")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p), np.array(y)
    acc = float(((p >= 0.5).astype(int) == y).mean())
    brier = float(((p - y) ** 2).mean())
    return acc, brier


def _bootstrap_vs_mercado(p_variante, p_mkt, y, n_boot=5000, seed=13):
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


if __name__ == "__main__":
    registros = ejecutar()
    n = len(registros)
    y = [r["y"] for r in registros]

    print(f"\nMONEYLINE 2022-2025 contra mercado real -- n={n}")
    print(f"{'Variante':30} {'Accuracy':>10} {'Brier':>10}")
    resultados = {}
    for clave, nombre in [("p_team", "Solo equipo (Elo)"), ("p_pitcher", "Equipo + abridor (Elo)"), ("p_mercado", "Mercado real (vig-removed)")]:
        acc, brier = _acc_brier([r[clave] for r in registros], y)
        resultados[clave] = (acc, brier)
        print(f"{nombre:30} {acc*100:9.2f}% {brier:10.4f}")

    for clave, nombre in [("p_team", "Solo equipo"), ("p_pitcher", "Equipo + abridor")]:
        d_acc, d_brier = _bootstrap_vs_mercado([r[clave] for r in registros], [r["p_mercado"] for r in registros], y)
        acc_diff = (resultados[clave][0] - resultados["p_mercado"][0]) * 100
        brier_diff = resultados[clave][1] - resultados["p_mercado"][1]
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"\n{nombre} vs. mercado: accuracy {acc_diff:+.2f}pp "
              f"[{100*np.percentile(d_acc,2.5):+.2f},{100*np.percentile(d_acc,97.5):+.2f}]  "
              f"brier {brier_diff:+.4f} [{np.percentile(d_brier,2.5):+.4f},{np.percentile(d_brier,97.5):+.4f}]  "
              f"gana_ambas={gana}")
