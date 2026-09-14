#!/usr/bin/env python3
"""
Confirma el blend de run line (30% modelo Binomial Negativa / 70% mercado,
ver mlb_diagnostico_y_diseño.md Ronda 3) contra datos REALES 2022-2025 --
en vez de esperar semanas a que el seguimiento en vivo (Ronda 6) acumule
partido por partido.

Fuente nueva: `ArnavSaraogi/mlb-odds-scraper` (GitHub), que scrapea
sportsbookreview.com (sitio ACTIVO, no el sportsbookreviewsonline.com
archivado y caído que causó los problemas de integridad de la Ronda 2/3/5)
-- dataset ya publicado como release de GitHub, 13,121 partidos,
2021-04-01 a 2025-08-16, con cuotas de 6 casas (caesars, draftkings,
bet365, fanduel, betmgm, bet_rivers_ny), open+close, moneyline y
pointspread (run line) con home/away separados.

Verificación de integridad (a diferencia de la Ronda 2/3, que encontró
que el mirror anterior estaba roto): se cruzó cada partido de temporada
regular contra Retrosheet (fuente 100% confiable) por fecha+equipos+
marcador. **97.92% coincide exactamente** (10,810/11,040) -- muy por
encima del ~0% del mirror viejo. El 2.04% que no coincide (225 partidos,
distribuido pareja 1.3%-2.9% en cada año, no concentrado en ningún
período -- ruido de scraping normal, no corrupción sistemática) se
descarta explícitamente, no se adivina cuál de las dos fuentes tiene
razón.

Metodología: continúa el walk-forward de backtest_mlb.py sin reiniciar
Elo/tasas de anotación -- primero replica 2011-2021 (mismo dataset,
mismo resultado ya reportado en la Ronda 3) para llegar al mismo estado
"calentado", y de ahí sigue directo con los partidos verificados de
2022-2025 de la fuente nueva. El peso del blend (30% modelo / 70%
mercado) queda FIJO en el valor ya validado -- este script NO reajusta
nada, solo confirma.

Standalone, no toca produccion.

Uso:
    python backtest_mlb_confirmar_reciente.py
"""
import csv
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm

REPO = Path(__file__).resolve().parent
RS_DIR = REPO / "data" / "raw" / "retrosheet"
NUEVO_DATASET_PATH = REPO / "data" / "raw" / "mlb_odds_dataset_2021_2025.json"

PESO_MODELO = 0.30  # FIJO -- validado en la Ronda 3, no se reajusta aca

NICK_A_CODIGO_RETROSHEET = {
    "Angels": "ANA", "Astros": "HOU", "Athletics": "OAK", "Blue Jays": "TOR",
    "Braves": "ATL", "Brewers": "MIL", "Cubs": "CHN", "Cardinals": "SLN",
    "Diamondbacks": "ARI", "Dodgers": "LAN", "Indians": "CLE", "Royals": "KCA",
    "Mariners": "SEA", "Mets": "NYN", "Nationals": "WAS", "Orioles": "BAL",
    "Phillies": "PHI", "Pirates": "PIT", "Rangers": "TEX", "Red Sox": "BOS",
    "Reds": "CIN", "Rockies": "COL", "Padres": "SDN", "Giants": "SFN",
    "Rays": "TBA", "Tigers": "DET", "Twins": "MIN", "White Sox": "CHA",
    "Yankees": "NYA",
}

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


def _parsear_retrosheet(season: int) -> list[dict]:
    p = RS_DIR / f"gl{season}.txt"
    if not p.exists():
        return []
    out = []
    with open(p, encoding="latin-1") as f:
        for row in csv.reader(f):
            out.append({"date": row[0], "away_code": row[3], "home_code": row[6],
                        "away_score": int(row[9]), "home_score": int(row[10])})
    return out


def cargar_partidos_2022_2025() -> list[dict]:
    """Carga y verifica contra Retrosheet los partidos 2022-2025 (y el
    resto de 2021, que se descarta mas abajo) del dataset nuevo. Devuelve
    solo temporada regular, con marcador verificado, con codigo
    Retrosheet, y con cuota de run line de la linea principal
    (home_spread in {-1.5, 1.5}) de un solo libro fijo por partido."""
    rs_by_date_pair = defaultdict(dict)
    for season in range(2021, 2026):
        for g in _parsear_retrosheet(season):
            rs_by_date_pair[g["date"]][(g["home_code"], g["away_code"])] = (g["home_score"], g["away_score"])

    with open(NUEVO_DATASET_PATH, encoding="utf-8") as f:
        crudo = json.load(f)

    limpios = []
    descartados = {"no_regular": 0, "sin_mapeo_equipo": 0, "no_en_retrosheet": 0,
                    "marcador_no_coincide": 0, "sin_run_line_principal": 0}
    for date_str, partidos in crudo.items():
        season = int(date_str[:4])
        if season < 2022:
            continue  # 2021 ya cubierto por el dataset viejo (Ronda 1-3)
        rs_date = date_str.replace("-", "")
        for g in partidos:
            gv = g.get("gameView", {})
            if gv.get("gameType") != "R":
                descartados["no_regular"] += 1
                continue
            home_full = gv.get("homeTeam", {}).get("fullName")
            away_full = gv.get("awayTeam", {}).get("fullName")
            hc = FULLNAME_A_CODIGO_RETROSHEET.get(home_full)
            ac = FULLNAME_A_CODIGO_RETROSHEET.get(away_full)
            hs, aws = gv.get("homeTeamScore"), gv.get("awayTeamScore")
            if hc is None or ac is None or hs is None or aws is None:
                descartados["sin_mapeo_equipo"] += 1
                continue
            real = rs_by_date_pair.get(rs_date, {}).get((hc, ac))
            if real is None:
                descartados["no_en_retrosheet"] += 1
                continue
            if real != (hs, aws):
                descartados["marcador_no_coincide"] += 1
                continue

            pointspread = g.get("odds", {}).get("pointspread", [])
            elegido = None
            for libro in ORDEN_LIBROS_PREFERIDO:
                cands = [p for p in pointspread if p["sportsbook"] == libro
                         and p["currentLine"]["homeSpread"] in (-1.5, 1.5)]
                if cands:
                    elegido = cands[0]
                    break
            if elegido is None:
                descartados["sin_run_line_principal"] += 1
                continue

            limpios.append({
                "season": season, "date": int(rs_date),
                "home": hc, "away": ac,
                "home_runs": hs, "away_runs": aws,
                "home_spread": elegido["currentLine"]["homeSpread"],
                "home_spread_odds": elegido["currentLine"]["homeOdds"],
                "away_spread_odds": elegido["currentLine"]["awayOdds"],
            })

    limpios.sort(key=lambda g: (g["date"], g["season"]))
    print(f"2022-2025 (fuente nueva): {len(limpios)} partidos limpios de temporada regular")
    print(f"Descartados: {descartados}")
    return limpios


def ejecutar():
    # ---- Fase 1: replica 2011-2021 para llegar al mismo estado "calentado" ----
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()

    elo = defaultdict(lambda: bm.ELO_INICIAL)
    anotadas = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    dispersion = bm.DispersionCarreras()

    # Fase 1: 2011-2021, mismo mapeo nickname->codigo para que el estado
    # quede en el MISMO espacio de claves que va a usar la fase 2 (codigo
    # Retrosheet), y asi el Elo/tasas de un equipo se sigan acumulando sin
    # cortes al pasar de una fuente a la otra.
    for g in partidos_2011_2021:
        home = NICK_A_CODIGO_RETROSHEET.get(g["home"], g["home"])
        away = NICK_A_CODIGO_RETROSHEET.get(g["away"], g["away"])
        p_home = bm.prob_elo_local(elo[home], elo[away])
        home_gano = 1 if g["home_runs"] > g["away_runs"] else 0
        elo[home] += bm.ELO_K * (home_gano - p_home)
        elo[away] -= bm.ELO_K * (home_gano - p_home)
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"]))
        dispersion.actualizar(float(g["away_runs"]))

    print(f"\nEstado tras replicar 2011-2021: {len(elo)} equipos, r_nb={dispersion.r_actual():.2f}")

    # Fase 2: 2022-2025 (fuente nueva) -- evaluacion real de este script
    registros = []
    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok = (len(anotadas[home]) >= bm.MIN_ROLLING_PARA_CONFIAR and len(permitidas[home]) >= bm.MIN_ROLLING_PARA_CONFIAR
              and len(anotadas[away]) >= bm.MIN_ROLLING_PARA_CONFIAR and len(permitidas[away]) >= bm.MIN_ROLLING_PARA_CONFIAR)
        if ok:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            defensa_away = np.mean(permitidas[away]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home = np.mean(permitidas[home]) / liga_avg
            lh = max(0.5, liga_avg * ataque_home * defensa_away)
            la = max(0.5, liga_avg * ataque_away * defensa_home)
            r_nb = dispersion.r_actual()
            matriz = bm.generar_matriz_nb_carreras(lh, la, r_nb)
            p_home_cubre_modelo = bm.prob_home_cubre_runline(matriz, g["home_spread"])
            p_home_cubre_mkt, _ = bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])
            p_blend = PESO_MODELO * p_home_cubre_modelo + (1 - PESO_MODELO) * p_home_cubre_mkt
            margen = g["home_runs"] - g["away_runs"]
            home_cubre = 1 if margen > -g["home_spread"] else 0
            registros.append({
                "season": g["season"], "p_modelo": p_home_cubre_modelo,
                "p_mercado": p_home_cubre_mkt, "p_blend": p_blend, "y": home_cubre,
            })

        p_home_elo = bm.prob_elo_local(elo[home], elo[away])
        home_gano = 1 if g["home_runs"] > g["away_runs"] else 0
        elo[home] += bm.ELO_K * (home_gano - p_home_elo)
        elo[away] -= bm.ELO_K * (home_gano - p_home_elo)
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"]))
        dispersion.actualizar(float(g["away_runs"]))

    return registros


def _acc_brier(p, y):
    p, y = np.array(p), np.array(y)
    acc = float(((p >= 0.5).astype(int) == y).mean())
    brier = float(((p - y) ** 2).mean())
    return acc, brier


if __name__ == "__main__":
    registros = ejecutar()
    n = len(registros)
    print(f"\nPartidos 2022-2025 evaluados (run line, rolling stats ya calientes): {n}")

    y = [r["y"] for r in registros]
    acc_modelo, brier_modelo = _acc_brier([r["p_modelo"] for r in registros], y)
    acc_mkt, brier_mkt = _acc_brier([r["p_mercado"] for r in registros], y)
    acc_blend, brier_blend = _acc_brier([r["p_blend"] for r in registros], y)

    print(f"\n{'Variante':30} {'Accuracy':>10} {'Brier':>10}")
    print(f"{'Modelo puro (Bin. Neg.)':30} {acc_modelo*100:9.2f}% {brier_modelo:10.4f}")
    print(f"{'Mercado real (vig-removed)':30} {acc_mkt*100:9.2f}% {brier_mkt:10.4f}")
    print(f"{'Blend 30/70 (FIJO, sin reajustar)':30} {acc_blend*100:9.2f}% {brier_blend:10.4f}")

    diff_acc = (acc_blend - acc_mkt) * 100
    diff_brier = brier_blend - brier_mkt
    print(f"\nBlend vs. mercado: accuracy {diff_acc:+.2f}pp, brier {diff_brier:+.4f} (mejor si negativo)")

    # bootstrap simple para no repetir el error de sacar conclusiones sin IC
    rng = np.random.default_rng(11)
    p_blend_arr, p_mkt_arr, y_arr = np.array([r["p_blend"] for r in registros]), np.array([r["p_mercado"] for r in registros]), np.array(y)
    acc_b = (p_blend_arr >= 0.5).astype(int) == y_arr
    acc_m = (p_mkt_arr >= 0.5).astype(int) == y_arr
    brier_b = (p_blend_arr - y_arr) ** 2
    brier_m = (p_mkt_arr - y_arr) ** 2
    d_acc, d_brier = [], []
    for _ in range(5000):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_b[idx].mean() - acc_m[idx].mean())
        d_brier.append(brier_b[idx].mean() - brier_m[idx].mean())
    d_acc, d_brier = np.array(d_acc), np.array(d_brier)
    print(f"IC 95% accuracy: [{100*np.percentile(d_acc,2.5):+.2f}, {100*np.percentile(d_acc,97.5):+.2f}]pp")
    print(f"IC 95% brier:    [{np.percentile(d_brier,2.5):+.4f}, {np.percentile(d_brier,97.5):+.4f}]")
    gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
    print(f"\n>>> El blend 30/70 le gana al mercado en accuracy Y brier, con IC95 que no cruza cero: {gana}")
