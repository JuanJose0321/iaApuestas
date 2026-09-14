#!/usr/bin/env python3
"""
Ronda 24 -- control de confusion sobre el piloto de BvP
(`bvp_piloto.py`): la correlacion cruda (r=+0.28 a +0.33 en dos corridas)
podria ser espuria -- un equipo con buen bateo EN GENERAL tambien va a
tener buen OPS historico contra CUALQUIER abridor especifico, sin que el
matchup en si aporte nada nuevo mas alla de "este equipo bateaba bien".
Este script cruza los mismos partidos del piloto con el ataque rolling
de equipo YA validado (el mismo `ataque_home_base` de produccion) para
ver si `team_ops_bvp` sigue prediciendo carreras DESPUES de controlar por
la calidad general del equipo.

Uso:
    python bvp_control_confusion.py
"""
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025

ROLLING_N = bm.ROLLING_N
CACHE_CRUDO = Path(__file__).resolve().parent / "data" / "raw" / "bvp_piloto_crudo.json"


def cargar_registros_piloto() -> list[dict]:
    import mlb_bullpen_data as mbd
    import mlb_lineup_data as mld
    crudo = json.loads(CACHE_CRUDO.read_text(encoding="utf-8"))
    resultados = {tuple(json.loads(k)): (tuple(v) if v is not None else None) for k, v in crudo.items()}

    lineups_2023 = {l["gamePk"]: l for l in mld.cargar_temporada(2023)}
    boxes_2023 = {g["gamePk"]: g for g in mbd.cargar_temporada(2023)}

    registros = []
    gamepks = {gp for (gp, _, _) in resultados}
    for gamePk in gamepks:
        l, box = lineups_2023.get(gamePk), boxes_2023.get(gamePk)
        if not l or not box:
            continue
        for lado, batters, runs, team in (
            ("home", l["home_batters"], box["home_score"], box["home_code"]),
            ("away", l["away_batters"], box["away_score"], box["away_code"]),
        ):
            opss = [resultados[(gamePk, lado, b)][0] for b in batters
                    if (gamePk, lado, b) in resultados and resultados[(gamePk, lado, b)] is not None]
            if len(opss) >= 5:
                registros.append({"team_ops_bvp": float(np.mean(opss)), "runs": runs,
                                   "date": box["date"], "team": team})
    return registros


def calcular_ataque_base_por_fecha() -> dict:
    """{(date, team) -> ataque_base} replicando el walk-forward de siempre
    hasta (sin incluir) cada partido, para toda la temporada 2022-2025."""
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    anotadas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0

    for g in partidos_2011_2021:
        home = NICK_A_CODIGO_RETROSHEET.get(g["home"], g["home"])
        away = NICK_A_CODIGO_RETROSHEET.get(g["away"], g["away"])
        anotadas[home].append(g["home_runs"]); anotadas[away].append(g["away_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]; n_juego_liga += 2

    out = {}
    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        if len(anotadas[home]) >= 10:
            out[(str(g["date"]), home)] = np.mean(anotadas[home]) / liga_avg
        if len(anotadas[away]) >= 10:
            out[(str(g["date"]), away)] = np.mean(anotadas[away]) / liga_avg
        anotadas[home].append(g["home_runs"]); anotadas[away].append(g["away_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]; n_juego_liga += 2
    return out


def main():
    registros = cargar_registros_piloto()
    ataque_por_fecha = calcular_ataque_base_por_fecha()
    print(f"Registros del piloto: {len(registros)}")

    completos = []
    for r in registros:
        ab = ataque_por_fecha.get((r["date"], r["team"]))
        if ab is not None:
            completos.append({**r, "ataque_base": ab})
    n = len(completos)
    print(f"Con ataque_base rolling disponible: {n}")
    if n < 20:
        print("muestra insuficiente para el control"); return

    ops = np.array([c["team_ops_bvp"] for c in completos])
    ataque = np.array([c["ataque_base"] for c in completos])
    runs = np.array([c["runs"] for c in completos], dtype=float)

    r_ops_ataque = float(np.corrcoef(ops, ataque)[0, 1])
    print(f"\ncorrelacion team_ops_bvp vs ataque_base del equipo (calidad general): r={r_ops_ataque:+.4f}")
    print("(si es alta, gran parte de la señal cruda del piloto es solo 'este equipo batea bien', no el matchup especifico)")

    r_simple = float(np.corrcoef(ops, runs)[0, 1])
    print(f"\ncorrelacion simple team_ops_bvp vs carreras (sin controlar): r={r_simple:+.4f}")

    X = np.column_stack([np.ones(n), ataque, ops])
    coef, *_ = np.linalg.lstsq(X, runs, rcond=None)
    pred = X @ coef
    resid = runs - pred
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((runs - runs.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    print(f"\nregresion multivariable: runs = {coef[0]:+.3f} {coef[1]:+.3f}*ataque_base {coef[2]:+.3f}*ops_bvp  (R2={r2:.3f})")
    print("(coeficiente de ops_bvp DESPUES de controlar ataque_base -- esto es lo que importa, no la correlacion simple de arriba)")

    # bootstrap del coeficiente de ops_bvp controlando ataque_base
    rng = np.random.default_rng(24)
    coefs_boot = []
    for _ in range(5000):
        idx = rng.integers(0, n, n)
        Xi, yi = X[idx], runs[idx]
        try:
            ci, *_ = np.linalg.lstsq(Xi, yi, rcond=None)
            coefs_boot.append(ci[2])
        except np.linalg.LinAlgError:
            continue
    coefs_boot = np.array(coefs_boot)
    print(f"IC del coeficiente de ops_bvp (controlando ataque_base): [{np.percentile(coefs_boot,2.5):+.3f}, {np.percentile(coefs_boot,97.5):+.3f}]")


if __name__ == "__main__":
    main()
