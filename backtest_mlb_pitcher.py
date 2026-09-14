#!/usr/bin/env python3
"""
Backtest walk-forward de rating de abridor para MLB, usando SOLO Retrosheet
(sin cruzar con el dataset de cuotas) -- compara Elo de equipo puro contra
Elo de equipo + abridor, prediciendo el ganador real de cada partido.

Por que no usa cuotas: se investigo cruzar data/raw/mlb_odds_2011_2021.json
(cuotas reales) con los game logs de Retrosheet por fecha/equipos para
adjuntar el abridor de cada partido, y el cruce resulto no confiable -- ver
mlb_diagnostico_y_diseno.md, seccion "Paso 1" para el detalle completo:
en ese dataset de cuotas, la fecha/marcador etiquetados en cada fila NO
corresponden de forma confiable al partido real de Retrosheet de esa fecha
(0% de coincidencia exacta por fecha+equipos, y hasta un intento de
reparacion por orden de aparicion fallo la validacion: favorito de mercado
quedo en 49.95%, practicamente azar, cuando en un mercado real tiene que
rondar 55%). Por eso este backtest NO compara contra el mercado -- compara
el modelo con abridor contra el modelo de solo equipo, ambos prediciendo el
resultado real de Retrosheet (que si es 100% confiable de por si: cada fila
de Retrosheet ya trae equipos, marcador y abridores en la misma fila, sin
necesidad de cruzar nada).

Fuente: game logs de Retrosheet (retrosheet.org/gamelogs), gratis, sin API
key, cacheados en data/raw/retrosheet/gl{season}.txt (se descargan solos si
faltan). Cubre 2011-2025 (mas temporadas que el dataset de cuotas, que solo
llega a 2021 -- ver Paso 4 del diagnostico).

Metodologia walk-forward: Elo de equipo y Elo de abridor se actualizan
partido a partido en orden cronologico real (Retrosheet trae fecha real,
sin el problema de fecha del dataset de cuotas); la prediccion de un
partido usa solo el estado de Elo ANTES de ese partido.

Uso:
    python backtest_mlb_pitcher.py
"""
import csv
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests

REPO = Path(__file__).resolve().parent
RS_DIR = REPO / "data" / "raw" / "retrosheet"
RS_DIR.mkdir(parents=True, exist_ok=True)

SEASONS = list(range(2011, 2026))
BURN_IN_HASTA = 2012           # 2011-2012 = calentamiento de Elo, no se evalua
TEMPORADA_EVAL_MIN = 2013

ELO_INICIAL = 1500.0
TEAM_ELO_K = 4.0
HOME_ADV_ELO = 24.0            # mismas constantes que backtest_mlb.py (team-only)

PITCHER_ELO_K = 3.0            # menor que el de equipo: una temporada trae
                                # ~30-33 aperturas por abridor contra ~162
                                # partidos por equipo -- señal mas ruidosa,
                                # update mas chico para no sobreajustar a un
                                # arranque puntual.
PITCHER_ELO_WEIGHT = 0.30      # combinado = elo_equipo + WEIGHT*(elo_pitcher-1500)
                                # 70/30 equipo/abridor, tal como quedo
                                # propuesto en el Paso 3 del diagnostico --
                                # NO se calibro contra este dataset (evita
                                # sobreajuste): es el mismo criterio "usar
                                # constantes razonables, no fiteadas" que ya
                                # se aplico a ELO_K/HOME_ADV_ELO de equipo.


def descargar_temporada(season: int) -> Path:
    txt_path = RS_DIR / f"gl{season}.txt"
    if txt_path.exists():
        return txt_path
    zip_path = RS_DIR / f"gl{season}.zip"
    if not zip_path.exists():
        url = f"https://www.retrosheet.org/gamelogs/gl{season}.zip"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        zip_path.write_bytes(r.content)
    with zipfile.ZipFile(zip_path) as z:
        # el TXT viene como GL{season}.TXT (mayusculas) dentro del zip
        for name in z.namelist():
            if name.upper() == f"GL{season}.TXT":
                with z.open(name) as src, open(txt_path, "wb") as dst:
                    dst.write(src.read())
                break
    return txt_path


def parsear_temporada(season: int) -> list[dict]:
    """Campos del game log de Retrosheet (ver glfields.txt):
    0=fecha, 3=cod. visitante, 6=cod. local, 9=carreras visitante,
    10=carreras local, 101=id abridor visitante, 103=id abridor local."""
    txt_path = descargar_temporada(season)
    out = []
    with open(txt_path, encoding="latin-1") as f:
        for row in csv.reader(f):
            if len(row) < 105:
                continue
            out.append({
                "season": season, "date": int(row[0]),
                "away_code": row[3], "home_code": row[6],
                "away_score": int(row[9]), "home_score": int(row[10]),
                "away_sp_id": row[101] or None, "home_sp_id": row[103] or None,
            })
    return out


def cargar_todas_las_temporadas() -> list[dict]:
    partidos = []
    for season in SEASONS:
        partidos.extend(parsear_temporada(season))
    partidos.sort(key=lambda g: (g["date"], g["season"]))
    print(f"Partidos Retrosheet {SEASONS[0]}-{SEASONS[-1]}: {len(partidos)}")
    return partidos


def prob_elo_local(elo_home: float, elo_away: float) -> float:
    return 1.0 / (1.0 + 10 ** (-((elo_home + HOME_ADV_ELO - elo_away) / 400.0)))


def brier(probs, resultados) -> float:
    return float(np.mean([(p - y) ** 2 for p, y in zip(probs, resultados)]))


def resumen(nombre: str, probs, resultados) -> dict:
    n = len(resultados)
    acc = float(np.mean([(p >= 0.5) == bool(y) for p, y in zip(probs, resultados)]))
    b = brier(probs, resultados)
    print(f"  {nombre:28} n={n:6}  accuracy={acc*100:6.2f}%  brier={b:.4f}")
    return {"n": n, "acc": acc, "brier": b}


def ejecutar():
    partidos = cargar_todas_las_temporadas()

    team_elo = defaultdict(lambda: ELO_INICIAL)
    pitcher_elo = defaultdict(lambda: ELO_INICIAL)

    regs_team_only, regs_team_pitcher = [], []
    n_con_ambos_abridores = 0

    for g in partidos:
        home, away = g["home_code"], g["away_code"]
        home_sp, away_sp = g["home_sp_id"], g["away_sp_id"]
        home_gano = 1 if g["home_score"] > g["away_score"] else 0

        # ---- Variante (a): solo equipo ----
        p_team = prob_elo_local(team_elo[home], team_elo[away])

        # ---- Variante (b): equipo + abridor (ajuste neutro si falta id) ----
        tiene_ambos = bool(home_sp) and bool(away_sp)
        if tiene_ambos:
            comb_home = team_elo[home] + PITCHER_ELO_WEIGHT * (pitcher_elo[home_sp] - ELO_INICIAL)
            comb_away = team_elo[away] + PITCHER_ELO_WEIGHT * (pitcher_elo[away_sp] - ELO_INICIAL)
        else:
            comb_home, comb_away = team_elo[home], team_elo[away]
        p_pitcher = 1.0 / (1.0 + 10 ** (-((comb_home + HOME_ADV_ELO - comb_away) / 400.0)))

        if g["season"] >= TEMPORADA_EVAL_MIN:
            regs_team_only.append((p_team, home_gano))
            regs_team_pitcher.append((p_pitcher, home_gano))
            if tiene_ambos:
                n_con_ambos_abridores += 1

        # ---- Actualizar Elo (SIEMPRE despues de predecir) ----
        team_elo[home] = team_elo[home] + TEAM_ELO_K * (home_gano - p_team)
        team_elo[away] = team_elo[away] - TEAM_ELO_K * (home_gano - p_team)
        if tiene_ambos:
            pitcher_elo[home_sp] = pitcher_elo[home_sp] + PITCHER_ELO_K * (home_gano - p_pitcher)
            pitcher_elo[away_sp] = pitcher_elo[away_sp] - PITCHER_ELO_K * (home_gano - p_pitcher)

    return regs_team_only, regs_team_pitcher, n_con_ambos_abridores


if __name__ == "__main__":
    to, tp, n_ambos = ejecutar()
    n_eval = len(to)
    print(f"\nPartidos evaluados (temporadas >= {TEMPORADA_EVAL_MIN}): {n_eval}")
    print(f"Con ambos abridores identificados: {n_ambos} ({100*n_ambos/n_eval:.1f}%)")

    print("\n" + "=" * 70)
    print("MONEYLINE -- prediccion del ganador real (SIN cuotas, SIN mercado)")
    print("=" * 70)
    r_to = resumen("Solo equipo (Elo)", [p for p, _ in to], [y for _, y in to])
    r_tp = resumen("Equipo + abridor (Elo)", [p for p, _ in tp], [y for _, y in tp])

    diff_acc = (r_tp["acc"] - r_to["acc"]) * 100
    diff_brier = r_tp["brier"] - r_to["brier"]
    print(f"\nDiferencia (equipo+abridor menos solo equipo): "
          f"accuracy {diff_acc:+.2f}pp, brier {diff_brier:+.4f}")
    print("(brier mas bajo = mejor)")
