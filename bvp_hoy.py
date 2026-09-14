#!/usr/bin/env python3
"""
Reporte informativo de HOY usando la señal de BvP validada en la Ronda
24 (piloto: r=+0.28 a +0.33, sobrevive control de confusion por calidad
general de equipo). No es el backtest completo (esa descarga de 106,538
pares sigue corriendo de fondo) -- esto pide en vivo, solo para los
partidos de hoy, el historial bateador-vs-abridor de los 9 titulares
confirmados de cada equipo contra el abridor probable rival.

Aviso: esto es EXPLORATORIO, no el modelo validado -- el piloto tenia
n=83-140 partidos, no las miles de partidos de un backtest completo.
Usalo como referencia, no como señal lista para apostar.

Uso:
    python bvp_hoy.py
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlb_bvp_data import _descargar_par

MIN_PA_HISTORIAL = 3  # mas laxo que el piloto (5) para no perder casi todos los partidos de hoy


def _ops_de_temporadas(temporadas: list[dict]) -> tuple[float, int] | None:
    pa = ab = h = bb = hbp = sf = tb = 0
    for t in temporadas or []:
        pa += t["pa"]; ab += t["ab"]; h += t["h"]; bb += t["bb"]; hbp += t["hbp"]; sf += t["sf"]; tb += t["tb"]
    if pa < MIN_PA_HISTORIAL:
        return None
    obp_denom = ab + bb + hbp + sf
    obp = (h + bb + hbp) / obp_denom if obp_denom > 0 else 0.0
    slg = tb / ab if ab > 0 else 0.0
    return obp + slg, pa


def _titulares(team_block: dict) -> list[tuple[int, str]]:
    players = team_block.get("players", {})
    orden = []
    for pid in team_block.get("batters", []):
        p = players.get(f"ID{pid}")
        bo = p.get("battingOrder") if p else None
        nombre = p.get("person", {}).get("fullName", "?") if p else "?"
        if bo and bo.isdigit() and int(bo) % 100 == 0:
            orden.append((int(bo), pid, nombre))
    orden.sort()
    return [(pid, nombre) for _, pid, nombre in orden]


def analizar_partido(gamePk: int, away_name: str, home_name: str,
                      away_pitcher_id: int | None, home_pitcher_id: int | None,
                      away_pitcher_name: str, home_pitcher_name: str) -> None:
    r = requests.get(f"https://statsapi.mlb.com/api/v1/game/{gamePk}/boxscore", timeout=15)
    box = r.json()
    home_bat = _titulares(box["teams"]["home"])
    away_bat = _titulares(box["teams"]["away"])
    print(f"\n{away_name} @ {home_name}  (abridores: {away_pitcher_name} vs {home_pitcher_name})")
    if len(home_bat) < 8 or len(away_bat) < 8:
        print("  alineacion aun no confirmada, salto.")
        return

    def _reporte_equipo(nombre_equipo: str, bateadores: list[tuple[int, str]], pitcher_id: int | None, pitcher_nombre: str):
        if pitcher_id is None:
            print(f"  {nombre_equipo}: sin abridor rival identificado."); return
        with ThreadPoolExecutor(max_workers=9) as ex:
            futuros = {ex.submit(_descargar_par, bid, pitcher_id): (bid, nombre) for bid, nombre in bateadores}
            resultados = {}
            for fut in as_completed(futuros):
                bid, nombre = futuros[fut]
                resultados[bid] = (nombre, fut.result())
        opss, detalle = [], []
        for bid, (nombre, temporadas) in resultados.items():
            r_ops = _ops_de_temporadas(temporadas)
            if r_ops is not None:
                opss.append(r_ops[0])
                detalle.append(f"{nombre} ({r_ops[1]}PA, OPS={r_ops[0]:.3f})")
        if opss:
            print(f"  {nombre_equipo} vs {pitcher_nombre}: OPS_bvp equipo = {np.mean(opss):.3f} "
                  f"({len(opss)}/9 titulares con historial >= {MIN_PA_HISTORIAL} PA)")
            for d in detalle:
                print(f"    - {d}")
        else:
            print(f"  {nombre_equipo} vs {pitcher_nombre}: ningun titular con historial suficiente contra este abridor.")

    _reporte_equipo(home_name, home_bat, away_pitcher_id, away_pitcher_name)
    _reporte_equipo(away_name, away_bat, home_pitcher_id, home_pitcher_name)


def main():
    hoy = date.today().isoformat()
    r = requests.get("https://statsapi.mlb.com/api/v1/schedule",
                      params={"sportId": 1, "date": hoy, "hydrate": "probablePitcher"}, timeout=15)
    d = r.json()
    juegos = [g for fecha in d.get("dates", []) for g in fecha.get("games", [])]
    print(f"Partidos de hoy ({hoy}): {len(juegos)}")
    for g in juegos:
        home, away = g["teams"]["home"], g["teams"]["away"]
        hp = home.get("probablePitcher", {})
        ap = away.get("probablePitcher", {})
        analizar_partido(g["gamePk"], away["team"]["name"], home["team"]["name"],
                          ap.get("id"), hp.get("id"), ap.get("fullName", "?"), hp.get("fullName", "?"))


if __name__ == "__main__":
    main()
