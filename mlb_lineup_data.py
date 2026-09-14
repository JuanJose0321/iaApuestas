#!/usr/bin/env python3
"""
Ronda 20: escala la Ronda 19 (split de plataforma a nivel de EQUIPO) a la
alineacion real -- los 9 bateadores especificos que jugaron cada partido,
no el promedio del roster completo. Reusa el mismo boxscore que ya
pedimos para bullpen (Ronda 11) y clima (Ronda 18) -- confirmado con una
llamada real: cada jugador tiene `battingOrder` ("100".."900" para los 9
titulares que arrancan el partido; sufijos como "101" son sustitutos que
entraron despues, se ignoran a proposito -- lo que importa para el
platoon de la alineacion titular es quien empezo).

Cache resumible: data/raw/mlb_lineups/{season}.jsonl, una linea por
gamePk con los 9 batter_id de cada equipo en orden.

Uso:
    python mlb_lineup_data.py descargar 2022
    python mlb_lineup_data.py descargar_todo
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd

REPO = Path(__file__).resolve().parent
CACHE_DIR = REPO / "data" / "raw" / "mlb_lineups"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TEMPORADAS = (2022, 2023, 2024, 2025)
N_WORKERS = 8
TIMEOUT_S = 15


def _titulares(team_block: dict) -> list[int]:
    players = team_block.get("players", {})
    orden = []
    for pid in team_block.get("batters", []):
        p = players.get(f"ID{pid}")
        bo = p.get("battingOrder") if p else None
        if bo and bo.isdigit() and int(bo) % 100 == 0:
            orden.append((int(bo), pid))
    orden.sort()
    return [pid for _, pid in orden]


def _descargar_lineup(gamePk: int) -> dict | None:
    url = f"https://statsapi.mlb.com/api/v1/game/{gamePk}/boxscore"
    try:
        r = requests.get(url, timeout=TIMEOUT_S)
        r.raise_for_status()
        box = r.json()
    except Exception as e:
        print(f"  aviso: fallo lineup {gamePk}: {e}")
        return None
    home_bat = _titulares(box.get("teams", {}).get("home", {}))
    away_bat = _titulares(box.get("teams", {}).get("away", {}))
    if len(home_bat) < 8 or len(away_bat) < 8:  # DH a veces falta en boxscores viejos, 8 es tolerancia minima
        return None
    return {"gamePk": gamePk, "home_batters": home_bat, "away_batters": away_bat}


def descargar_temporada(season: int) -> None:
    cache_path = CACHE_DIR / f"{season}.jsonl"
    ya_cacheados = set()
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ya_cacheados.add(json.loads(line)["gamePk"])
    gamepks = [g["gamePk"] for g in mbd.cargar_temporada(season)]
    faltantes = [pk for pk in gamepks if pk not in ya_cacheados]
    print(f"{season}: {len(gamepks)} partidos, {len(ya_cacheados)} ya cacheados, {len(faltantes)} por descargar.")
    if not faltantes:
        return
    n_ok = n_falla = 0
    with open(cache_path, "a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futuros = {ex.submit(_descargar_lineup, pk): pk for pk in faltantes}
            for i, fut in enumerate(as_completed(futuros), 1):
                registro = fut.result()
                if registro is not None:
                    f.write(json.dumps(registro) + "\n")
                    n_ok += 1
                else:
                    n_falla += 1
                if i % 200 == 0:
                    f.flush()
                    print(f"  {season}: {i}/{len(faltantes)} procesados ({n_ok} ok, {n_falla} sin datos)")
    print(f"{season}: listo -- {n_ok} nuevos cacheados, {n_falla} sin datos utilizables.")


def cargar_temporada(season: int) -> list[dict]:
    p = CACHE_DIR / f"{season}.jsonl"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cargar_todas() -> dict:
    """{gamePk -> registro}"""
    out = {}
    for season in TEMPORADAS:
        for r in cargar_temporada(season):
            out[r["gamePk"]] = r
    return out


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else None
    if accion == "descargar" and len(sys.argv) > 2:
        descargar_temporada(int(sys.argv[2]))
    elif accion == "descargar_todo":
        for s in TEMPORADAS:
            descargar_temporada(s)
    else:
        print("Uso: python mlb_lineup_data.py descargar <season> | descargar_todo")
