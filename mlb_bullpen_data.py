#!/usr/bin/env python3
"""
Descarga y cachea, por temporada, las lineas de pitcheo por partido de la
MLB Stats API (statsapi.mlb.com, gratis, sin API key -- misma fuente que ya
usa mlb_live_tracking.py para resultados en vivo) separando abridor de
bullpen via el flag `gamesStarted` de cada pitcher en el boxscore.

Nunca se habia aislado el bullpen en este proyecto: los game logs de
Retrosheet (data/raw/retrosheet/gl*.txt) solo traen el ID del abridor y el
marcador total del equipo, sin desglose de cuantas carreras/entradas le
tocaron al bullpen especificamente. Ver mlb_diagnostico_y_diseño.md, Ronda
10 y la ronda de bullpen para el contexto completo.

Cache resumible: data/raw/mlb_boxscores/{season}.jsonl, una linea por
partido ya descargado -- si se corta la descarga, la proxima corrida
retoma donde quedo (no vuelve a pedir gamePks ya cacheados).

Uso:
    python mlb_bullpen_data.py descargar 2022
    python mlb_bullpen_data.py descargar_todo   # 2022-2025
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent
CACHE_DIR = REPO / "data" / "raw" / "mlb_boxscores"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TEMPORADAS = (2022, 2023, 2024, 2025)  # mismo rango que el dataset de cuotas verificado (Ronda 7/8)
N_WORKERS = 8
TIMEOUT_S = 15

# MLB Stats API team id -> codigo Retrosheet de 3 letras (confirmado con
# /api/v1/teams?sportId=1&season=2024 -- 30 equipos activos).
TEAM_ID_A_CODIGO_RETROSHEET = {
    108: "ANA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHN", 113: "CIN",
    114: "CLE", 115: "COL", 116: "DET", 117: "HOU", 118: "KCA", 119: "LAN",
    120: "WAS", 121: "NYN", 133: "OAK", 134: "PIT", 135: "SDN", 136: "SEA",
    137: "SFN", 138: "SLN", 139: "TBA", 140: "TEX", 141: "TOR", 142: "MIN",
    143: "PHI", 144: "ATL", 145: "CHA", 146: "MIA", 147: "NYA", 158: "MIL",
}


def _parse_ip_a_outs(ip_str: str | None) -> int:
    """MLB expresa entradas lanzadas como X.Y donde Y son TERCIOS de
    entrada (0/1/2), no decimal -- "4.1" es 4 y 1/3, no 4.1 entradas."""
    if not ip_str:
        return 0
    entero, _, tercio = ip_str.partition(".")
    return int(entero) * 3 + (int(tercio) if tercio else 0)


def _listar_gamepks_temporada(season: int) -> list[dict]:
    """Partidos de temporada regular ya finalizados de esa temporada."""
    url = "https://statsapi.mlb.com/api/v1/schedule"
    params = {"sportId": 1, "season": season, "gameType": "R"}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    juegos = []
    for fecha in data.get("dates", []):
        for g in fecha.get("games", []):
            if g.get("status", {}).get("detailedState") != "Final":
                continue
            juegos.append({
                "gamePk": g["gamePk"], "date": fecha["date"],
                "home_id": g["teams"]["home"]["team"]["id"],
                "away_id": g["teams"]["away"]["team"]["id"],
            })
    return juegos


def _lineas_equipo(team_block: dict) -> tuple[int, int, int, int, int | None]:
    """(starter_outs, starter_er, bullpen_outs, bullpen_er, starter_mlb_id)
    de un lado del boxscore, usando el flag gamesStarted por pitcher para
    separar. starter_mlb_id es el ID de jugador de la MLB Stats API (para
    cruzar con leaderboards de Statcast/Baseball Savant, que usan el mismo
    ID) -- no confundir con el ID de abridor de Retrosheet, que es otro
    esquema."""
    starter_outs = starter_er = bullpen_outs = bullpen_er = 0
    starter_id = None
    players = team_block.get("players", {})
    for pid in team_block.get("pitchers", []):
        p = players.get(f"ID{pid}")
        if not p:
            continue
        stat = p.get("stats", {}).get("pitching", {})
        outs = _parse_ip_a_outs(stat.get("inningsPitched"))
        er = stat.get("earnedRuns", 0) or 0
        if stat.get("gamesStarted"):
            starter_outs += outs
            starter_er += er
            starter_id = pid
        else:
            bullpen_outs += outs
            bullpen_er += er
    return starter_outs, starter_er, bullpen_outs, bullpen_er, starter_id


def _descargar_boxscore(juego: dict) -> dict | None:
    hc = TEAM_ID_A_CODIGO_RETROSHEET.get(juego["home_id"])
    ac = TEAM_ID_A_CODIGO_RETROSHEET.get(juego["away_id"])
    if hc is None or ac is None:
        return None
    url = f"https://statsapi.mlb.com/api/v1/game/{juego['gamePk']}/boxscore"
    try:
        r = requests.get(url, timeout=TIMEOUT_S)
        r.raise_for_status()
        box = r.json()
    except Exception as e:
        print(f"  aviso: fallo boxscore {juego['gamePk']}: {e}")
        return None
    home = box.get("teams", {}).get("home", {})
    away = box.get("teams", {}).get("away", {})
    home_score = home.get("teamStats", {}).get("batting", {}).get("runs")
    away_score = away.get("teamStats", {}).get("batting", {}).get("runs")
    if home_score is None or away_score is None:
        return None
    h_sp_outs, h_sp_er, h_bp_outs, h_bp_er, h_sp_id = _lineas_equipo(home)
    a_sp_outs, a_sp_er, a_bp_outs, a_bp_er, a_sp_id = _lineas_equipo(away)
    return {
        "gamePk": juego["gamePk"], "date": juego["date"].replace("-", ""),
        "home_code": hc, "away_code": ac,
        "home_score": home_score, "away_score": away_score,
        "home_starter_outs": h_sp_outs, "home_starter_er": h_sp_er,
        "home_bullpen_outs": h_bp_outs, "home_bullpen_er": h_bp_er,
        "away_starter_outs": a_sp_outs, "away_starter_er": a_sp_er,
        "away_bullpen_outs": a_bp_outs, "away_bullpen_er": a_bp_er,
        "home_starter_id": h_sp_id, "away_starter_id": a_sp_id,
        "home_pitcher_ids": list(home.get("pitchers", [])),
        "away_pitcher_ids": list(away.get("pitchers", [])),
    }


def descargar_temporada(season: int) -> None:
    cache_path = CACHE_DIR / f"{season}.jsonl"
    ya_cacheados = set()
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ya_cacheados.add(json.loads(line)["gamePk"])
    juegos = _listar_gamepks_temporada(season)
    faltantes = [g for g in juegos if g["gamePk"] not in ya_cacheados]
    print(f"{season}: {len(juegos)} partidos finalizados, {len(ya_cacheados)} ya cacheados, "
          f"{len(faltantes)} por descargar.")
    if not faltantes:
        return
    n_ok = n_falla = 0
    with open(cache_path, "a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futuros = {ex.submit(_descargar_boxscore, g): g for g in faltantes}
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
    cache_path = CACHE_DIR / f"{season}.jsonl"
    if not cache_path.exists():
        return []
    with open(cache_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cargar_todas() -> list[dict]:
    out = []
    for season in TEMPORADAS:
        out.extend(cargar_temporada(season))
    out.sort(key=lambda g: (g["date"], g["gamePk"]))
    return out


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else None
    if accion == "descargar" and len(sys.argv) > 2:
        descargar_temporada(int(sys.argv[2]))
    elif accion == "descargar_todo":
        for s in TEMPORADAS:
            descargar_temporada(s)
    else:
        print("Uso: python mlb_bullpen_data.py descargar <season> | descargar_todo")
