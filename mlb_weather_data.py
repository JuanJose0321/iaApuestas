#!/usr/bin/env python3
"""
Ronda 18: clima real, la penultima de las 3 lineas pendientes de la
Ronda 13. Confirmado con una llamada real (ver mlb_diagnostico_y_diseño.md):
el mismo endpoint de boxscore que ya usa `mlb_bullpen_data.py` (Ronda 11)
trae clima y viento reales en el campo `info` -- nunca se habia guardado
porque esa ronda solo extraia pitcheo. No hace falta ninguna fuente
nueva, solo volver a pedir el boxscore de cada gamePk ya cacheado y
guardar esos dos campos.

Ejemplo real: {"label": "Weather", "value": "85 degrees, Clear."},
{"label": "Wind", "value": "3 mph, Out To LF."}. Estadios con techo
cerrado o domo fijo devuelven algo como "Dome" o "Roof Closed" en vez de
temperatura -- se guarda el string crudo, sin parsear, para no perder
informacion; el parseo (temperatura, condicion, velocidad/direccion de
viento, dome-si-no) se hace en el backtest que consume esto.

Cache resumible: data/raw/mlb_weather/{season}.jsonl, una linea por
gamePk ya descargado -- retoma donde quedo si se corta.

Uso:
    python mlb_weather_data.py descargar 2022
    python mlb_weather_data.py descargar_todo   # 2022-2025
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd

REPO = Path(__file__).resolve().parent
CACHE_DIR = REPO / "data" / "raw" / "mlb_weather"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TEMPORADAS = (2022, 2023, 2024, 2025)
N_WORKERS = 8
TIMEOUT_S = 15


def _gamepks_temporada(season: int) -> list[tuple[int, str]]:
    """[(gamePk, date)] reusando el cache de mlb_bullpen_data (ya
    descargado en la Ronda 11/14), sin volver a pedir el calendario."""
    return [(g["gamePk"], g["date"]) for g in mbd.cargar_temporada(season)]


def _descargar_clima(gamePk: int) -> dict | None:
    url = f"https://statsapi.mlb.com/api/v1/game/{gamePk}/boxscore"
    try:
        r = requests.get(url, timeout=TIMEOUT_S)
        r.raise_for_status()
        box = r.json()
    except Exception as e:
        print(f"  aviso: fallo clima {gamePk}: {e}")
        return None
    info = {item.get("label"): item.get("value") for item in box.get("info", [])}
    if "Weather" not in info and "Wind" not in info:
        return None
    return {
        "gamePk": gamePk,
        "weather_raw": info.get("Weather", ""),
        "wind_raw": info.get("Wind", ""),
        "venue_raw": info.get("Venue", ""),
    }


def descargar_temporada(season: int) -> None:
    cache_path = CACHE_DIR / f"{season}.jsonl"
    ya_cacheados = set()
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ya_cacheados.add(json.loads(line)["gamePk"])
    juegos = _gamepks_temporada(season)
    faltantes = [pk for pk, _ in juegos if pk not in ya_cacheados]
    print(f"{season}: {len(juegos)} partidos, {len(ya_cacheados)} ya cacheados, {len(faltantes)} por descargar.")
    if not faltantes:
        return
    n_ok = n_falla = 0
    with open(cache_path, "a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futuros = {ex.submit(_descargar_clima, pk): pk for pk in faltantes}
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
        print("Uso: python mlb_weather_data.py descargar <season> | descargar_todo")
