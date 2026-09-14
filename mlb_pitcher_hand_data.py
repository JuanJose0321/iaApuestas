#!/usr/bin/env python3
"""
Ronda 19 -- ultima de las 3 lineas pendientes de la Ronda 13: alineacion
real. Version acotada: en vez de bajar la alineacion completa de
bateadores (que requiere re-descargar cada boxscore para extraer
`battingOrder`, ademas de handedness de cada bateador -- una fuente
mucho mas pesada), se prueba primero el split ofensivo de EQUIPO segun la
mano del abridor rival (zurdo/derecho) -- señal de plataforma bien
conocida en sabermetria, y mucho mas barata: solo hace falta la mano de
cada abridor que ya identificamos en `data/raw/mlb_boxscores/`
(home_starter_id/away_starter_id, Ronda 11/13).

Fuente: `/api/v1/people?personIds=...` (gratis, sin API key, admite
multiples IDs por llamada -- confirmado con una llamada real: id 592789
= Noah Syndergaard, pitchHand.code='R' aunque batea zurdo). La mano de
un pitcher no cambia nunca, asi que el cache es permanente, sin
resumibilidad por fecha -- solo hace falta pedir cada ID una vez.

Cache: data/raw/mlb_pitcher_hand.json ({pitcher_id: "L"|"R"|"S"}).

Uso:
    python mlb_pitcher_hand_data.py descargar
"""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd

REPO = Path(__file__).resolve().parent
CACHE_PATH = REPO / "data" / "raw" / "mlb_pitcher_hand.json"
LOTE = 100  # el endpoint admite muchos IDs por llamada, se pide en lotes conservadores


def _ids_abridores() -> set[int]:
    ids = set()
    for g in mbd.cargar_todas():
        if g.get("home_starter_id"):
            ids.add(g["home_starter_id"])
        if g.get("away_starter_id"):
            ids.add(g["away_starter_id"])
    return ids


def _cargar_cache() -> dict:
    if CACHE_PATH.exists():
        return {int(k): v for k, v in json.loads(CACHE_PATH.read_text(encoding="utf-8")).items()}
    return {}


def descargar() -> None:
    cache = _cargar_cache()
    faltantes = sorted(_ids_abridores() - set(cache.keys()))
    print(f"Abridores unicos: {len(cache) + len(faltantes)}, {len(cache)} ya cacheados, {len(faltantes)} por descargar.")
    for i in range(0, len(faltantes), LOTE):
        lote = faltantes[i:i + LOTE]
        r = requests.get("https://statsapi.mlb.com/api/v1/people",
                          params={"personIds": ",".join(map(str, lote))}, timeout=30)
        r.raise_for_status()
        for p in r.json().get("people", []):
            mano = p.get("pitchHand", {}).get("code")
            if mano:
                cache[p["id"]] = mano
        print(f"  {min(i + LOTE, len(faltantes))}/{len(faltantes)} procesados")
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    print(f"listo -- {len(cache)} pitchers con mano cacheada en {CACHE_PATH}")


def cargar() -> dict:
    return _cargar_cache()


if __name__ == "__main__":
    descargar()
