#!/usr/bin/env python3
"""
Ronda 20: mano de bateo (`batSide`) de cada bateador titular identificado
por `mlb_lineup_data.py` -- mismo endpoint y misma logica que
`mlb_pitcher_hand_data.py` (Ronda 19), pero para bateadores en vez de
abridores, y guardando `batSide` en vez de `pitchHand`. Switch-hitters
("S") tienen ventaja de plataforma SIEMPRE (eligen el lado favorable),
se tratan aparte en el modelo.

Cache: data/raw/mlb_batter_hand.json ({batter_id: "L"|"R"|"S"}).

Uso:
    python mlb_batter_hand_data.py descargar
"""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_lineup_data as mld

REPO = Path(__file__).resolve().parent
CACHE_PATH = REPO / "data" / "raw" / "mlb_batter_hand.json"
LOTE = 100


def _ids_bateadores() -> set[int]:
    ids = set()
    for g in mld.cargar_todas().values():
        ids.update(g["home_batters"])
        ids.update(g["away_batters"])
    return ids


def _cargar_cache() -> dict:
    if CACHE_PATH.exists():
        return {int(k): v for k, v in json.loads(CACHE_PATH.read_text(encoding="utf-8")).items()}
    return {}


def descargar() -> None:
    cache = _cargar_cache()
    faltantes = sorted(_ids_bateadores() - set(cache.keys()))
    print(f"Bateadores unicos: {len(cache) + len(faltantes)}, {len(cache)} ya cacheados, {len(faltantes)} por descargar.")
    for i in range(0, len(faltantes), LOTE):
        lote = faltantes[i:i + LOTE]
        r = requests.get("https://statsapi.mlb.com/api/v1/people",
                          params={"personIds": ",".join(map(str, lote))}, timeout=30)
        r.raise_for_status()
        for p in r.json().get("people", []):
            mano = p.get("batSide", {}).get("code")
            if mano:
                cache[p["id"]] = mano
        print(f"  {min(i + LOTE, len(faltantes))}/{len(faltantes)} procesados")
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    print(f"listo -- {len(cache)} bateadores con mano cacheada en {CACHE_PATH}")


def cargar() -> dict:
    return _cargar_cache()


if __name__ == "__main__":
    descargar()
