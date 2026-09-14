#!/usr/bin/env python3
"""
Ronda 24: descarga completa de historial bateador-vs-abridor (BvP) para
2022-2025. El piloto (`bvp_piloto.py`) encontro la correlacion mas fuerte
de todo el proyecto (r=+0.28 a +0.33) y sobrevivio un control de
confusion serio (`bvp_control_confusion.py`): el OPS historico contra el
abridor especifico de hoy sigue prediciendo carreras DESPUES de
controlar por la calidad general de bateo del equipo (coeficiente
+6.52, IC[+3.29,+9.68]) -- no es solo "este equipo batea bien".

Fuente: `/api/v1/people/{batterId}/stats?stats=vsPlayer&opposingPlayerId=
{pitcherId}&group=hitting` (gratis, sin API key) -- devuelve el
desglose COMPLETO por temporada (no solo el acumulado a hoy), lo que
permite reconstruir el historial SIN lookahead en el backtest: para un
partido de la temporada Y, se filtran solo las temporadas < Y (mismo
criterio que el xERA de temporada anterior, Ronda 13).

106,538 pares bateador-abridor unicos en los lineups reales de
2022-2025 (Ronda 20) -- la descarga mas grande del proyecto. Cache
resumible POR BATEADOR: `data/raw/mlb_bvp/{batter_id}.json` =
{pitcher_id: [{season, pa, ab, h, bb, hbp, sf, tb}, ...]} -- si se corta,
la proxima corrida salta los bateadores ya completos (no vuelve a pedir
sus pares).

Uso:
    python mlb_bvp_data.py descargar
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd
import mlb_lineup_data as mld

REPO = Path(__file__).resolve().parent
CACHE_DIR = REPO / "data" / "raw" / "mlb_bvp"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TEMPORADAS = (2022, 2023, 2024, 2025)
N_WORKERS = 16
TIMEOUT_S = 15


def _pares_por_bateador() -> dict[int, set[int]]:
    """{batter_id -> {pitcher_id, ...}} de todos los enfrentamientos
    lineup-vs-abridor reales en 2022-2025."""
    por_batter: dict[int, set[int]] = {}
    for season in TEMPORADAS:
        lineups = mld.cargar_temporada(season)
        boxes = {g["gamePk"]: g for g in mbd.cargar_temporada(season)}
        for l in lineups:
            box = boxes.get(l["gamePk"])
            if not box:
                continue
            if box.get("away_starter_id"):
                for b in l["home_batters"]:
                    por_batter.setdefault(b, set()).add(box["away_starter_id"])
            if box.get("home_starter_id"):
                for b in l["away_batters"]:
                    por_batter.setdefault(b, set()).add(box["home_starter_id"])
    return por_batter


def _descargar_par(batter_id: int, pitcher_id: int) -> list[dict] | None:
    try:
        r = requests.get(f"https://statsapi.mlb.com/api/v1/people/{batter_id}/stats",
                          params={"stats": "vsPlayer", "opposingPlayerId": pitcher_id, "group": "hitting"},
                          timeout=TIMEOUT_S)
        r.raise_for_status()
        d = r.json()
    except Exception:
        return None
    temporadas = []
    for block in d.get("stats", []):
        if block["type"]["displayName"] != "vsPlayer":
            continue
        for s in block["splits"]:
            season = s.get("season")
            if season is None:
                continue
            st = s["stat"]
            temporadas.append({
                "season": int(season), "pa": st.get("plateAppearances", 0) or 0,
                "ab": st.get("atBats", 0) or 0, "h": st.get("hits", 0) or 0,
                "bb": st.get("baseOnBalls", 0) or 0, "hbp": st.get("hitByPitch", 0) or 0,
                "sf": st.get("sacFlies", 0) or 0, "tb": st.get("totalBases", 0) or 0,
            })
    return temporadas


def descargar() -> None:
    por_batter = _pares_por_bateador()
    print(f"Bateadores unicos: {len(por_batter)} | pares totales: {sum(len(v) for v in por_batter.values())}")
    t0 = time.time()
    hechos = 0
    for i, (batter_id, pitchers) in enumerate(sorted(por_batter.items()), 1):
        cache_path = CACHE_DIR / f"{batter_id}.json"
        if cache_path.exists():
            continue
        resultado = {}
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futuros = {ex.submit(_descargar_par, batter_id, pid): pid for pid in pitchers}
            for fut in as_completed(futuros):
                pid = futuros[fut]
                temporadas = fut.result()
                if temporadas:
                    resultado[pid] = temporadas
        cache_path.write_text(json.dumps(resultado), encoding="utf-8")
        hechos += 1
        if hechos % 25 == 0:
            transcurrido = time.time() - t0
            print(f"  {i}/{len(por_batter)} bateadores procesados ({hechos} nuevos, "
                  f"{transcurrido:.0f}s transcurridos, ~{transcurrido/hechos:.1f}s/bateador)")
    print(f"listo -- {hechos} bateadores nuevos cacheados en {CACHE_DIR}")


def cargar_bateador(batter_id: int) -> dict:
    p = CACHE_DIR / f"{batter_id}.json"
    if not p.exists():
        return {}
    return {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()}


def ops_previo(batter_id: int, pitcher_id: int, antes_de_temporada: int, min_pa: int = 5) -> float | None:
    """OPS del bateador contra ESE abridor, sumando solo temporadas
    < antes_de_temporada (sin lookahead). None si no hay historial
    suficiente (< min_pa turnos al bate)."""
    temporadas = cargar_bateador(batter_id).get(pitcher_id)
    if not temporadas:
        return None
    pa = ab = h = bb = hbp = sf = tb = 0
    for t in temporadas:
        if t["season"] >= antes_de_temporada:
            continue
        pa += t["pa"]; ab += t["ab"]; h += t["h"]; bb += t["bb"]; hbp += t["hbp"]; sf += t["sf"]; tb += t["tb"]
    if pa < min_pa:
        return None
    obp_denom = ab + bb + hbp + sf
    obp = (h + bb + hbp) / obp_denom if obp_denom > 0 else 0.0
    slg = tb / ab if ab > 0 else 0.0
    return obp + slg


if __name__ == "__main__":
    descargar()
