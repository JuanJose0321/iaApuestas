#!/usr/bin/env python3
"""
Ronda 24 (piloto barato antes de la descarga pesada, mismo criterio que
la Ronda 13): historial bateador-especifico contra el abridor ESPECIFICO
de hoy (BvP, "batter vs pitcher" -- lo que muestran las transmisiones,
"Fulano esta 3-de-10 de por vida contra este abridor"). Distinto del
split de plataforma de la Ronda 19/20 (que solo mira la MANO del
abridor, no su identidad especifica).

Fuente: `/api/v1/people/{batterId}/stats?stats=vsPlayer&opposingPlayerId=
{pitcherId}&group=hitting` (gratis, sin API key) -- confirmado con una
llamada real que devuelve el historial COMPLETO por temporada (no solo
el acumulado a hoy), lo que permite reconstruir el historial SIN
lookahead: para un partido de la temporada Y, se suman solo las
temporadas < Y (mismo criterio que el xERA de temporada anterior de la
Ronda 13 -- nunca se usa informacion de la temporada en curso o futura).

Solo 2023 (36,386 pares bateador-abridor unicos -- escalar a las 4
temporadas completas seria ~3-4x esa cantidad de llamadas). Piloto sobre
una MUESTRA CHICA de partidos de 2023 (no los 2,433 completos) para medir
si hay señal antes de invertir en la descarga completa.

Uso:
    python bvp_piloto.py [n_partidos]
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd
import mlb_lineup_data as mld

CACHE_CRUDO = Path(__file__).resolve().parent / "data" / "raw" / "bvp_piloto_crudo.json"

N_PARTIDOS_PILOTO = int(sys.argv[1]) if len(sys.argv) > 1 else 400
MIN_PA_HISTORIAL = 5  # minimo de enfrentamientos previos para confiar en el OPS
N_WORKERS = 12
SEASON = 2023


def _ops_previo(batter_id: int, pitcher_id: int) -> tuple[float, int] | None:
    """(ops, plateAppearances) sumando solo temporadas < SEASON, o None si no hay historial."""
    try:
        r = requests.get(f"https://statsapi.mlb.com/api/v1/people/{batter_id}/stats",
                          params={"stats": "vsPlayer", "opposingPlayerId": pitcher_id, "group": "hitting"},
                          timeout=15)
        r.raise_for_status()
        d = r.json()
    except Exception:
        return None
    tot_pa = tot_h = tot_bb = tot_hbp = tot_sf = tot_ab = tot_tb = 0
    for block in d.get("stats", []):
        if block["type"]["displayName"] != "vsPlayer":
            continue
        for s in block["splits"]:
            season = s.get("season")
            if season is None or int(season) >= SEASON:
                continue
            st = s["stat"]
            tot_pa += st.get("plateAppearances", 0) or 0
            tot_ab += st.get("atBats", 0) or 0
            tot_h += st.get("hits", 0) or 0
            tot_bb += st.get("baseOnBalls", 0) or 0
            tot_hbp += st.get("hitByPitch", 0) or 0
            tot_sf += st.get("sacFlies", 0) or 0
            tot_tb += st.get("totalBases", 0) or 0
    if tot_pa < MIN_PA_HISTORIAL:
        return None
    obp_denom = tot_ab + tot_bb + tot_hbp + tot_sf
    obp = (tot_h + tot_bb + tot_hbp) / obp_denom if obp_denom > 0 else 0.0
    slg = tot_tb / tot_ab if tot_ab > 0 else 0.0
    return obp + slg, tot_pa


def construir_muestra():
    lineups_2023 = mld.cargar_temporada(SEASON)
    boxes_2023 = {g["gamePk"]: g for g in mbd.cargar_temporada(SEASON)}
    rng = np.random.default_rng(24)
    idx = rng.choice(len(lineups_2023), size=min(N_PARTIDOS_PILOTO, len(lineups_2023)), replace=False)
    muestra = [lineups_2023[i] for i in idx]

    tareas = []  # (gamePk, lado, batter_id, pitcher_id)
    for l in muestra:
        box = boxes_2023.get(l["gamePk"])
        if not box:
            continue
        if box.get("away_starter_id"):
            for b in l["home_batters"]:
                tareas.append((l["gamePk"], "home", b, box["away_starter_id"], box))
        if box.get("home_starter_id"):
            for b in l["away_batters"]:
                tareas.append((l["gamePk"], "away", b, box["home_starter_id"], box))

    print(f"Partidos en la muestra: {len(muestra)} | pares a consultar: {len(tareas)}")
    if CACHE_CRUDO.exists():
        print("cache crudo encontrado, reuso sin volver a pedir la API.")
        crudo = json.loads(CACHE_CRUDO.read_text(encoding="utf-8"))
        resultados = {tuple(json.loads(k)): (tuple(v) if v is not None else None) for k, v in crudo.items()}
    else:
        resultados = {}
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futuros = {ex.submit(_ops_previo, b, p): (gp, lado, b, p, box) for gp, lado, b, p, box in tareas}
            for i, fut in enumerate(as_completed(futuros), 1):
                gp, lado, b, p, box = futuros[fut]
                resultados[(gp, lado, b)] = fut.result()
                if i % 500 == 0:
                    print(f"  {i}/{len(tareas)} pares consultados")
        CACHE_CRUDO.parent.mkdir(parents=True, exist_ok=True)
        CACHE_CRUDO.write_text(json.dumps({json.dumps(list(k)): v for k, v in resultados.items()}), encoding="utf-8")
        print("descarga del piloto lista y cacheada.")

    registros = []
    por_partido = {}
    for l in muestra:
        box = boxes_2023.get(l["gamePk"])
        if not box:
            continue
        por_partido[(l["gamePk"], "home")] = (l["home_batters"], box, box["home_score"], box["date"], box["home_code"])
        por_partido[(l["gamePk"], "away")] = (l["away_batters"], box, box["away_score"], box["date"], box["away_code"])

    for (gamePk, lado), (batters, box, runs, fecha, team) in por_partido.items():
        opss = []
        for b in batters:
            res = resultados.get((gamePk, lado, b))
            if res is not None:
                opss.append(res[0])
        if len(opss) >= 5:  # al menos 5 de los 9 titulares con historial suficiente
            registros.append({"team_ops_bvp": float(np.mean(opss)), "n_con_historial": len(opss),
                               "runs": runs, "date": fecha, "team": team, "gamePk": gamePk})
    return registros


def analizar(registros):
    n = len(registros)
    print(f"\nLados-partido evaluados (>=5 titulares con historial BvP >= {MIN_PA_HISTORIAL} PA): {n}")
    if n < 30:
        print("muestra muy chica para conclusiones, hace falta ampliar el piloto"); return
    ops = np.array([r["team_ops_bvp"] for r in registros])
    runs = np.array([r["runs"] for r in registros], dtype=float)
    r_corr = float(np.corrcoef(ops, runs)[0, 1])
    print(f"correlacion team_ops_bvp_previo vs carreras anotadas: r={r_corr:+.4f}")
    p33, p67 = np.percentile(ops, 33), np.percentile(ops, 67)
    bajo, alto = runs[ops <= p33], runs[ops >= p67]
    rng = np.random.default_rng(24)
    diffs = np.array([alto[rng.integers(0, len(alto), len(alto))].mean() - bajo[rng.integers(0, len(bajo), len(bajo))].mean()
                       for _ in range(5000)])
    print(f"tercil bajo OPS_bvp (<={p33:.3f}): n={len(bajo)} carreras_prom={bajo.mean():.3f}")
    print(f"tercil alto OPS_bvp (>={p67:.3f}): n={len(alto)} carreras_prom={alto.mean():.3f}")
    print(f"diferencia (alto-bajo): {diffs.mean():+.4f} [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]")


if __name__ == "__main__":
    t0 = time.time()
    registros = construir_muestra()
    print(f"tiempo de descarga: {time.time()-t0:.0f}s")
    analizar(registros)
