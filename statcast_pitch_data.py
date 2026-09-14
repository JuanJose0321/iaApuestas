#!/usr/bin/env python3
"""
Descarga Statcast pitch-por-pitch (baseballsavant.mlb.com, gratis, sin API
key) para 2022-2025 y lo agrega DE INMEDIATO a nivel (fecha, gamePk,
pitcher_id) -- no se guarda el crudo (serian ~2GB), solo el agregado
(unas pocas decenas de miles de filas en total).

Por que dia por dia: el endpoint de busqueda corta en 25,000 filas por
consulta (confirmado con una prueba real: un mes completo de 2024 devolvio
exactamente 25,000 filas, truncado -- un solo dia devuelve ~4,400 filas,
sin truncar). Se pide un rango de fecha por dia para cada temporada,
usando las fechas reales de partidos de la MLB Stats API (mlb_bullpen_data)
para no perder tiempo pidiendo dias sin partidos.

Metrica clave: `delta_pitcher_run_exp` -- cuantas carreras esperadas ganó o
perdió el pitcher con ESE lanzamiento puntual (basado en la probabilidad de
anotar segun el estado del partido antes/despues de la jugada, no en el
resultado final del inning). Confirmado con una llamada real: home run
-> -1.305 (carreras esperadas en contra), strikeout -> +0.162 (a favor).
Sumado por partido y jugador da una medida de calidad ajustada por suerte,
mucho mas rica que carreras/entradas permitidas -- exactamente el tipo de
informacion "genuinamente nueva" que las Rondas 9/10 señalaron como lo que
faltaba.

Cache resumible: data/raw/statcast_pitcher_game/{season}.jsonl, una linea
por (gamePk, pitcher_id) ya agregado -- si se corta la descarga, la
proxima corrida no vuelve a pedir fechas ya procesadas
(data/raw/statcast_pitcher_game/{season}_fechas_hechas.txt).

Uso:
    python statcast_pitch_data.py descargar 2022
    python statcast_pitch_data.py descargar_todo
"""
import csv
import io
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd

REPO = Path(__file__).resolve().parent
OUT_DIR = REPO / "data" / "raw" / "statcast_pitcher_game"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEMPORADAS = (2022, 2023, 2024, 2025)
N_WORKERS = 4          # conservador -- endpoint no oficial, sin pegarle fuerte
PAUSA_ENTRE_TANDAS_S = 0.3
TIMEOUT_S = 60

URL_BASE = "https://baseballsavant.mlb.com/statcast_search/csv"


def _fechas_con_partidos(season: int) -> list[str]:
    """Fechas reales (YYYY-MM-DD) con al menos un partido de temporada
    regular, reusando el mismo calendario que ya descarga mlb_bullpen_data."""
    juegos = mbd._listar_gamepks_temporada(season)
    fechas = sorted({j["date"] for j in juegos})
    return fechas


def _descargar_dia(fecha: str) -> list[dict]:
    """Devuelve filas crudas (dict) de Statcast para esa fecha, o [] si
    falla / no hay datos."""
    params = {
        "all": "true", "hfGT": "R|", "player_type": "pitcher",
        "game_date_gt": fecha, "game_date_lt": fecha,
        "min_pitches": "0", "min_results": "0", "group_by": "name",
        "sort_col": "pitches", "player_event_sort": "api_p_release_speed",
        "sort_order": "desc", "min_pas": "0", "type": "details",
    }
    try:
        r = requests.get(URL_BASE, params=params, timeout=TIMEOUT_S)
        r.raise_for_status()
        texto = r.content.decode("utf-8-sig")
        if not texto.strip():
            return []
        return list(csv.DictReader(io.StringIO(texto)))
    except Exception as e:
        print(f"  aviso: fallo descarga {fecha}: {e}")
        return []


def _agregar_por_pitcher_juego(filas: list[dict]) -> dict:
    """{(gamePk, pitcher_id) -> {"n_pitches", "sum_run_exp", "date", "team"}}"""
    agg = defaultdict(lambda: {"n_pitches": 0, "sum_run_exp": 0.0})
    for f in filas:
        try:
            game_pk = int(f["game_pk"])
            pitcher_id = int(f["pitcher"])
        except (ValueError, KeyError, TypeError):
            continue
        clave = (game_pk, pitcher_id)
        agg[clave]["n_pitches"] += 1
        rv = f.get("delta_pitcher_run_exp")
        if rv:
            try:
                agg[clave]["sum_run_exp"] += float(rv)
            except ValueError:
                pass
        agg[clave]["date"] = f.get("game_date", "").replace("-", "")
        agg[clave]["fld_team"] = f.get("home_team") if f.get("inning_topbot") == "Top" else f.get("away_team")
    return agg


def _fechas_ya_hechas(season: int) -> set:
    p = OUT_DIR / f"{season}_fechas_hechas.txt"
    if not p.exists():
        return set()
    return set(p.read_text(encoding="utf-8").split())


def descargar_temporada(season: int) -> None:
    fechas = _fechas_con_partidos(season)
    ya_hechas = _fechas_ya_hechas(season)
    faltantes = [f for f in fechas if f not in ya_hechas]
    print(f"{season}: {len(fechas)} fechas con partidos, {len(ya_hechas)} ya procesadas, "
          f"{len(faltantes)} por descargar.")
    if not faltantes:
        return

    out_jsonl = OUT_DIR / f"{season}.jsonl"
    out_fechas = OUT_DIR / f"{season}_fechas_hechas.txt"
    n_ok = 0
    with open(out_jsonl, "a", encoding="utf-8") as f_out, open(out_fechas, "a", encoding="utf-8") as f_fechas:
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futuros = {ex.submit(_descargar_dia, fecha): fecha for fecha in faltantes}
            for i, fut in enumerate(as_completed(futuros), 1):
                fecha = futuros[fut]
                filas = fut.result()
                agg = _agregar_por_pitcher_juego(filas)
                for (game_pk, pitcher_id), d in agg.items():
                    import json
                    f_out.write(json.dumps({
                        "season": season, "date": d.get("date", fecha.replace("-", "")),
                        "game_pk": game_pk, "pitcher_id": pitcher_id,
                        "n_pitches": d["n_pitches"], "sum_run_exp": d["sum_run_exp"],
                    }) + "\n")
                f_fechas.write(fecha + "\n")
                n_ok += 1
                if i % 20 == 0:
                    f_out.flush(); f_fechas.flush()
                    print(f"  {season}: {i}/{len(faltantes)} fechas procesadas")
                time.sleep(PAUSA_ENTRE_TANDAS_S)
    print(f"{season}: listo -- {n_ok} fechas procesadas y agregadas.")


def cargar_temporada(season: int) -> list[dict]:
    import json
    p = OUT_DIR / f"{season}.jsonl"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cargar_todas() -> list[dict]:
    out = []
    for s in TEMPORADAS:
        out.extend(cargar_temporada(s))
    out.sort(key=lambda r: (r["date"], r["game_pk"]))
    return out


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else None
    if accion == "descargar" and len(sys.argv) > 2:
        descargar_temporada(int(sys.argv[2]))
    elif accion == "descargar_todo":
        for s in TEMPORADAS:
            descargar_temporada(s)
    else:
        print("Uso: python statcast_pitch_data.py descargar <season> | descargar_todo")
