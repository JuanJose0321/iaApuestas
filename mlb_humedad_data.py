#!/usr/bin/env python3
"""
Ronda 21: humedad real, variable nueva no contemplada en la Ronda 13
(clima real de la Ronda 18 solo traia temperatura y viento -- el boxscore
de la MLB Stats API no reporta humedad). Fuente: Open-Meteo Historical
Weather API (`archive-api.open-meteo.com`, gratis, sin API key, ya
identificada en la Ronda 13 como la fuente de pronostico para
produccion) -- confirmado con una llamada real: humedad relativa horaria
por coordenadas, `timezone=auto` devuelve el horario YA en hora local del
estadio (ej. Comerica Park -> America/Detroit), sin que haga falta
convertir manualmente zonas horarias.

Coordenadas de los 30 estadios de MLB + las variantes con nombre nuevo
que aparecieron en `data/raw/mlb_weather/` (Ronda 18) por remodelacion o
sede temporal (Daikin Park = Minute Maid Park renombrado, Rate Field =
Guaranteed Rate Field renombrado, Sutter Health Park = sede temporal de
Athletics en 2025, George M. Steinbrenner Field = sede temporal de Rays
en 2025 tras el daño de huracan a Tropicana Field). Los estadios con
domo fijo (Tropicana Field) no necesitan humedad -- el modelo de clima ya
les asigna factor=1.0 siempre. Sedes internacionales/exhibicion de un
puñado de partidos (Mexico City, Londres, Tokio, Seul, Little League
Classic) se dejan fuera -- n muy chico (2-4 partidos c/u) para justificar
mapear coordenadas.

Cache: data/raw/mlb_humidity/{venue_slug}.json --
{fecha "YYYY-MM-DD": humedad_relativa_promedio_14_a_21h_hora_local}
(promedio de humedad de la tarde/noche, ventana horaria donde caen casi
todos los partidos -- evita tener que precisar la hora exacta de primer
lanzamiento).

Uso:
    python mlb_humedad_data.py descargar
"""
import json
import re
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent
CACHE_DIR = REPO / "data" / "raw" / "mlb_humidity"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2022-01-01"
END_DATE = "2025-12-31"
HORA_INICIO, HORA_FIN = 14, 21  # ventana local que cubre la enorme mayoria de partidos (dia y noche)

# venue_raw (tal como aparece en data/raw/mlb_weather, con el punto final) -> (lat, lon)
ESTADIOS = {
    "Comerica Park.": (42.3390, -83.0485),
    "Fenway Park.": (42.3467, -71.0972),
    "Chase Field.": (33.4455, -112.0667),
    "Truist Park.": (33.8908, -84.4678),
    "Target Field.": (44.9817, -93.2776),
    "Oracle Park.": (37.7786, -122.3893),
    "Rogers Centre.": (43.6414, -79.3894),
    "Angel Stadium.": (33.8003, -117.8827),
    "Globe Life Field.": (32.7473, -97.0842),
    "PNC Park.": (40.4469, -80.0057),
    "American Family Field.": (43.0280, -87.9712),
    "loanDepot park.": (25.7781, -80.2196),
    "Progressive Field.": (41.4962, -81.6852),
    "T-Mobile Park.": (47.5914, -122.3325),
    "Nationals Park.": (38.8730, -77.0074),
    "Citizens Bank Park.": (39.9061, -75.1665),
    "Busch Stadium.": (38.6226, -90.1928),
    "Dodger Stadium.": (34.0739, -118.2400),
    "Coors Field.": (39.7559, -104.9942),
    "Great American Ball Park.": (39.0979, -84.5082),
    "Wrigley Field.": (41.9484, -87.6553),
    "Yankee Stadium.": (40.8296, -73.9262),
    "Kauffman Stadium.": (39.0517, -94.4803),
    "Oriole Park at Camden Yards.": (39.2838, -76.6217),
    "Petco Park.": (32.7073, -117.1566),
    "Citi Field.": (40.7571, -73.8458),
    "Guaranteed Rate Field.": (41.8299, -87.6338),
    "Rate Field.": (41.8299, -87.6338),
    "Minute Maid Park.": (29.7573, -95.3555),
    "Daikin Park.": (29.7573, -95.3555),
    "Oakland Coliseum.": (37.7516, -122.2005),
    "Sutter Health Park.": (38.5805, -121.5133),
    "George M. Steinbrenner Field.": (27.9795, -82.5343),
    # Tropicana Field: domo fijo, factor de clima siempre 1.0 -- no hace falta humedad.
}


def _slug(venue_raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", venue_raw.lower()).strip("_")


def descargar() -> None:
    for venue_raw, (lat, lon) in ESTADIOS.items():
        slug = _slug(venue_raw)
        cache_path = CACHE_DIR / f"{slug}.json"
        if cache_path.exists():
            print(f"  {venue_raw} ya cacheado, salto.")
            continue
        for intento in range(4):
            try:
                r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
                    "latitude": lat, "longitude": lon,
                    "start_date": START_DATE, "end_date": END_DATE,
                    "hourly": "relative_humidity_2m", "timezone": "auto",
                }, timeout=60)
                r.raise_for_status()
                d = r.json()
                break
            except requests.exceptions.RequestException as e:
                print(f"    aviso: fallo intento {intento + 1} para {venue_raw}: {e}")
                time.sleep(5 * (intento + 1))
        else:
            print(f"  {venue_raw}: se agotaron los reintentos, sigo con el resto.")
            continue
        time.sleep(1.5)
        horas = d["hourly"]["time"]
        humedad = d["hourly"]["relative_humidity_2m"]
        por_fecha = {}
        for t, h in zip(horas, humedad):
            fecha, hora = t.split("T")
            hh = int(hora[:2])
            if HORA_INICIO <= hh <= HORA_FIN and h is not None:
                por_fecha.setdefault(fecha, []).append(h)
        promedio_por_fecha = {f: sum(vs) / len(vs) for f, vs in por_fecha.items()}
        cache_path.write_text(json.dumps(promedio_por_fecha), encoding="utf-8")
        print(f"  {venue_raw}: {len(promedio_por_fecha)} fechas cacheadas.")
    print("listo.")


def cargar() -> dict:
    """{venue_raw -> {fecha "YYYY-MM-DD" -> humedad_promedio}}"""
    out = {}
    for venue_raw in ESTADIOS:
        p = CACHE_DIR / f"{_slug(venue_raw)}.json"
        if p.exists():
            out[venue_raw] = json.loads(p.read_text(encoding="utf-8"))
    return out


if __name__ == "__main__":
    descargar()
