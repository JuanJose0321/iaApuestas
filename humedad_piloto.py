#!/usr/bin/env python3
"""
Ronda 21 (piloto): humedad real vs carreras totales. Hipotesis
sabermetrica: aire mas humedo es mas denso -> la pelota viaja MENOS lejos
(al reves que la temperatura, Ronda 18) -> se esperaria una correlacion
NEGATIVA entre humedad y carreras. Cruza `data/raw/mlb_humidity/`
(Ronda 21) con los boxscores (marcador real) y con `data/raw/mlb_weather/`
(Ronda 18, para excluir partidos indoor -- domo/techo cerrado no tiene
efecto de humedad real).

Uso:
    python humedad_piloto.py
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd
import mlb_humedad_data as mhd
import mlb_weather_data as mwd

INDOOR = {"Roof Closed", "Dome"}
RE_CLIMA = re.compile(r"(-?\d+)\s*degrees,\s*(.+?)\.?$")


def construir_registros():
    clima_por_gamepk = mwd.cargar_todas()
    humedad_por_venue = mhd.cargar()
    registros = []
    n_sin_venue = n_indoor = 0
    for g in mbd.cargar_todas():
        c = clima_por_gamepk.get(g["gamePk"])
        if c is None:
            continue
        m = RE_CLIMA.match(c["weather_raw"])
        if not m:
            continue
        condicion = m.group(2)
        if condicion in INDOOR:
            n_indoor += 1
            continue
        humedades = humedad_por_venue.get(c["venue_raw"])
        if humedades is None:
            n_sin_venue += 1
            continue
        fecha_iso = f"{g['date'][:4]}-{g['date'][4:6]}-{g['date'][6:8]}"
        h = humedades.get(fecha_iso)
        if h is None:
            continue
        registros.append({"humedad": h, "temp": int(m.group(1)),
                           "total_runs": g["home_score"] + g["away_score"]})
    print(f"outdoor sin venue mapeado: {n_sin_venue} | indoor (excluidos): {n_indoor}")
    return registros


def _bootstrap_diff(a, b, n_boot=5000, seed=211):
    rng = np.random.default_rng(seed)
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (a[rng.integers(0, len(a), len(a))].mean()
                    - b[rng.integers(0, len(b), len(b))].mean())
    return diffs


def analizar(registros):
    n = len(registros)
    print(f"Partidos outdoor con humedad cruzada: {n}")
    hum = np.array([r["humedad"] for r in registros], dtype=float)
    temp = np.array([r["temp"] for r in registros], dtype=float)
    runs = np.array([r["total_runs"] for r in registros], dtype=float)

    print(f"\n-- Humedad vs carreras totales (correlacion simple) --")
    r_simple = float(np.corrcoef(hum, runs)[0, 1])
    slope, intercept = np.polyfit(hum, runs, 1)
    print(f"  correlacion r={r_simple:+.4f}  pendiente={slope:+.5f} carreras/%humedad")

    print(f"\n-- Humedad vs carreras, CONTROLANDO temperatura (regresion multivariable) --")
    X = np.column_stack([np.ones(n), temp, hum])
    coef, *_ = np.linalg.lstsq(X, runs, rcond=None)
    print(f"  total_runs = {coef[0]:+.3f} {coef[1]:+.5f}*temp {coef[2]:+.5f}*humedad")
    print(f"  (la correlacion simple de arriba puede estar confundida porque dias calidos "
          f"suelen ser mas secos -- esta regresion aisla el efecto de humedad a temperatura fija)")

    p33, p67 = np.percentile(hum, 33), np.percentile(hum, 67)
    seco = runs[hum <= p33]
    humedo = runs[hum >= p67]
    diffs = _bootstrap_diff(humedo, seco)
    print(f"\n  tercil seco (<={p33:.0f}%): n={len(seco)} prom={seco.mean():.3f} | "
          f"tercil humedo (>={p67:.0f}%): n={len(humedo)} prom={humedo.mean():.3f}")
    print(f"  diferencia (humedo-seco): {diffs.mean():+.4f} [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]")


if __name__ == "__main__":
    registros = construir_registros()
    analizar(registros)
