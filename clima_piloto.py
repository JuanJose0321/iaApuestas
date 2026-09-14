#!/usr/bin/env python3
"""
Ronda 18 (piloto barato antes de integrar al modelo): clima real vs
carreras totales del partido. Usa el clima real post-partido (no
pronostico -- eso se resuelve despues si esto muestra señal, con
Open-Meteo para produccion) cruzado por gamePk con los boxscores ya
descargados (que ya traen home_score/away_score).

Hipotesis sabermetrica estandar: temperatura alta -> la pelota viaja mas
lejos -> mas carreras. Viento "Out" (saliendo del estadio) -> mas
carreras; viento "In" (entrando) -> menos. Estadios con techo cerrado o
domo fijo no deberian mostrar ningun efecto de temperatura/viento porque
las condiciones son artificiales y estables.

Uso:
    python clima_piloto.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd
import mlb_weather_data as mwd

RE_CLIMA = re.compile(r"(-?\d+)\s*degrees,\s*(.+?)\.?$")
RE_VIENTO = re.compile(r"(\d+)\s*mph,\s*(.+?)\.?$")
INDOOR = {"Roof Closed", "Dome"}
VIENTO_OUT = {"Out To CF", "Out To RF", "Out To LF"}
VIENTO_IN = {"In From LF", "In From RF", "In From CF"}


def parsear(weather_raw: str, wind_raw: str) -> dict | None:
    m = RE_CLIMA.match(weather_raw)
    if not m:
        return None
    temp, condicion = int(m.group(1)), m.group(2)
    indoor = condicion in INDOOR
    wm = RE_VIENTO.match(wind_raw)
    viento_mph, viento_dir = (int(wm.group(1)), wm.group(2)) if wm else (0, wind_raw)
    return {"temp": temp, "condicion": condicion, "indoor": indoor,
            "viento_mph": viento_mph, "viento_dir": viento_dir}


def construir_registros() -> list[dict]:
    clima_por_gamepk = mwd.cargar_todas()
    registros = []
    for g in mbd.cargar_todas():
        c = clima_por_gamepk.get(g["gamePk"])
        if c is None:
            continue
        p = parsear(c["weather_raw"], c["wind_raw"])
        if p is None:
            continue
        p["total_runs"] = g["home_score"] + g["away_score"]
        registros.append(p)
    return registros


def _bootstrap_diff(a, b, n_boot=5000, seed=181):
    rng = np.random.default_rng(seed)
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (a[rng.integers(0, len(a), len(a))].mean()
                    - b[rng.integers(0, len(b), len(b))].mean())
    return diffs


def analizar(registros: list[dict]) -> None:
    n = len(registros)
    print(f"Partidos con clima parseado: {n}")
    outdoor = [r for r in registros if not r["indoor"]]
    indoor = [r for r in registros if r["indoor"]]
    print(f"  outdoor: {len(outdoor)} | indoor (domo/techo cerrado): {len(indoor)}")

    print("\n-- Indoor vs outdoor (carreras totales) --")
    diffs = _bootstrap_diff([r["total_runs"] for r in outdoor], [r["total_runs"] for r in indoor])
    print(f"  outdoor prom={np.mean([r['total_runs'] for r in outdoor]):.3f}  "
          f"indoor prom={np.mean([r['total_runs'] for r in indoor]):.3f}")
    print(f"  diferencia (outdoor-indoor): {diffs.mean():+.4f} [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}]")

    print("\n-- Temperatura vs carreras totales (solo outdoor) --")
    temp = np.array([r["temp"] for r in outdoor], dtype=float)
    runs = np.array([r["total_runs"] for r in outdoor], dtype=float)
    r_corr = float(np.corrcoef(temp, runs)[0, 1])
    slope, intercept = np.polyfit(temp, runs, 1)
    print(f"  correlacion r={r_corr:+.4f}  pendiente={slope:+.5f} carreras/grado F  (intercepto {intercept:.3f})")
    p33, p67 = np.percentile(temp, 33), np.percentile(temp, 67)
    frio = runs[temp <= p33]
    calor = runs[temp >= p67]
    diffs_t = _bootstrap_diff(calor, frio)
    print(f"  tercil frio (<={p33:.0f}F): n={len(frio)} prom={frio.mean():.3f} | "
          f"tercil calor (>={p67:.0f}F): n={len(calor)} prom={calor.mean():.3f}")
    print(f"  diferencia (calor-frio): {diffs_t.mean():+.4f} [{np.percentile(diffs_t,2.5):+.4f}, {np.percentile(diffs_t,97.5):+.4f}]")

    print("\n-- Viento vs carreras totales (solo outdoor, con direccion clara) --")
    out_wind = [r for r in outdoor if r["viento_dir"] in VIENTO_OUT]
    in_wind = [r for r in outdoor if r["viento_dir"] in VIENTO_IN]
    calmo = [r for r in outdoor if r["viento_dir"] in ("Calm", "None")]
    print(f"  viento saliendo: n={len(out_wind)} prom={np.mean([r['total_runs'] for r in out_wind]):.3f}")
    print(f"  viento entrando: n={len(in_wind)} prom={np.mean([r['total_runs'] for r in in_wind]):.3f}")
    print(f"  calmo/sin viento: n={len(calmo)} prom={np.mean([r['total_runs'] for r in calmo]):.3f}")
    diffs_v = _bootstrap_diff([r["total_runs"] for r in out_wind], [r["total_runs"] for r in in_wind])
    print(f"  diferencia (saliendo-entrando): {diffs_v.mean():+.4f} [{np.percentile(diffs_v,2.5):+.4f}, {np.percentile(diffs_v,97.5):+.4f}]")

    print("\n-- Viento fuerte saliendo (>=10mph) vs fuerte entrando (>=10mph) --")
    out_fuerte = [r["total_runs"] for r in out_wind if r["viento_mph"] >= 10]
    in_fuerte = [r["total_runs"] for r in in_wind if r["viento_mph"] >= 10]
    print(f"  saliendo fuerte: n={len(out_fuerte)} prom={np.mean(out_fuerte):.3f}")
    print(f"  entrando fuerte: n={len(in_fuerte)} prom={np.mean(in_fuerte):.3f}")
    diffs_vf = _bootstrap_diff(out_fuerte, in_fuerte)
    print(f"  diferencia: {diffs_vf.mean():+.4f} [{np.percentile(diffs_vf,2.5):+.4f}, {np.percentile(diffs_vf,97.5):+.4f}]")


if __name__ == "__main__":
    registros = construir_registros()
    analizar(registros)
