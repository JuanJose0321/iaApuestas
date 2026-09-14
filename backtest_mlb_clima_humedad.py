#!/usr/bin/env python3
"""
Ronda 21 -- extiende el modelo de clima de la Ronda 18 (temperatura +
viento) sumando humedad real (Open-Meteo, `mlb_humedad_data.py`). El
piloto (`humedad_piloto.py`) encontro una señal mas fuerte que la de
temperatura sola: r=-0.092, y sobrevive controlando por temperatura
(regresion multivariable: -0.0186 carreras/%humedad a temperatura fija,
no es solo que los dias calidos sean mas secos). Contraste de terciles:
tercil humedo vs tercil seco, -0.82 carreras, IC[-1.07,-0.58] -- señal
mas limpia que la de temperatura en la Ronda 18.

Mismo diseño que `backtest_mlb_clima.py` (factor multiplicativo sobre
`lh`/`la`, igual tratamiento que ParkFactor), pero la regresion ahora
tiene 3 variables: `total_runs ~ a + b_temp*temp + b_viento*viento_signed
+ b_humedad*humedad`. Domo/techo cerrado sigue en factor=1.0 (no aplica
humedad real, aire acondicionado controla la cancha).

Mismo criterio de siempre: solo cuenta si le gana al mercado real en
accuracy Y Brier a la vez, con bootstrap. Standalone, no toca produccion.

Uso:
    python backtest_mlb_clima_humedad.py
"""
import re
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import mlb_bullpen_data as mbd
import mlb_humedad_data as mhd
import mlb_weather_data as mwd
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025
from backtest_mlb_moneyline_pitcher_confirmar import cargar_cuotas_moneyline_2022_2025
from backtest_mlb_over_under_confirmar import cargar_cuotas_totales_2022_2025

ROLLING_N = bm.ROLLING_N
MIN_ROLLING = bm.MIN_ROLLING_PARA_CONFIAR

RE_CLIMA = re.compile(r"(-?\d+)\s*degrees,\s*(.+?)\.?$")
RE_VIENTO = re.compile(r"(\d+)\s*mph,\s*(.+?)\.?$")
INDOOR = {"Roof Closed", "Dome"}
VIENTO_OUT = {"Out To CF", "Out To RF", "Out To LF"}
VIENTO_IN = {"In From LF", "In From RF", "In From CF"}


def _parsear_clima(weather_raw: str, wind_raw: str, venue_raw: str, fecha_iso: str,
                    humedad_por_venue: dict) -> dict | None:
    m = RE_CLIMA.match(weather_raw)
    if not m:
        return None
    temp, condicion = int(m.group(1)), m.group(2)
    indoor = condicion in INDOOR
    wm = RE_VIENTO.match(wind_raw)
    viento_mph, viento_dir = (int(wm.group(1)), wm.group(2)) if wm else (0, "")
    if viento_dir in VIENTO_OUT:
        viento_signed = float(viento_mph)
    elif viento_dir in VIENTO_IN:
        viento_signed = -float(viento_mph)
    else:
        viento_signed = 0.0
    humedad = None
    if not indoor:
        humedad = humedad_por_venue.get(venue_raw, {}).get(fecha_iso)
    return {"indoor": indoor, "temp": float(temp), "viento_signed": viento_signed, "humedad": humedad}


def _indexar_clima_por_box() -> dict:
    clima_por_gamepk = mwd.cargar_todas()
    humedad_por_venue = mhd.cargar()
    out = {}
    for g in mbd.cargar_todas():
        c = clima_por_gamepk.get(g["gamePk"])
        if c is None:
            continue
        fecha_iso = f"{g['date'][:4]}-{g['date'][4:6]}-{g['date'][6:8]}"
        p = _parsear_clima(c["weather_raw"], c["wind_raw"], c["venue_raw"], fecha_iso, humedad_por_venue)
        if p is not None:
            out[(g["date"], g["home_code"], g["away_code"])] = p
    return out


def _calibrar_regresion(clima_idx: dict, partidos: list[dict]) -> tuple[float, float, float, float, float]:
    """total_runs ~ a + b_temp*temp + b_viento*viento_signed + b_humedad*humedad,
    solo outdoor con humedad conocida. Devuelve (a, b_temp, b_viento, b_humedad, liga_avg_total)."""
    X, y = [], []
    for g in partidos:
        c = clima_idx.get((str(g["date"]), g["home"], g["away"]))
        if c is None or c["indoor"] or c["humedad"] is None:
            continue
        X.append([1.0, c["temp"], c["viento_signed"], c["humedad"]])
        y.append(g["home_runs"] + g["away_runs"])
    X, y = np.array(X), np.array(y, dtype=float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b_temp, b_viento, b_humedad = coef
    liga_avg_total = float(y.mean())
    print(f"Regresion clima+humedad: total_runs = {a:+.3f} {b_temp:+.5f}*temp {b_viento:+.5f}*viento_signed "
          f"{b_humedad:+.5f}*humedad (n={len(y)}, liga_avg_total={liga_avg_total:.3f})")
    return float(a), float(b_temp), float(b_viento), float(b_humedad), liga_avg_total


def _factor_clima(c: dict | None, coefs: tuple[float, float, float, float, float]) -> float:
    a, b_temp, b_viento, b_humedad, liga_avg_total = coefs
    if c is None or c["indoor"] or c["humedad"] is None:
        return 1.0
    pred = a + b_temp * c["temp"] + b_viento * c["viento_signed"] + b_humedad * c["humedad"]
    return max(0.5, pred) / liga_avg_total


def ejecutar():
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_2022_2025 = cargar_partidos_2022_2025()
    cuotas_ml = cargar_cuotas_moneyline_2022_2025()
    cuotas_tot = cargar_cuotas_totales_2022_2025()
    clima_idx = _indexar_clima_por_box()
    coefs = _calibrar_regresion(clima_idx, partidos_2022_2025)

    anotadas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    dispersion = bm.DispersionCarreras()

    for g in partidos_2011_2021:
        home = NICK_A_CODIGO_RETROSHEET.get(g["home"], g["home"])
        away = NICK_A_CODIGO_RETROSHEET.get(g["away"], g["away"])
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

    registros = []
    n_sin_clima = n_sin_humedad = 0
    for g in partidos_2022_2025:
        home, away = g["home"], g["away"]
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 4.3
        ok_base = (len(anotadas[home]) >= MIN_ROLLING and len(permitidas[home]) >= MIN_ROLLING
                   and len(anotadas[away]) >= MIN_ROLLING and len(permitidas[away]) >= MIN_ROLLING)
        c = clima_idx.get((str(g["date"]), home, away))
        if c is None:
            n_sin_clima += 1
        elif not c["indoor"] and c["humedad"] is None:
            n_sin_humedad += 1

        if ok_base and c is not None:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home_base = np.mean(permitidas[home]) / liga_avg
            defensa_away_base = np.mean(permitidas[away]) / liga_avg
            r_nb = dispersion.r_actual()
            fc = _factor_clima(c, coefs)

            lh_base = max(0.5, liga_avg * ataque_home * defensa_away_base)
            la_base = max(0.5, liga_avg * ataque_away * defensa_home_base)
            lh_clima = max(0.5, lh_base * fc)
            la_clima = max(0.5, la_base * fc)

            m_base = bm.generar_matriz_nb_carreras(lh_base, la_base, r_nb)
            m_clima = bm.generar_matriz_nb_carreras(lh_clima, la_clima, r_nb)

            registro = {
                "season": g["season"], "home": home, "away": away,
                "home_runs": g["home_runs"], "away_runs": g["away_runs"], "home_spread": g["home_spread"],
                "p_rl_mkt": bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])[0],
            }
            for tag, m in (("base", m_base), ("clima", m_clima)):
                registro[f"p_rl_{tag}"] = bm.prob_home_cubre_runline(m, g["home_spread"])
                registro[f"p_ml_{tag}"] = bm.prob_home_cubre_runline(m, 0.0)

            cuota_ml = cuotas_ml.get((str(g["date"]), home, away))
            if cuota_ml is not None and cuota_ml["home_score"] == g["home_runs"] and cuota_ml["away_score"] == g["away_runs"]:
                registro["p_ml_mkt"] = bm.mercado_2vias(cuota_ml["home_odds"], cuota_ml["away_odds"])[0]

            cuota_tot = cuotas_tot.get((str(g["date"]), home, away))
            if cuota_tot is not None and (g["home_runs"] + g["away_runs"]) != cuota_tot["total"]:
                for tag, m in (("base", m_base), ("clima", m_clima)):
                    registro[f"p_tot_{tag}"] = bm.prob_over(m, cuota_tot["total"])
                registro["p_tot_mkt"] = bm.mercado_2vias(cuota_tot["over_odds"], cuota_tot["under_odds"])[0]
                registro["total_line"] = cuota_tot["total"]

            registros.append(registro)

        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_liga += g["home_runs"] + g["away_runs"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

    print(f"2022-2025 evaluados con ajuste de clima+humedad: {len(registros)}  "
          f"(sin clima cruzado: {n_sin_clima}, outdoor sin humedad: {n_sin_humedad})")
    return registros


def _acc_brier(p, y):
    p, y = np.array(p, dtype=float), np.array(y, dtype=float)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap(p_v, p_ref, y, n_boot=5000, seed=212):
    rng = np.random.default_rng(seed)
    n = len(y)
    p_v, p_ref, y = np.array(p_v), np.array(p_ref), np.array(y)
    acc_v, acc_r = (p_v >= 0.5).astype(int) == y, (p_ref >= 0.5).astype(int) == y
    br_v, br_r = (p_v - y) ** 2, (p_ref - y) ** 2
    d_acc, d_brier = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_v[idx].mean() - acc_r[idx].mean())
        d_brier.append(br_v[idx].mean() - br_r[idx].mean())
    return np.array(d_acc), np.array(d_brier)


def _reportar(nombre_mercado, registros, prefijo, clave_mkt, margen_fn):
    filtrados = [r for r in registros if f"{prefijo}_clima" in r and clave_mkt in r]
    n = len(filtrados)
    print(f"\n{'=' * 78}\n{nombre_mercado} -- n={n}\n{'=' * 78}")
    if n < 30:
        print("  muestra muy chica"); return
    y = [margen_fn(r) for r in filtrados]
    resultados = {}
    for clave, nombre in [("base", "Solo equipo (baseline)"), ("clima", "+ clima+humedad real")]:
        acc, br = _acc_brier([r[f"{prefijo}_{clave}"] for r in filtrados], y)
        resultados[clave] = (acc, br)
        print(f"  {nombre:35} accuracy={acc*100:6.2f}%  brier={br:.4f}")
    acc_mkt, br_mkt = _acc_brier([r[clave_mkt] for r in filtrados], y)
    print(f"  {'Mercado real (vig-removed)':35} accuracy={acc_mkt*100:6.2f}%  brier={br_mkt:.4f}")
    for clave, nombre in [("base", "Baseline"), ("clima", "+Clima+Humedad")]:
        d_acc, d_brier = _bootstrap([r[f"{prefijo}_{clave}"] for r in filtrados], [r[clave_mkt] for r in filtrados], y)
        acc_diff = (resultados[clave][0] - acc_mkt) * 100
        brier_diff = resultados[clave][1] - br_mkt
        gana = np.percentile(d_acc, 2.5) > 0 and np.percentile(d_brier, 97.5) < 0
        print(f"    {nombre} vs mercado: acc {acc_diff:+.2f}pp brier {brier_diff:+.4f} gana_ambas={gana}")
    d_acc_b, d_brier_b = _bootstrap([r[f"{prefijo}_clima"] for r in filtrados], [r[f"{prefijo}_base"] for r in filtrados], y)
    acc_diff_b = (resultados["clima"][0] - resultados["base"][0]) * 100
    brier_diff_b = resultados["clima"][1] - resultados["base"][1]
    gana_b = np.percentile(d_acc_b, 2.5) > 0 and np.percentile(d_brier_b, 97.5) < 0
    print(f"    +Clima+Humedad vs baseline: acc {acc_diff_b:+.2f}pp [{100*np.percentile(d_acc_b,2.5):+.2f},{100*np.percentile(d_acc_b,97.5):+.2f}]  "
          f"brier {brier_diff_b:+.4f} [{np.percentile(d_brier_b,2.5):+.4f},{np.percentile(d_brier_b,97.5):+.4f}]  gana_ambas={gana_b}")


if __name__ == "__main__":
    registros = ejecutar()
    _reportar("RUN LINE", registros, "p_rl", "p_rl_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] - r["away_runs"]) > -r["home_spread"] else 0)
    _reportar("MONEYLINE", registros, "p_ml", "p_ml_mkt",
              margen_fn=lambda r: 1 if r["home_runs"] > r["away_runs"] else 0)
    _reportar("TOTALES (over)", registros, "p_tot", "p_tot_mkt",
              margen_fn=lambda r: 1 if (r["home_runs"] + r["away_runs"]) > r["total_line"] else 0)
