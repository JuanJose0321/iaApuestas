#!/usr/bin/env python3
"""
Decide, con evidencia y no por asunción, si conviene filtrar los picks de
run line (blend 30% modelo Binomial Negativa / 70% mercado, ver
mlb_diagnostico_y_diseño.md Ronda 3) por probabilidad, por EV, o por
alguna combinación -- mismo tipo de auditoría que ya se hizo en tenis
(tennis_validacion_filtro_ev.md) y en fútbol (futbol_diagnostico_completo.md).

Usa el dataset completo 2014-2021 (n=15,693) -- el peso del blend (30/70)
queda FIJO, tal como se validó en la Ronda 3; acá no se vuelve a ajustar,
solo se audita qué criterio de selección separa mejor los picks que
terminan acertando de los que no.

Standalone, no toca produccion.

Uso:
    python backtest_mlb_criterio_runline.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm

PESO_MODELO = 0.30  # fijo, validado en la Ronda 3 -- NO se reajusta acá


def ganancia_unidad(odds: float) -> float:
    return (odds / 100.0) if odds > 0 else (100.0 / -odds)


def construir_picks() -> list[dict]:
    _, _, _, _, registros_rl_nb = bm.ejecutar()
    picks = []
    for r in registros_rl_nb:
        p_home = PESO_MODELO * r["p_modelo"] + (1 - PESO_MODELO) * r["p_mercado"]
        if p_home >= 0.5:
            lado, p_pick, odds_pick, acerto = "home", p_home, r["home_spread_odds"], r["y"] == 1
        else:
            lado, p_pick, odds_pick, acerto = "away", 1 - p_home, r["away_spread_odds"], r["y"] == 0
        ev = p_pick * ganancia_unidad(odds_pick) - (1 - p_pick)
        picks.append({"season": r["season"], "lado": lado, "p_pick": p_pick,
                       "odds_pick": odds_pick, "ev": ev, "acerto": acerto})
    return picks


def bucketizar_y_reportar(picks: list[dict], clave: str, n_buckets: int = 10) -> None:
    valores = np.array([p[clave] for p in picks])
    acierto = np.array([p["acerto"] for p in picks])
    orden = np.argsort(valores)
    valores, acierto = valores[orden], acierto[orden]
    n = len(picks)
    tam = n // n_buckets
    print(f"\n  Buckets por {clave} (deciles, ordenado de menor a mayor):")
    print(f"  {'bucket':>6} {'n':>6} {clave+'_min':>12} {clave+'_max':>12} {'accuracy_real':>14}")
    for i in range(n_buckets):
        ini = i * tam
        fin = (i + 1) * tam if i < n_buckets - 1 else n
        v_bucket = valores[ini:fin]
        a_bucket = acierto[ini:fin]
        print(f"  {i+1:6} {len(a_bucket):6} {v_bucket.min():12.4f} {v_bucket.max():12.4f} {a_bucket.mean()*100:13.2f}%")


def probar_umbrales(picks: list[dict], clave: str, umbrales: list[float]) -> None:
    print(f"\n  Umbral minimo de {clave} -> accuracy real y cobertura:")
    print(f"  {'umbral':>10} {'n':>7} {'%cobertura':>11} {'accuracy':>10}")
    n_total = len(picks)
    for u in umbrales:
        sub = [p for p in picks if p[clave] >= u]
        if not sub:
            print(f"  {u:10.3f} {'0':>7} {'0.0%':>11} {'--':>10}")
            continue
        acc = np.mean([p["acerto"] for p in sub])
        print(f"  {u:10.3f} {len(sub):7} {100*len(sub)/n_total:10.1f}% {acc*100:9.2f}%")


if __name__ == "__main__":
    picks = construir_picks()
    n = len(picks)
    acc_global = np.mean([p["acerto"] for p in picks])
    print(f"\nTotal picks (blend {int(PESO_MODELO*100)}/{int((1-PESO_MODELO)*100)}): {n}")
    print(f"Accuracy global (sin filtrar): {acc_global*100:.2f}%")

    print("\n" + "=" * 70)
    print("CRITERIO: PROBABILIDAD del pick")
    print("=" * 70)
    bucketizar_y_reportar(picks, "p_pick")
    probar_umbrales(picks, "p_pick", [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65])

    print("\n" + "=" * 70)
    print("CRITERIO: EV del pick")
    print("=" * 70)
    bucketizar_y_reportar(picks, "ev")
    probar_umbrales(picks, "ev", [-0.10, -0.05, 0.0, 0.02, 0.05, 0.08, 0.10, 0.15])

    # correlacion simple entre EV y probabilidad, y entre cada uno y el acierto real
    p_arr = np.array([p["p_pick"] for p in picks])
    ev_arr = np.array([p["ev"] for p in picks])
    acierto_arr = np.array([p["acerto"] for p in picks]).astype(float)
    print("\n" + "=" * 70)
    print("CORRELACIONES (point-biserial / Pearson simple)")
    print("=" * 70)
    print(f"  corr(p_pick, EV)          = {np.corrcoef(p_arr, ev_arr)[0,1]:+.3f}")
    print(f"  corr(p_pick, acierto real) = {np.corrcoef(p_arr, acierto_arr)[0,1]:+.3f}")
    print(f"  corr(EV, acierto real)     = {np.corrcoef(ev_arr, acierto_arr)[0,1]:+.3f}")
