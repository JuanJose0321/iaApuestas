#!/usr/bin/env python3
"""
Busca, en los tres mercados de MLB ya evaluados contra mercado real
(moneyline con abridor, run line, over/under -- todos sobre el dataset
verificado 2022-2025 de la Ronda 7/8), si existe un subgrupo de partidos
donde el MODELO tenga probabilidad alta (>= umbral, sin importar de qué
lado) y ahí sí le gane al mercado real en accuracy Y Brier -- aunque en
promedio (sin filtrar) pierda en los tres, como ya se documentó.

Misma disciplina que encontró el blend de run line en la Ronda 3 (y que
después lo tumbó la Ronda 7): el umbral se elige SOLO con datos de
calibración (temporadas 2022-2023) y se confirma con datos nunca vistos
durante la elección (temporadas 2024-2025). Un umbral que se ve bien en
calibración pero no se sostiene en test se descarta como ruido, no se
reporta como hallazgo -- y se marca explícitamente cuando la muestra en
un umbral alto es tan chica que cualquier conclusión ahí es poco
confiable, incluso si el intervalo de confianza no cruza cero.

Reusa los tres backtests ya construidos (Ronda 7/8) para obtener
(temporada, probabilidad del modelo, probabilidad del mercado, resultado
real) por partido -- no vuelve a levantar ni verificar los datos.

Standalone, no toca produccion.

Uso:
    python backtest_mlb_umbral_confianza.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb_moneyline_pitcher_confirmar as bml
import backtest_mlb_confirmar_reciente as bmr
import backtest_mlb_over_under_confirmar as bmo

TEMPORADAS_CALIBRACION = (2022, 2023)
TEMPORADAS_TEST = (2024, 2025)
GRID_UMBRALES = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
MIN_MUESTRA_CONFIABLE = 100  # por debajo de esto, se marca "no confiable" aunque el IC no cruce cero


def _acc_brier(p, y):
    p, y = np.array(p), np.array(y)
    acc = float(((p >= 0.5).astype(int) == y).mean())
    brier = float(((p - y) ** 2).mean())
    return acc, brier


def _bootstrap_ic(p_modelo, p_mercado, y, n_boot=5000, seed=23):
    rng = np.random.default_rng(seed)
    n = len(y)
    p_modelo, p_mercado, y = np.array(p_modelo), np.array(p_mercado), np.array(y)
    acc_mod = (p_modelo >= 0.5).astype(int) == y
    acc_mkt = (p_mercado >= 0.5).astype(int) == y
    brier_mod = (p_modelo - y) ** 2
    brier_mkt = (p_mercado - y) ** 2
    d_acc, d_brier = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_mod[idx].mean() - acc_mkt[idx].mean())
        d_brier.append(brier_mod[idx].mean() - brier_mkt[idx].mean())
    return np.array(d_acc), np.array(d_brier)


def analizar_mercado(nombre: str, registros: list[dict], clave_modelo: str):
    """Para cada umbral: filtra por confianza del modelo (>= umbral, sin
    importar el lado), reporta n / accuracy / brier de modelo y mercado
    en el subgrupo, y si el modelo le gana al mercado en las dos métricas
    con IC 95% que no cruza cero -- separado en calibración y test."""
    print(f"\n{'='*78}\n{nombre}\n{'='*78}")

    calib = [r for r in registros if r["season"] in TEMPORADAS_CALIBRACION]
    test = [r for r in registros if r["season"] in TEMPORADAS_TEST]
    print(f"Calibración (temporadas {TEMPORADAS_CALIBRACION}): n={len(calib)}   "
          f"Test (temporadas {TEMPORADAS_TEST}): n={len(test)}")

    def filtrar_por_confianza(regs, umbral):
        out = []
        for r in regs:
            p = r[clave_modelo]
            p_pick = max(p, 1 - p)
            if p_pick >= umbral:
                out.append(r)
        return out

    print(f"\n-- Calibración: barrido de umbrales --")
    print(f"{'umbral':>8} {'n':>6} {'acc_modelo':>11} {'acc_mercado':>12} {'brier_modelo':>13} {'brier_mercado':>14} {'gana_ambas':>11}")
    candidatos = []
    for u in GRID_UMBRALES:
        sub = filtrar_por_confianza(calib, u)
        n = len(sub)
        if n == 0:
            print(f"{u:8.2f} {0:6} {'--':>11} {'--':>12} {'--':>13} {'--':>14} {'--':>11}")
            continue
        p_mod = [r[clave_modelo] for r in sub]
        p_mkt = [r["p_mercado"] for r in sub]
        y = [r["y"] for r in sub]
        acc_m, brier_m = _acc_brier(p_mod, y)
        acc_k, brier_k = _acc_brier(p_mkt, y)
        gana = acc_m > acc_k and brier_m < brier_k
        print(f"{u:8.2f} {n:6} {acc_m*100:10.2f}% {acc_k*100:11.2f}% {brier_m:13.4f} {brier_k:14.4f} {'SI' if gana else 'no':>11}")
        if gana and n >= MIN_MUESTRA_CONFIABLE:
            candidatos.append(u)

    if not candidatos:
        print("\nNingún umbral gana ambas métricas en calibración con muestra >= "
              f"{MIN_MUESTRA_CONFIABLE} -- no hay nada para confirmar en test.")
        return None

    print(f"\nCandidatos de calibración (ganan ambas, n>={MIN_MUESTRA_CONFIABLE}): {candidatos}")
    print(f"\n-- Test out-of-sample (umbrales candidatos, peso/regla FIJA de calibración) --")
    algun_confirmado = False
    for u in candidatos:
        sub = filtrar_por_confianza(test, u)
        n = len(sub)
        if n == 0:
            print(f"  umbral={u:.2f}: sin partidos en test -- no se puede confirmar.")
            continue
        p_mod = [r[clave_modelo] for r in sub]
        p_mkt = [r["p_mercado"] for r in sub]
        y = [r["y"] for r in sub]
        acc_m, brier_m = _acc_brier(p_mod, y)
        acc_k, brier_k = _acc_brier(p_mkt, y)
        confiable = n >= MIN_MUESTRA_CONFIABLE
        if n >= 10:
            d_acc, d_brier = _bootstrap_ic(p_mod, p_mkt, y)
            ic_acc = (float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5)))
            ic_brier = (float(np.percentile(d_brier, 2.5)), float(np.percentile(d_brier, 97.5)))
            gana_ic = ic_acc[0] > 0 and ic_brier[1] < 0
        else:
            ic_acc = ic_brier = (float("nan"), float("nan"))
            gana_ic = False
        print(f"  umbral={u:.2f}  n={n} ({'MUESTRA CHICA, poco confiable' if not confiable else 'muestra razonable'})")
        print(f"    acc modelo={acc_m*100:.2f}% acc mercado={acc_k*100:.2f}%  "
              f"IC95 diff_acc=[{100*ic_acc[0]:+.2f},{100*ic_acc[1]:+.2f}]pp")
        print(f"    brier modelo={brier_m:.4f} brier mercado={brier_k:.4f}  "
              f"IC95 diff_brier=[{ic_brier[0]:+.4f},{ic_brier[1]:+.4f}]")
        print(f"    gana ambas con IC95 (sin cruzar cero): {gana_ic}  -- "
              f"{'CONFIABLE' if (gana_ic and confiable) else 'no se reporta como hallazgo' if gana_ic else 'no confirma'}")
        if gana_ic and confiable:
            algun_confirmado = True
            print(f"    >>> CANDIDATO SERIO CONFIRMADO: {nombre}, umbral>={u:.2f}")

    return algun_confirmado


if __name__ == "__main__":
    print("Cargando los tres backtests ya verificados (Ronda 7/8)...")

    regs_ml = bml.ejecutar()
    ml_confirmado = analizar_mercado(
        "MONEYLINE (equipo + abridor) -- probabilidad del pick vs. mercado real",
        regs_ml, "p_pitcher",
    )

    regs_rl = bmr.ejecutar()
    rl_confirmado = analizar_mercado(
        "RUN LINE (modelo puro Binomial Negativa, SIN blendear con mercado) -- probabilidad del pick vs. mercado real",
        regs_rl, "p_modelo",
    )

    regs_ou = bmo.ejecutar()
    ou_confirmado = analizar_mercado(
        "OVER/UNDER (Binomial Negativa) -- probabilidad del pick vs. mercado real",
        regs_ou, "p_nb",
    )

    print(f"\n{'='*78}\nRESUMEN FINAL\n{'='*78}")
    print(f"Moneyline (equipo+abridor): candidato confirmado = {ml_confirmado}")
    print(f"Run line (modelo puro):     candidato confirmado = {rl_confirmado}")
    print(f"Over/Under (Bin. Neg.):     candidato confirmado = {ou_confirmado}")
