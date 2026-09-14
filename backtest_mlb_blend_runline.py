#!/usr/bin/env python3
"""
Blend modelo (Binomial Negativa) x mercado para run line de MLB -- busca si
un punto intermedio entre la probabilidad del modelo y la probabilidad
implícita del mercado le gana al mercado real en accuracy Y Brier a la vez
(mismo criterio bidireccional de siempre).

Motivación: en mlb_diagnostico_y_diseño.md (Ronda 2) el run line con
Binomial Negativa le ganó al mercado en accuracy (+1.64pp, significativo)
pero perdió en Brier (calibración peor) -- no calificaba solo. La hipótesis
de este script es que el modelo puede tener señal real pero sobre-confiada
(probabilidades muy extremas), y que mezclarlo con el mercado (que está
bien calibrado por definición, viene de precios reales) puede quedarse con
la ventaja de accuracy sin pagar el costo de calibración.

Metodología -- CLAVE para evitar sobreajuste: elegir el peso de la mezcla
mirando los mismos datos que después se usan para "confirmar" el resultado
es hacer trampa (de 11-21 pesos probados, alguno va a ganar por puro
azar). Por eso este script separa el backtest en:
  - calibración (temporadas 2014-2017): se prueban varios pesos y se elige
    el mejor SOLO con estos datos.
  - test out-of-sample (temporadas 2018-2021): el peso queda FIJO (el
    elegido en calibración) y se mide accuracy/Brier ahí, con bootstrap
    para significancia. Este es el número que cuenta.
Se repitió con otros cortes de temporada (2015, 2016, 2018) como chequeo
de robustez -- ver mlb_diagnostico_y_diseño.md para el detalle completo.

No cruza con Retrosheet -- usa el mismo dataset de cuotas de
backtest_mlb.py, que ya es internamente consistente por partido (ver
docstring de ese archivo).

Uso:
    python backtest_mlb_blend_runline.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm

CORTE_CALIBRACION_TEST = 2017  # calibracion: temporadas <= este año; test: posteriores
PASO_GRID = 0.05


def calcular_registros_run_line_nb() -> list[dict]:
    """Repite el walk-forward de backtest_mlb.ejecutar() pero se queda solo
    con los registros de run line (Binomial Negativa), con season incluida."""
    _, _, _, _, registros_rl_nb = bm.ejecutar()
    return registros_rl_nb


def acc_brier(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    acc = float(((p >= 0.5).astype(int) == y).mean())
    brier = float(((p - y) ** 2).mean())
    return acc, brier


def elegir_mejor_peso(p_modelo, p_mkt, y, grid) -> float | None:
    """Elige, entre los pesos del grid, el que gana accuracy Y brier al
    mercado con el mejor score combinado -- SOLO se llama con datos de
    calibración."""
    acc_mkt, brier_mkt = acc_brier(p_mkt, y)
    mejor_w, mejor_score = None, -1e9
    for w in grid:
        p_blend = w * p_modelo + (1 - w) * p_mkt
        acc, brier = acc_brier(p_blend, y)
        gana = acc > acc_mkt and brier < brier_mkt
        # pondera mas la mejora de Brier (calibracion) que la de accuracy,
        # para no repetir el problema original (accuracy buena, brier mala)
        score = (acc - acc_mkt) - 3 * (brier - brier_mkt)
        if gana and score > mejor_score:
            mejor_score, mejor_w = score, w
    return mejor_w


def bootstrap_vs_mercado(p_blend, p_mkt, y, n_boot=5000, seed=7) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    acc_b = (p_blend >= 0.5).astype(int) == y
    acc_m = (p_mkt >= 0.5).astype(int) == y
    brier_b = (p_blend - y) ** 2
    brier_m = (p_mkt - y) ** 2
    d_acc, d_brier = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_b[idx].mean() - acc_m[idx].mean())
        d_brier.append(brier_b[idx].mean() - brier_m[idx].mean())
    d_acc, d_brier = np.array(d_acc), np.array(d_brier)
    return {
        "acc_ci": (float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5))),
        "brier_ci": (float(np.percentile(d_brier, 2.5)), float(np.percentile(d_brier, 97.5))),
    }


def ejecutar():
    regs = calcular_registros_run_line_nb()
    seasons = np.array([r["season"] for r in regs])
    p_modelo = np.array([r["p_modelo"] for r in regs])
    p_mkt = np.array([r["p_mercado"] for r in regs])
    y = np.array([r["y"] for r in regs])

    calib = seasons <= CORTE_CALIBRACION_TEST
    test = ~calib
    grid = np.round(np.arange(0.0, 1.001, PASO_GRID), 2)

    print(f"\nCalibracion (<= {CORTE_CALIBRACION_TEST}): n={calib.sum()}   "
          f"Test OOS (> {CORTE_CALIBRACION_TEST}): n={test.sum()}")

    w = elegir_mejor_peso(p_modelo[calib], p_mkt[calib], y[calib], grid)
    if w is None:
        print("\nNingun peso le gana al mercado en accuracy Y brier en calibracion -- "
              "no hay candidato para confirmar en test.")
        return None

    print(f"Peso elegido en calibracion (modelo/mercado): {w:.2f}/{1-w:.2f}")

    p_blend_test = w * p_modelo[test] + (1 - w) * p_mkt[test]
    acc_t, brier_t = acc_brier(p_blend_test, y[test])
    acc_mkt_t, brier_mkt_t = acc_brier(p_mkt[test], y[test])
    ci = bootstrap_vs_mercado(p_blend_test, p_mkt[test], y[test])

    print(f"\n-- Test out-of-sample (peso FIJO, elegido solo con calibracion) --")
    print(f"  Blend (w={w:.2f})  accuracy={acc_t*100:.2f}%  brier={brier_t:.4f}")
    print(f"  Mercado real        accuracy={acc_mkt_t*100:.2f}%  brier={brier_mkt_t:.4f}")
    print(f"  diff accuracy = {100*(acc_t-acc_mkt_t):+.2f}pp   95% CI [{100*ci['acc_ci'][0]:+.2f}, {100*ci['acc_ci'][1]:+.2f}]pp")
    print(f"  diff brier    = {brier_t-brier_mkt_t:+.4f}   95% CI [{ci['brier_ci'][0]:+.4f}, {ci['brier_ci'][1]:+.4f}]")
    gana = ci["acc_ci"][0] > 0 and ci["brier_ci"][1] < 0
    print(f"  >>> Gana accuracy Y brier al mercado, con 95% CI que no cruza cero en ninguna: {gana}")
    return w, gana


if __name__ == "__main__":
    ejecutar()
