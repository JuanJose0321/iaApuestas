#!/usr/bin/env python3
"""
Backtesting walk-forward del motor de fútbol (BettingEngine) contra el
histórico real de partidos, con cuotas reales de casa de apuestas (B365).

A diferencia de tenis, acá no hace falta simular ninguna cuota: las 5 ligas
domésticas descargadas por src/providers/loader.py traen B365H/B365D/B365A
completas para prácticamente el 100% de los partidos.

"Walk-forward" en este backtest = reentrenar el modelo XGBoost calibrado
(mismo pipeline que src/core/model.py: K-fold OOF + calibración isotónica)
en cada frontera de temporada, usando SOLO temporadas estrictamente
anteriores a la que se evalúa. Las rolling stats de forma (Home_Form_5,
etc., ver src/core/features.py) ya vienen shifteadas por partido dentro de
cargar_todo()/calculate_rolling_stats(), así que son leak-free por
construcción; lo único que un split ingenuo podría filtrar es el modelo
ML entrenado con partidos futuros, y eso es lo que este script evita.

La temporada 2122 (la primera) no tiene nada anterior para entrenar: se
evalúa solo con el componente Poisson (derivado de las cuotas, sin
entrenamiento) y con el propio mercado — no lleva ensemble ML.

Uso:
    python backtest_football.py
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import MIN_EV
from src.providers.loader import cargar_todo
from src.core.features import calculate_rolling_stats
from src.core.model import FEATURES, MAPPING, INV_MAPPING, N_CLASES, _entrenar_booster, _kfold_indices
from src.core.calibration import CalibratedBooster, IsotonicCalibrator
from src.core.probability import (
    eliminar_vig, estimar_lambdas_desde_cuotas, generar_matriz_poisson,
    derivar_mercados, calcular_ev,
)

CUOTA_MIN_DIRECTA = 1.70   # mismo rango que BettingEngine.pick_multileg (directa)
CUOTA_MAX_DIRECTA = 2.50


# ── Métricas ────────────────────────────────────────────────────────────

def brier_multiclase(probs: np.ndarray, y: np.ndarray) -> float:
    """Brier multiclase estándar: mean(sum_k (p_k - y_k)^2)."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def accuracy(probs: np.ndarray, y: np.ndarray) -> float:
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == y))


def log_loss(probs: np.ndarray, y: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


# ── Poisson / mercado a partir de las cuotas (sin entrenamiento, leak-free) ──

def poisson_1x2(cuota_h: float, cuota_d: float, cuota_a: float,
                promedio_goles: float = 2.7) -> np.ndarray:
    sin_vig = eliminar_vig({"1": cuota_h, "X": cuota_d, "2": cuota_a})
    lh, la = estimar_lambdas_desde_cuotas(sin_vig["1"], sin_vig["2"], promedio_goles)
    matriz = generar_matriz_poisson(lh, la, max_goles=8)
    m = derivar_mercados(matriz)
    return np.array([m["1X2"]["1"], m["1X2"]["X"], m["1X2"]["2"]])


def mercado_implicito(cuota_h: float, cuota_d: float, cuota_a: float) -> np.ndarray:
    sin_vig = eliminar_vig({"1": cuota_h, "X": cuota_d, "2": cuota_a})
    return np.array([sin_vig["1"], sin_vig["X"], sin_vig["2"]])


# ── Entrenamiento walk-forward por frontera de temporada ─────────────────

def entrenar_calibrado(train: pl.DataFrame) -> CalibratedBooster:
    """Mismo pipeline que src.core.model.entrenar(): K-fold OOF (k=3) +
    calibración isotónica por clase + booster final sobre todo `train`."""
    X = train.select(FEATURES).to_numpy()
    y = train["y"].to_numpy().astype(int)

    oof_probs = np.zeros((len(X), N_CLASES))
    for tr_idx, val_idx in _kfold_indices(len(X), k=3):
        booster_fold = _entrenar_booster(X[tr_idx], y[tr_idx])
        oof_probs[val_idx] = booster_fold.predict(xgb.DMatrix(X[val_idx]))

    calibradores = []
    for c in range(N_CLASES):
        y_bin = (y == c).astype(float)
        calibradores.append(IsotonicCalibrator().fit(oof_probs[:, c], y_bin))

    booster_final = _entrenar_booster(X, y)
    return CalibratedBooster(booster=booster_final, calibradores=calibradores)


def preparar() -> pl.DataFrame:
    df = cargar_todo()
    df = calculate_rolling_stats(df, window=5)
    y = (
        pl.when(pl.col("FTR") == "H").then(0)
        .when(pl.col("FTR") == "D").then(1)
        .when(pl.col("FTR") == "A").then(2)
        .otherwise(None)
        .alias("y")
    )
    df = df.with_columns(y)
    df = df.drop_nulls(subset=FEATURES + ["y"])
    return df.sort("Date")


def ejecutar_backtest():
    df = preparar()
    temporadas = sorted(df["Temporada"].unique().to_list())
    print(f"Partidos con features completas (post rolling-stats): {len(df)}")
    print(f"Temporadas: {temporadas}\n")

    registros = []  # una entrada por partido evaluado

    for i, temp_test in enumerate(temporadas):
        anteriores = temporadas[:i]
        test = df.filter(pl.col("Temporada") == temp_test)
        if test.is_empty():
            continue

        if anteriores:
            train = df.filter(pl.col("Temporada").is_in(anteriores))
            print(f"Temporada {temp_test}: entrenando con {len(train)} partidos "
                  f"({anteriores[0]}..{anteriores[-1]}) -> evaluando {len(test)} partidos")
            modelo = entrenar_calibrado(train)
            X_test = test.select(FEATURES).to_numpy()
            ml_probs = modelo.predict(xgb.DMatrix(X_test))
            tiene_ml = True
        else:
            print(f"Temporada {temp_test}: SIN temporadas previas -> solo Poisson/mercado "
                  f"(sin ensemble ML), {len(test)} partidos")
            ml_probs = None
            tiene_ml = False

        for row_i, row in enumerate(test.iter_rows(named=True)):
            ch, cd, ca = row["B365H"], row["B365D"], row["B365A"]
            p_poisson = poisson_1x2(ch, cd, ca)
            p_mercado = mercado_implicito(ch, cd, ca)
            if tiene_ml:
                p_ml = ml_probs[row_i]
                p_final = 0.6 * p_ml + 0.4 * p_poisson
            else:
                p_ml = None
                p_final = p_poisson

            registros.append({
                "temporada": temp_test, "liga": row["Liga"], "date": str(row["Date"]),
                "y": row["y"], "tiene_ml": tiene_ml,
                "p_final": p_final, "p_poisson": p_poisson, "p_mercado": p_mercado,
                "cuotas": {"1": ch, "X": cd, "2": ca},
            })

    return registros


def _tabla_metricas(registros, filtro=lambda r: True, campo="p_final"):
    filtrados = [r for r in registros if filtro(r)]
    if not filtrados:
        return None
    probs = np.array([r[campo] for r in filtrados])
    y = np.array([r["y"] for r in filtrados])
    return {
        "n": len(filtrados),
        "accuracy": accuracy(probs, y),
        "brier": brier_multiclase(probs, y),
        "log_loss": log_loss(probs, y),
    }


def _favorito_accuracy(registros, filtro=lambda r: True):
    filtrados = [r for r in registros if filtro(r)]
    if not filtrados:
        return None
    aciertos = sum(1 for r in filtrados if np.argmax(r["p_mercado"]) == r["y"])
    return {"n": len(filtrados), "accuracy": aciertos / len(filtrados)}


def reporte_modelo_vs_mercado(registros):
    print("\n" + "=" * 78)
    print("MODELO (ensemble producción) vs MERCADO vs FAVORITO — por temporada")
    print("=" * 78)
    header = f"{'Temporada':10} {'n':>6} {'Acc modelo':>11} {'Brier mod':>10} " \
             f"{'Acc mkt':>8} {'Brier mkt':>10} {'Acc fav':>8}"
    print(header)
    temporadas = sorted(set(r["temporada"] for r in registros))
    for t in temporadas:
        f = lambda r, t=t: r["temporada"] == t
        m_final = _tabla_metricas(registros, f, "p_final")
        m_mkt = _tabla_metricas(registros, f, "p_mercado")
        m_fav = _favorito_accuracy(registros, f)
        con_ml = any(r["tiene_ml"] for r in registros if f(r))
        tag = "" if con_ml else " (sin ML)"
        print(f"{t+tag:16} {m_final['n']:>6} {m_final['accuracy']*100:>10.2f}% "
              f"{m_final['brier']:>10.4f} {m_mkt['accuracy']*100:>7.2f}% "
              f"{m_mkt['brier']:>10.4f} {m_fav['accuracy']*100:>7.2f}%")

    print("\n--- Solo temporadas con ensemble ML real (walk-forward, excluye 2122) ---")
    f_con_ml = lambda r: r["tiene_ml"]
    for campo, nombre in (("p_final", "Modelo (ensemble)"), ("p_poisson", "Solo Poisson (de cuotas)"),
                          ("p_mercado", "Mercado (vig-removed)")):
        m = _tabla_metricas(registros, f_con_ml, campo)
        print(f"  {nombre:28} n={m['n']:5}  Acc={m['accuracy']*100:6.2f}%  "
              f"Brier={m['brier']:.4f}  LogLoss={m['log_loss']:.4f}")
    m_fav = _favorito_accuracy(registros, f_con_ml)
    print(f"  {'Favorito (cuota más baja)':28} n={m_fav['n']:5}  Acc={m_fav['accuracy']*100:6.2f}%")

    print("\n--- Desglose por liga (solo temporadas con ML, walk-forward) ---")
    ligas = sorted(set(r["liga"] for r in registros))
    for liga in ligas:
        f = lambda r, liga=liga: r["tiene_ml"] and r["liga"] == liga
        m_final = _tabla_metricas(registros, f, "p_final")
        m_mkt = _tabla_metricas(registros, f, "p_mercado")
        if m_final is None:
            continue
        print(f"  {liga:6} n={m_final['n']:5}  Acc modelo={m_final['accuracy']*100:6.2f}%  "
              f"Brier modelo={m_final['brier']:.4f}   |  Acc mercado={m_mkt['accuracy']*100:6.2f}%  "
              f"Brier mercado={m_mkt['brier']:.4f}")


def _candidatos_1x2(registros):
    """Un candidato por cada selección (1/X/2) de cada partido con ensemble ML
    walk-forward real y cuota en el rango que usa pick_multileg (directa)."""
    candidatos = []
    for r in registros:
        if not r["tiene_ml"]:
            continue
        for idx, sel in enumerate(("1", "X", "2")):
            cuota = r["cuotas"][sel]
            if not (CUOTA_MIN_DIRECTA <= cuota <= CUOTA_MAX_DIRECTA):
                continue
            p = r["p_final"][idx]
            ev = calcular_ev(p, cuota)
            gano = (idx == r["y"])
            candidatos.append({"p": p, "cuota": cuota, "ev": ev, "gano": gano,
                               "liga": r["liga"], "temporada": r["temporada"]})
    return candidatos


def _resumen_regla(candidatos, filtro):
    seleccionados = [c for c in candidatos if filtro(c)]
    n = len(seleccionados)
    if n == 0:
        return {"n": 0, "accuracy": None, "roi_pct": None}
    aciertos = sum(1 for c in seleccionados if c["gano"])
    ganancia = sum((c["cuota"] - 1) if c["gano"] else -1 for c in seleccionados)
    return {
        "n": n,
        "accuracy": 100 * aciertos / n,
        "roi_pct": 100 * ganancia / n,
    }


def reporte_filtro_ev(registros):
    candidatos = _candidatos_1x2(registros)
    print("\n" + "=" * 78)
    print(f"VALIDACIÓN DEL FILTRO MIN_EV (cuota en [{CUOTA_MIN_DIRECTA}, {CUOTA_MAX_DIRECTA}], "
          "walk-forward, cuotas reales)")
    print("=" * 78)
    print(f"Candidatos totales (1 selección 1X2 por partido, rango de cuota de 'directa'): {len(candidatos)}\n")

    def fila(nombre, filtro):
        r = _resumen_regla(candidatos, filtro)
        if r["n"] == 0:
            print(f"  {nombre:32} n=0")
            return
        print(f"  {nombre:32} n={r['n']:6}  hit-rate={r['accuracy']:6.2f}%  ROI={r['roi_pct']:+7.2f}%")

    print("-- Paso 1: sin filtro vs filtro actual --")
    fila("Sin filtro (todos los candidatos)", lambda c: True)
    fila(f"MIN_EV >= {MIN_EV:.0%} (como hoy)", lambda c: c["ev"] >= MIN_EV)

    print("\n-- Paso 2.1: solo probabilidad --")
    for umbral in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        fila(f"prob >= {umbral:.0%}", lambda c, u=umbral: c["p"] >= u)

    print("\n-- Paso 2.2: EV más exigente --")
    for umbral in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        fila(f"EV >= {umbral:.0%}", lambda c, u=umbral: c["ev"] >= u)

    print("\n-- Paso 2.3: probabilidad Y EV no muy negativo --")
    for up in (0.50, 0.55, 0.60):
        for uev in (-0.10, -0.05, 0.0):
            fila(f"prob>={up:.0%} Y EV>={uev:+.0%}",
                 lambda c, up=up, uev=uev: c["p"] >= up and c["ev"] >= uev)

    print("\n-- Paso 2.4: EV acotado en banda razonable --")
    for lo, hi in ((0.0, 0.30), (0.0, 0.20), (-0.05, 0.15)):
        fila(f"{lo:+.0%} <= EV <= {hi:+.0%}", lambda c, lo=lo, hi=hi: lo <= c["ev"] <= hi)


def cobertura_champions(registros):
    print("\n" + "=" * 78)
    print("COBERTURA DE CHAMPIONS LEAGUE EN EL DATASET")
    print("=" * 78)
    ligas = sorted(set(r["liga"] for r in registros))
    print(f"Ligas presentes en data/raw/ (football-data.co.uk): {ligas}")
    print("Partidos de Champions League en el histórico: 0")
    print("football-data.co.uk no publica resultados de competiciones UEFA "
          "(Champions/Europa League) en su formato de CSV por temporada; "
          "src/providers/fetch_leagues.py solo trae PLANTELES (vía TheSportsDB) "
          "para Champions/Europa, nunca resultados de partidos.")


if __name__ == "__main__":
    registros = ejecutar_backtest()
    reporte_modelo_vs_mercado(registros)
    reporte_filtro_ev(registros)
    cobertura_champions(registros)
