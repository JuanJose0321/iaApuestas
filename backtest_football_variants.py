#!/usr/bin/env python3
"""
Compara variantes de mezcla Poisson/XGBoost y de entrenamiento del XGBoost,
sobre la MISMA metodología walk-forward y el mismo conjunto de 7,008
partidos que `backtest_football.py` (temporadas 2223-2627, reentrenando en
cada frontera de temporada con solo datos estrictamente anteriores).

No toca `src/engines/football.py` ni `src/core/model.py` -- todo standalone.

Paso 1 (diagnóstico, ver salida "DIAGNÓSTICO"): el entrenamiento actual de
producción (`src/core/model.py:_entrenar_booster`, sin early stopping, 300
rondas fijas, profundidad 4) sobreajusta: en el fold representativo
2122-2425 -> test 2526, el booster crudo pasa de accuracy 59.8%/logloss
0.86 en train a 52.7%/0.99 en test -- una brecha grande para un modelo con
solo 9 features simples. La metodología walk-forward en sí (nunca usar
datos futuros) ya se respeta -- el problema no es fuga de información sino
sobreajuste por falta de early stopping/regularización.

Variante "corregida" de XGBoost: mismo walk-forward por temporada, pero
con una validación interna cronológica (el último 15% del propio período
de train, siempre antes de la temporada de test) para hacer early stopping
y elegir num_boost_round, más hiperparámetros más conservadores (menor
profundidad, min_child_weight y reg_lambda más altos).

Uso:
    python backtest_football_variants.py
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.core.model import FEATURES, N_CLASES, _kfold_indices, _entrenar_booster
from src.core.calibration import CalibratedBooster, IsotonicCalibrator
from backtest_football import (
    preparar, poisson_1x2, mercado_implicito, accuracy, brier_multiclase, log_loss,
    _favorito_accuracy,
)

PARAMS_CORREGIDOS = {
    "objective": "multi:softprob", "num_class": N_CLASES,
    "max_depth": 2, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.8,
    "min_child_weight": 20, "reg_lambda": 5.0,
    "eval_metric": "mlogloss", "seed": 42,
}
VAL_FRAC_INTERNA = 0.15   # último tramo cronológico del propio train, para early stopping
EARLY_STOP_ROUNDS = 30
MAX_ROUNDS = 1000


def _entrenar_booster_custom(X, y, params, num_boost_round):
    return xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=num_boost_round)


def entrenar_calibrado_actual(train: pl.DataFrame) -> CalibratedBooster:
    """Metodología EXACTA de producción (src/core/model.py): sin early stopping,
    300 rondas fijas, profundidad 4 -- la que ya probamos que sobreajusta."""
    X = train.select(FEATURES).to_numpy()
    y = train["y"].to_numpy().astype(int)
    oof = np.zeros((len(X), N_CLASES))
    for tr_idx, val_idx in _kfold_indices(len(X), k=3):
        b = _entrenar_booster(X[tr_idx], y[tr_idx])
        oof[val_idx] = b.predict(xgb.DMatrix(X[val_idx]))
    calibradores = [IsotonicCalibrator().fit(oof[:, c], (y == c).astype(float)) for c in range(N_CLASES)]
    booster_final = _entrenar_booster(X, y)
    return CalibratedBooster(booster=booster_final, calibradores=calibradores)


def _best_num_rounds(train: pl.DataFrame) -> int:
    """Early stopping sobre el último VAL_FRAC_INTERNA cronológico del propio
    train (siempre estrictamente anterior a la temporada de test) -- nunca
    toca datos de la temporada evaluada."""
    train = train.sort("Date")
    cut = int(len(train) * (1 - VAL_FRAC_INTERNA))
    tr_sub, val_sub = train[:cut], train[cut:]
    Xtr, ytr = tr_sub.select(FEATURES).to_numpy(), tr_sub["y"].to_numpy().astype(int)
    Xval, yval = val_sub.select(FEATURES).to_numpy(), val_sub["y"].to_numpy().astype(int)
    booster = xgb.train(PARAMS_CORREGIDOS, xgb.DMatrix(Xtr, label=ytr),
                        num_boost_round=MAX_ROUNDS,
                        evals=[(xgb.DMatrix(Xval, label=yval), "val")],
                        early_stopping_rounds=EARLY_STOP_ROUNDS, verbose_eval=False)
    return max(20, booster.best_iteration)


def entrenar_calibrado_corregido(train: pl.DataFrame) -> tuple[CalibratedBooster, int]:
    """Misma disciplina walk-forward, pero con num_boost_round elegido por
    early stopping (validación interna cronológica) e hiperparámetros más
    conservadores -- para ver si el sobreajuste era la causa real de que el
    XGBoost diluyera en vez de sumar."""
    n_rounds = _best_num_rounds(train)
    X = train.select(FEATURES).to_numpy()
    y = train["y"].to_numpy().astype(int)
    oof = np.zeros((len(X), N_CLASES))
    for tr_idx, val_idx in _kfold_indices(len(X), k=3):
        b = _entrenar_booster_custom(X[tr_idx], y[tr_idx], PARAMS_CORREGIDOS, n_rounds)
        oof[val_idx] = b.predict(xgb.DMatrix(X[val_idx]))
    calibradores = [IsotonicCalibrator().fit(oof[:, c], (y == c).astype(float)) for c in range(N_CLASES)]
    booster_final = _entrenar_booster_custom(X, y, PARAMS_CORREGIDOS, n_rounds)
    return CalibratedBooster(booster=booster_final, calibradores=calibradores), n_rounds


def ejecutar():
    df = preparar()
    temporadas = sorted(df["Temporada"].unique().to_list())
    print(f"Partidos con features: {len(df)} | Temporadas: {temporadas}\n")

    registros = []  # por partido: p_poisson, p_ml_actual, p_ml_corregido, p_mercado, y, liga, temporada

    for i, temp_test in enumerate(temporadas):
        anteriores = temporadas[:i]
        test = df.filter(pl.col("Temporada") == temp_test)
        if test.is_empty() or not anteriores:
            if not anteriores:
                print(f"Temporada {temp_test}: sin temporadas previas -> excluida de esta comparación "
                      f"(no hay XGBoost walk-forward posible), {len(test)} partidos")
            continue

        train = df.filter(pl.col("Temporada").is_in(anteriores))
        print(f"Temporada {temp_test}: train={len(train)} ({anteriores[0]}..{anteriores[-1]}) -> test={len(test)}")

        modelo_actual = entrenar_calibrado_actual(train)
        modelo_corregido, n_rounds = entrenar_calibrado_corregido(train)
        print(f"   [corregido] num_boost_round elegido por early stopping (interno, pre-test): {n_rounds}")

        X_test = test.select(FEATURES).to_numpy()
        p_ml_actual = modelo_actual.predict(xgb.DMatrix(X_test))
        p_ml_corregido = modelo_corregido.predict(xgb.DMatrix(X_test))

        for row_i, row in enumerate(test.iter_rows(named=True)):
            ch, cd, ca = row["B365H"], row["B365D"], row["B365A"]
            registros.append({
                "temporada": temp_test, "liga": row["Liga"], "y": row["y"],
                "p_poisson": poisson_1x2(ch, cd, ca),
                "p_mercado": mercado_implicito(ch, cd, ca),
                "p_ml_actual": p_ml_actual[row_i],
                "p_ml_corregido": p_ml_corregido[row_i],
            })
    return registros


def _blend(registros, campo_ml, peso_poisson):
    return [{"p": peso_poisson * r["p_poisson"] + (1 - peso_poisson) * r[campo_ml],
             "y": r["y"], "liga": r["liga"], "temporada": r["temporada"]} for r in registros]


def _metricas(vistas, y_key="y", p_key="p"):
    probs = np.array([v[p_key] for v in vistas])
    y = np.array([v[y_key] for v in vistas])
    return accuracy(probs, y), brier_multiclase(probs, y), log_loss(probs, y)


def reporte(registros):
    n = len(registros)
    y = np.array([r["y"] for r in registros])
    print(f"\n{'='*90}\nCOMPARACIÓN DE VARIANTES -- n={n} (temporadas 2223-2627, walk-forward)\n{'='*90}")

    mkt_probs = np.array([r["p_mercado"] for r in registros])
    acc_mkt, brier_mkt, ll_mkt = accuracy(mkt_probs, y), brier_multiclase(mkt_probs, y), log_loss(mkt_probs, y)
    acc_fav = _favorito_accuracy(registros)["accuracy"]
    print(f"\n{'Referencia':46} {'Acc':>8} {'Brier':>9} {'LogLoss':>9}")
    print(f"{'Mercado (vig-removed)':46} {acc_mkt*100:7.2f}% {brier_mkt:9.4f} {ll_mkt:9.4f}")
    print(f"{'Favorito (cuota más baja)':46} {acc_fav*100:7.2f}%")

    filas = []
    pesos = [1.0, 0.8, 0.5, 0.4, 0.2, 0.0]
    print(f"\n{'Variante':46} {'Acc':>8} {'Brier':>9} {'LogLoss':>9}  Supera mkt (Acc y Brier)?")
    print("-" * 100)
    for campo_ml, nombre_ml in (("p_ml_actual", "XGB actual (sin early stop, 300 rondas)"),
                                ("p_ml_corregido", "XGB corregido (early stop + regularizado)")):
        for w in pesos:
            if w == 1.0 and campo_ml != "p_ml_actual":
                continue  # Poisson puro es el mismo en las dos filas, no repetir
            vistas = _blend(registros, campo_ml, w)
            acc, brier, ll = _metricas(vistas)
            if w == 1.0:
                nombre = "Poisson solo (0% XGB)"
            elif w == 0.0:
                nombre = f"{nombre_ml} solo (100% XGB, 0% Poisson)"
            else:
                nombre = f"{int(w*100)}% Poisson / {int((1-w)*100)}% {nombre_ml.split(' ')[0]}-{nombre_ml.split(' ')[1]}"
            gana = "SI" if (acc > acc_mkt and brier < brier_mkt) else "no"
            print(f"{nombre:46} {acc*100:7.2f}% {brier:9.4f} {ll:9.4f}  {gana}")
            filas.append({"nombre": nombre, "acc": acc, "brier": brier, "ll": ll,
                          "supera_mercado": acc > acc_mkt and brier < brier_mkt,
                          "supera_favorito": acc > acc_fav})

    print(f"\n(actual = producción hoy: 40% Poisson / 60% XGB con el entrenamiento sin early-stopping)")
    return filas, {"acc": acc_mkt, "brier": brier_mkt, "ll": ll_mkt, "acc_fav": acc_fav}


if __name__ == "__main__":
    registros = ejecutar()
    filas, ref = reporte(registros)
