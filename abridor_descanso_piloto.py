#!/usr/bin/env python3
"""
Ronda 22 (piloto): dias de descanso del ABRIDOR especifico (no del
bullpen de equipo, que ya se probo y descarto en la Ronda 17) -- cuantos
dias pasaron desde su arranque anterior (con cualquier equipo, el
pitcher_id es unico en la MLB Stats API). Hipotesis clasica de beisbol:
descanso corto (3 dias, rotacion de emergencia/postemporada) rinde peor;
descanso largo (6+ dias, regreso de lesion/All-Star break/lluvia)
tambien puede rendir peor por falta de ritmo -- la relacion esperada es
en forma de U, no lineal, con el optimo en el descanso estandar de 4-5
dias de una rotacion de 5 hombres.

Fuente: ya esta en `data/raw/mlb_boxscores/` (Ronda 11/13) --
home_starter_id/away_starter_id + date + home_starter_outs/er. No hace
falta ninguna descarga nueva.

Se mide contra el ERA REAL del abridor en ESE arranque especifico (target
directo, no un proxy de equipo -- leccion de la Ronda 17, donde una señal
contra un proxy desaparecio al validar contra carreras reales del
equipo; aca el target ya es lo mas directo posible: el propio abridor).

Uso:
    python abridor_descanso_piloto.py
"""
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_bullpen_data as mbd

MIN_OUTS_HOY = 9  # al menos 3 entradas para que el ERA del arranque tenga algun sentido


def era_de(outs: float, er: float) -> float:
    return 27.0 * er / outs if outs > 0 else 0.0


def construir_registros():
    juegos = mbd.cargar_todas()  # ordenados por (date, gamePk)
    ultima_fecha_pitcher = {}
    registros = []
    for g in juegos:
        fecha = datetime.strptime(g["date"], "%Y%m%d")
        for lado in ("home", "away"):
            pid = g.get(f"{lado}_starter_id")
            outs = g[f"{lado}_starter_outs"]
            er = g[f"{lado}_starter_er"]
            if pid is None:
                continue
            if pid in ultima_fecha_pitcher and outs >= MIN_OUTS_HOY:
                dias = (fecha - ultima_fecha_pitcher[pid]).days
                if 1 <= dias <= 30:  # descarta regresos de lesion larga/otra temporada (ruido, no "descanso" real)
                    registros.append({"pitcher_id": pid, "dias_descanso": dias, "era_hoy": era_de(outs, er)})
            ultima_fecha_pitcher[pid] = fecha
    return registros


def _bootstrap_diff(a, b, n_boot=5000, seed=221):
    rng = np.random.default_rng(seed)
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (a[rng.integers(0, len(a), len(a))].mean()
                    - b[rng.integers(0, len(b), len(b))].mean())
    return diffs


def analizar(registros):
    n = len(registros)
    print(f"Arranques evaluados: {n}")
    dias = np.array([r["dias_descanso"] for r in registros])
    era = np.array([r["era_hoy"] for r in registros])

    print(f"\nDistribucion de dias de descanso:")
    for d in sorted(set(dias.tolist())):
        c = int((dias == d).sum())
        if c >= 20:
            print(f"  {d:3d} dias: n={c:5d}  ERA_prom={era[dias==d].mean():.3f}")

    r_lineal = float(np.corrcoef(dias, era)[0, 1])
    print(f"\ncorrelacion lineal simple dias_descanso vs ERA: r={r_lineal:+.4f} (probablemente enganosa si la relacion es en U)")

    print("\n-- Descanso corto (<=3d) vs estandar (4-5d) vs largo (>=7d) --")
    corto = era[dias <= 3]
    estandar = era[(dias >= 4) & (dias <= 5)]
    largo = era[dias >= 7]
    print(f"  corto:    n={len(corto)}  ERA_prom={corto.mean():.3f}" if len(corto) else "  corto: sin datos")
    print(f"  estandar: n={len(estandar)}  ERA_prom={estandar.mean():.3f}")
    print(f"  largo:    n={len(largo)}  ERA_prom={largo.mean():.3f}" if len(largo) else "  largo: sin datos")

    if len(corto) >= 30:
        d1 = _bootstrap_diff(corto, estandar)
        print(f"  diferencia (corto-estandar): {d1.mean():+.4f} [{np.percentile(d1,2.5):+.4f}, {np.percentile(d1,97.5):+.4f}]")
    if len(largo) >= 30:
        d2 = _bootstrap_diff(largo, estandar)
        print(f"  diferencia (largo-estandar): {d2.mean():+.4f} [{np.percentile(d2,2.5):+.4f}, {np.percentile(d2,97.5):+.4f}]")


if __name__ == "__main__":
    registros = construir_registros()
    analizar(registros)
