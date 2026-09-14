#!/usr/bin/env python3
"""
Investiga si sumar park factor y/o forma reciente con decay al modelo de
carreras (Binomial Negativa, el que usa mlb_live_tracking.py para run
line) ayuda a cerrar la brecha contra el mercado real -- H2H se investigó
aparte y se descartó antes de llegar a esta parte (ver
mlb_diagnostico_y_diseño.md, Ronda 10, Paso 4: correlación de -0.04 entre
el desvío de historial H2H y el residuo del modelo, sobre 8,568 partidos
-- señal despreciable, no se construyó un backtest completo para eso).

Variantes probadas, todas walk-forward sobre el mismo estado continuo
2011-2025 (2011-2021 con el dataset viejo, self-consistente; 2022-2025
con la fuente nueva verificada de la Ronda 7):

  - baseline: el modelo actual, tal cual está en producción en
    mlb_live_tracking.py / backtest_mlb.py -- rolling PLANO de los
    últimos 20 partidos (ROLLING_N), sin ponderar por estadio.
  - +park: multiplica lh/la por un park factor con shrinkage hacia 1.0
    (menos partidos jugados en ese estadio hasta la fecha = más
    shrinkage), calculado 100% walk-forward sobre Retrosheet real.
  - +decay: reemplaza el rolling plano por un promedio exponencial
    (EWMA) de carreras anotadas/permitidas -- pondera más los partidos
    recientes en vez de tratar los últimos 20 por igual. El half-life
    (en partidos) se elige SOLO con datos de calibración.
  - +park+decay: las dos combinadas.

Disciplina train/test: el half-life de decay (el único hiperparámetro
nuevo) se elige únicamente con temporadas de calibración (2022-2023);
el park factor no tiene hiperparámetro que ajustar (el peso de
shrinkage es una constante razonable, no se tunea). La confirmación
final de cada variante se hace en test (2024-2025), nunca tocado para
elegir nada.

Standalone, no toca produccion.

Uso:
    python backtest_mlb_variables_adicionales.py
"""
import csv
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
from backtest_mlb_confirmar_reciente import NICK_A_CODIGO_RETROSHEET, cargar_partidos_2022_2025

RS_DIR = Path(__file__).resolve().parent / "data" / "raw" / "retrosheet"

TEMPORADAS_CALIBRACION = (2022, 2023)
TEMPORADAS_TEST = (2024, 2025)
HALF_LIVES_A_PROBAR = [10, 15, 20, 30, 50]  # en partidos -- grid de calibracion
PARK_FACTOR_SHRINKAGE_K = 150  # "partidos" de prior neutro (PF=1.0) -- ~2 temporadas de local


def _parsear_retrosheet_con_park(season: int) -> list[dict]:
    p = RS_DIR / f"gl{season}.txt"
    if not p.exists():
        return []
    out = []
    with open(p, encoding="latin-1") as f:
        for row in csv.reader(f):
            out.append({
                "date": row[0], "season": season,
                "away_code": row[3], "home_code": row[6],
                "away_score": int(row[9]), "home_score": int(row[10]),
                "park_id": row[16],
            })
    return out


def cargar_todo_2011_2025_con_park() -> list[dict]:
    partidos = []
    for season in range(2011, 2026):
        partidos.extend(_parsear_retrosheet_con_park(season))
    partidos.sort(key=lambda g: (g["date"], g["season"]))
    return partidos


class ParkFactor:
    """Factor multiplicativo de carreras por estadio, con shrinkage hacia
    1.0 (neutro) cuando hay pocos partidos observados ahi todavia --
    PF = (suma_park + K*liga_avg_total) / ((n_park + K) * liga_avg_total),
    donde suma_park es la suma de carreras totales (local+visita) de
    TODOS los partidos jugados en ese estadio hasta el momento (walk
    forward, nunca incluye el partido actual)."""

    def __init__(self, k: float = PARK_FACTOR_SHRINKAGE_K):
        self.k = k
        self.suma_park = defaultdict(float)
        self.n_park = defaultdict(int)
        self.suma_liga = 0.0
        self.n_liga = 0

    def factor(self, park_id: str) -> float:
        if self.n_liga == 0:
            return 1.0
        liga_avg_total = self.suma_liga / self.n_liga
        n = self.n_park[park_id]
        suma = self.suma_park[park_id]
        numerador = suma + self.k * liga_avg_total
        denominador = (n + self.k) * liga_avg_total
        return numerador / denominador if denominador > 0 else 1.0

    def actualizar(self, park_id: str, total_carreras: float) -> None:
        self.suma_park[park_id] += total_carreras
        self.n_park[park_id] += 1
        self.suma_liga += total_carreras
        self.n_liga += 1


class TasasEquipo:
    """Mantiene, por equipo, tanto el rolling plano (ventana ROLLING_N,
    igual peso) como un EWMA con half-life configurable -- para poder
    comparar ambas formas de estimar la tasa de anotacion/carreras
    permitidas sin duplicar el walk-forward."""

    def __init__(self, half_life_partidos: float):
        self.anotadas_flat = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
        self.permitidas_flat = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
        self.anotadas_ewma = {}
        self.permitidas_ewma = {}
        self.n_partidos_equipo = defaultdict(int)
        # decay tal que el peso a los `half_life` partidos de antiguedad es 0.5
        self.decay = 1.0 - 0.5 ** (1.0 / half_life_partidos)

    def tiene_suficiente(self, equipo: str) -> bool:
        return len(self.anotadas_flat[equipo]) >= bm.MIN_ROLLING_PARA_CONFIAR

    def tasa_flat(self, equipo: str, cual: str) -> float:
        d = self.anotadas_flat[equipo] if cual == "anotadas" else self.permitidas_flat[equipo]
        return float(np.mean(d))

    def tasa_ewma(self, equipo: str, cual: str) -> float:
        d = self.anotadas_ewma if cual == "anotadas" else self.permitidas_ewma
        return d.get(equipo, float("nan"))

    def actualizar(self, home: str, away: str, hr: int, awr: int) -> None:
        for equipo, propias, rival in ((home, hr, awr), (away, awr, hr)):
            self.anotadas_flat[equipo].append(propias)
            self.permitidas_flat[equipo].append(rival)
            if equipo not in self.anotadas_ewma:
                self.anotadas_ewma[equipo] = float(propias)
                self.permitidas_ewma[equipo] = float(rival)
            else:
                self.anotadas_ewma[equipo] = self.decay * propias + (1 - self.decay) * self.anotadas_ewma[equipo]
                self.permitidas_ewma[equipo] = self.decay * rival + (1 - self.decay) * self.permitidas_ewma[equipo]
            self.n_partidos_equipo[equipo] += 1


def ejecutar_variante(usar_park: bool, half_life: float | None) -> list[dict]:
    """half_life=None -> usa el rolling plano actual (baseline); un
    numero -> usa EWMA con ese half-life en partidos."""
    partidos_2011_2021 = bm.cargar_partidos()
    partidos_todo = cargar_todo_2011_2025_con_park()
    partidos_2022_2025_verificados = cargar_partidos_2022_2025()
    # indice para pegarle el park_id real a los partidos ya verificados
    park_por_partido = {(g["date"], g["home_code"], g["away_code"]): g["park_id"] for g in partidos_todo}

    tasas = TasasEquipo(half_life if half_life else 20.0)  # si no hay decay, el half_life no se usa
    park = ParkFactor()
    dispersion = bm.DispersionCarreras()

    # Fase 1: 2011-2021 (dataset viejo, self-consistente) -- calienta
    # tasas y dispersion. Park factor tambien se calienta, pero con los
    # datos REALES de Retrosheet en el mismo rango (mas confiable que el
    # dataset viejo para esto, y no hace falta que coincidan fila a fila
    # porque el park factor es agregado por estadio, no por partido).
    for g in partidos_todo:
        if g["season"] > 2021:
            break
        park.actualizar(g["park_id"], g["home_score"] + g["away_score"])

    for g in partidos_2011_2021:
        home = NICK_A_CODIGO_RETROSHEET.get(g["home"], g["home"])
        away = NICK_A_CODIGO_RETROSHEET.get(g["away"], g["away"])
        tasas.actualizar(home, away, g["home_runs"], g["away_runs"])
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

    liga_avg_acumulado = park.suma_liga / park.n_liga  # ya incluye 2011-2021 real

    # Fase 2: 2022-2025, evaluacion real
    registros = []
    for g in partidos_2022_2025_verificados:
        home, away = g["home"], g["away"]
        park_id = park_por_partido.get((str(g["date"]), home, away))

        if tasas.tiene_suficiente(home) and tasas.tiene_suficiente(away):
            if half_life is None:
                ataque_home = tasas.tasa_flat(home, "anotadas") / liga_avg_acumulado
                defensa_away = tasas.tasa_flat(away, "permitidas") / liga_avg_acumulado
                ataque_away = tasas.tasa_flat(away, "anotadas") / liga_avg_acumulado
                defensa_home = tasas.tasa_flat(home, "permitidas") / liga_avg_acumulado
            else:
                ataque_home = tasas.tasa_ewma(home, "anotadas") / liga_avg_acumulado
                defensa_away = tasas.tasa_ewma(away, "permitidas") / liga_avg_acumulado
                ataque_away = tasas.tasa_ewma(away, "anotadas") / liga_avg_acumulado
                defensa_home = tasas.tasa_ewma(home, "permitidas") / liga_avg_acumulado

            lh = max(0.5, liga_avg_acumulado * ataque_home * defensa_away)
            la = max(0.5, liga_avg_acumulado * ataque_away * defensa_home)
            if usar_park and park_id is not None:
                pf = park.factor(park_id)
                lh, la = lh * pf, la * pf

            r_nb = dispersion.r_actual()
            matriz = bm.generar_matriz_nb_carreras(lh, la, r_nb)
            p_home_cubre = bm.prob_home_cubre_runline(matriz, g["home_spread"])
            p_mkt, _ = bm.mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])
            margen = g["home_runs"] - g["away_runs"]
            home_cubre = 1 if margen > -g["home_spread"] else 0
            registros.append({"season": g["season"], "p_modelo": p_home_cubre, "p_mercado": p_mkt, "y": home_cubre})

        tasas.actualizar(home, away, g["home_runs"], g["away_runs"])
        if park_id is not None:
            park.actualizar(park_id, g["home_runs"] + g["away_runs"])
        liga_avg_acumulado = park.suma_liga / park.n_liga
        dispersion.actualizar(float(g["home_runs"])); dispersion.actualizar(float(g["away_runs"]))

    return registros


def _acc_brier(p, y):
    p, y = np.array(p), np.array(y)
    return float(((p >= 0.5).astype(int) == y).mean()), float(((p - y) ** 2).mean())


def _bootstrap_ic(p_mod, p_mkt, y, n_boot=5000, seed=29):
    rng = np.random.default_rng(seed)
    n = len(y)
    p_mod, p_mkt, y = np.array(p_mod), np.array(p_mkt), np.array(y)
    acc_m, acc_k = (p_mod >= 0.5).astype(int) == y, (p_mkt >= 0.5).astype(int) == y
    br_m, br_k = (p_mod - y) ** 2, (p_mkt - y) ** 2
    d_acc, d_brier = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_acc.append(acc_m[idx].mean() - acc_k[idx].mean())
        d_brier.append(br_m[idx].mean() - br_k[idx].mean())
    return np.array(d_acc), np.array(d_brier)


def evaluar(nombre: str, registros: list[dict], solo_calibracion: bool = False):
    calib = [r for r in registros if r["season"] in TEMPORADAS_CALIBRACION]
    test = [r for r in registros if r["season"] in TEMPORADAS_TEST]
    acc_c, br_c = _acc_brier([r["p_modelo"] for r in calib], [r["y"] for r in calib])
    acc_mkt_c, br_mkt_c = _acc_brier([r["p_mercado"] for r in calib], [r["y"] for r in calib])
    print(f"  {nombre:20} calib(n={len(calib)}): acc={acc_c*100:.2f}% (mkt {acc_mkt_c*100:.2f}%)  "
          f"brier={br_c:.4f} (mkt {br_mkt_c:.4f})  gana_ambas={acc_c>acc_mkt_c and br_c<br_mkt_c}")
    if solo_calibracion:
        return acc_c > acc_mkt_c and br_c < br_mkt_c, None

    acc_t, br_t = _acc_brier([r["p_modelo"] for r in test], [r["y"] for r in test])
    acc_mkt_t, br_mkt_t = _acc_brier([r["p_mercado"] for r in test], [r["y"] for r in test])
    d_acc, d_brier = _bootstrap_ic([r["p_modelo"] for r in test], [r["p_mercado"] for r in test], [r["y"] for r in test])
    ic_acc = (float(np.percentile(d_acc, 2.5)), float(np.percentile(d_acc, 97.5)))
    ic_brier = (float(np.percentile(d_brier, 2.5)), float(np.percentile(d_brier, 97.5)))
    gana_test = ic_acc[0] > 0 and ic_brier[1] < 0
    print(f"  {nombre:20} test  (n={len(test)}): acc={acc_t*100:.2f}% (mkt {acc_mkt_t*100:.2f}%)  "
          f"IC95_acc=[{100*ic_acc[0]:+.2f},{100*ic_acc[1]:+.2f}]pp  brier={br_t:.4f} (mkt {br_mkt_t:.4f})  "
          f"IC95_brier=[{ic_brier[0]:+.4f},{ic_brier[1]:+.4f}]  GANA_CONFIRMADO={gana_test}")
    return gana_test, (acc_t, br_t)


if __name__ == "__main__":
    print("=" * 90)
    print("BASELINE (modelo actual, rolling plano de 20 partidos, sin park factor)")
    print("=" * 90)
    regs_baseline = ejecutar_variante(usar_park=False, half_life=None)
    evaluar("baseline", regs_baseline)

    print("\n" + "=" * 90)
    print("+PARK FACTOR (sobre el rolling plano actual)")
    print("=" * 90)
    regs_park = ejecutar_variante(usar_park=True, half_life=None)
    evaluar("+park", regs_park)

    print("\n" + "=" * 90)
    print("+DECAY (EWMA en vez de rolling plano) -- eligiendo half-life SOLO en calibracion")
    print("=" * 90)
    mejor_hl, mejor_score = None, -1e9
    for hl in HALF_LIVES_A_PROBAR:
        regs_hl = ejecutar_variante(usar_park=False, half_life=hl)
        calib = [r for r in regs_hl if r["season"] in TEMPORADAS_CALIBRACION]
        acc_c, br_c = _acc_brier([r["p_modelo"] for r in calib], [r["y"] for r in calib])
        acc_mkt_c, br_mkt_c = _acc_brier([r["p_mercado"] for r in calib], [r["y"] for r in calib])
        score = (acc_c - acc_mkt_c) - 3 * (br_c - br_mkt_c)
        print(f"  half_life={hl:3} partidos  calib acc={acc_c*100:.2f}% (mkt {acc_mkt_c*100:.2f}%)  "
              f"brier={br_c:.4f} (mkt {br_mkt_c:.4f})  score={score:.4f}")
        if score > mejor_score:
            mejor_score, mejor_hl = score, hl
    print(f"\n  Mejor half-life en calibracion: {mejor_hl} partidos -- confirmando en test:")
    regs_decay = ejecutar_variante(usar_park=False, half_life=mejor_hl)
    evaluar(f"+decay(hl={mejor_hl})", regs_decay)

    print("\n" + "=" * 90)
    print(f"+PARK +DECAY (combinado, half-life={mejor_hl} elegido arriba)")
    print("=" * 90)
    regs_combo = ejecutar_variante(usar_park=True, half_life=mejor_hl)
    evaluar("+park+decay", regs_combo)
