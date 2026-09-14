#!/usr/bin/env python3
"""
Backtesting walk-forward de un modelo base de MLB (moneyline, over/under de
carreras -- Poisson vs Binomial Negativa --, run line) contra cuotas reales.

Standalone -- no importa nada de src/engines/ ni src/providers/ (MLB no
existe todavía en producción) y no escribe nada en `apuestas` ni en
ningún JSON de configuración. Es investigación/diseño, igual que
backtest_football.py lo fue antes de decidir nada sobre fútbol.

Fuente de datos: data/raw/mlb_odds_2011_2021.json (25,597 partidos,
2011-2021, descargado de un mirror en GitHub de datos ya scrapeados de
sportsbookreviewsonline.com -- el sitio original está caído (404) al
momento de este backtest). Ver mlb_diagnostico_y_diseño.md para el detalle
completo de la fuente y sus limitaciones (no llega a 2022-2026; algunos
códigos de equipo ambiguos, filtrados acá).

IMPORTANTE -- integridad de los datos: se investigó cruzar este dataset
con Retrosheet (fecha real + abridores) y se encontró que la fecha/equipos
etiquetados en cada fila NO identifican de forma confiable el partido real
de Retrosheet de ese día (0% de coincidencia exacta por fecha, ver Paso 1
de mlb_diagnostico_y_diseño.md). Cada fila SÍ es internamente consistente
(equipos+marcador+cuotas pertenecen entre sí -- se verificó que el
favorito del mercado acierta 54.96% crudo, un número realista de mercado)
y el orden de scrapeo es 100% monótono en fecha (así que el walk-forward
de Elo de este archivo sigue siendo válido), pero por eso este script NO
se cruza con Retrosheet -- el rating de abridor se evalúa aparte, sin
cuotas, en backtest_mlb_pitcher.py (que no necesita cruzar nada porque
Retrosheet ya trae equipos+marcador+abridor en la misma fila).

Metodología walk-forward: Elo de equipo y tasas de anotación rolling se
actualizan partido a partido en orden cronológico; la predicción de un
partido se hace SIEMPRE antes de actualizar con su resultado real -- nunca
se usa el resultado del partido N para predecir el partido N.

Uso:
    python backtest_mlb.py
"""
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.stats import nbinom

sys.path.insert(0, str(Path(__file__).resolve().parent))

DATA_PATH = Path(__file__).resolve().parent / "data" / "raw" / "mlb_odds_2011_2021.json"

# Códigos de equipo sin ambigüedad en este dataset -> nombre canónico.
TEAM_ALIAS = {
    "BRS": "Red Sox", "CUB": "Cubs", "KAN": "Royals", "SDG": "Padres",
    "SFG": "Giants", "SFO": "Giants", "TAM": "Rays",
}
# "LOS" se descarta directamente (~1,176 partidos, 2011-2017): en este
# dataset identifica indistintamente a Dodgers O Angels sin forma de
# diferenciarlos -- mejor perder esos partidos que adivinar el equipo.
EQUIPO_AMBIGUO = "LOS"

ELO_INICIAL = 1500.0
ELO_K = 4.0             # constante histórica de modelos Elo de MLB (FiveThirtyEight)
HOME_ADV_ELO = 24.0     # puntos Elo de ventaja de local (idem)
ROLLING_N = 20          # partidos para la tasa de anotación/permitidas rolling
MIN_ROLLING_PARA_CONFIAR = 10

TEMPORADA_EVAL_MIN_ML_OU = 2013   # 2011-2012 = burn-in de Elo/rolling
TEMPORADA_EVAL_MIN_RUNLINE = 2014  # antes de 2014 no hay spread en el dataset


# ── Carga y limpieza ─────────────────────────────────────────────────────

def cargar_partidos() -> list[dict]:
    with open(DATA_PATH, encoding="utf-8") as f:
        crudo = json.load(f)

    limpios = []
    descartados = {"campos_faltantes": 0, "equipo_ambiguo": 0, "empate_imposible": 0,
                   "tipo_de_dato_invalido": 0}
    for g in crudo:
        home, away = g.get("home_team"), g.get("away_team")
        hf, af = g.get("home_final"), g.get("away_final")
        hml, aml = g.get("home_close_ml"), g.get("away_close_ml")
        ou = g.get("close_over_under")
        if not all([home, away, hf is not None, af is not None, hml is not None,
                    aml is not None, ou is not None, g.get("date"), g.get("season")]):
            descartados["campos_faltantes"] += 1
            continue
        if home == EQUIPO_AMBIGUO or away == EQUIPO_AMBIGUO:
            descartados["equipo_ambiguo"] += 1
            continue

        # Filas con basura de scraping en campos numéricos (ej. "NL" en vez
        # de un score) -- se descartan, no se puede confiar en esa fila.
        ou_odds_raw = g.get("close_over_under_odds")
        try:
            hf_i, af_i = int(hf), int(af)
            hml_f, aml_f = float(hml), float(aml)
            ou_f = float(ou)
            ou_odds_f = float(ou_odds_raw) if ou_odds_raw is not None else None
        except (ValueError, TypeError):
            descartados["tipo_de_dato_invalido"] += 1
            continue

        if hf_i == af_i:
            descartados["empate_imposible"] += 1  # el béisbol no tiene empates -- fila corrupta
            continue

        home, away = TEAM_ALIAS.get(home, home), TEAM_ALIAS.get(away, away)
        limpios.append({
            "season": int(g["season"]), "date": int(g["date"]),
            "home": home, "away": away,
            "home_runs": hf_i, "away_runs": af_i,
            "home_ml": hml_f, "away_ml": aml_f,
            "over_under": ou_f,
            "over_under_odds": ou_odds_f,
            "home_spread": g.get("home_close_spread"),
            "home_spread_odds": g.get("home_close_spread_odds"),
            "away_spread_odds": g.get("away_close_spread_odds"),
        })

    limpios.sort(key=lambda g: (g["date"], g["season"]))
    print(f"Partidos limpios: {len(limpios)} / {len(crudo)} crudos")
    print(f"Descartados: {descartados}")
    return limpios


# ── Cuotas americanas -> probabilidad implícita (con remoción de vig) ───

def _implicita(odds: float) -> float:
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def mercado_2vias(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Probabilidades implícitas de un mercado a 2 vías, con el margen de
    la casa (vig) quitado -- mismo criterio que eliminar_vig() en fútbol."""
    pa, pb = _implicita(odds_a), _implicita(odds_b)
    total = pa + pb
    return pa / total, pb / total


# ── Elo walk-forward (moneyline) ─────────────────────────────────────────

def prob_elo_local(elo_home: float, elo_away: float) -> float:
    return 1.0 / (1.0 + 10 ** (-((elo_home + HOME_ADV_ELO - elo_away) / 400.0)))


# ── Poisson de carreras walk-forward (over/under y run line) ────────────
# Mismo espíritu que src/core/probability.py en fútbol (matriz conjunta de
# Poisson), aplicado a carreras en vez de goles.

def generar_matriz_poisson_carreras(lh: float, la: float, max_carreras: int = 15) -> np.ndarray:
    from math import exp, factorial
    m = np.zeros((max_carreras + 1, max_carreras + 1))
    for i in range(max_carreras + 1):
        for j in range(max_carreras + 1):
            m[i][j] = (exp(-lh) * lh ** i / factorial(i)) * (exp(-la) * la ** j / factorial(j))
    return m / m.sum()


def generar_matriz_nb_carreras(lh: float, la: float, r: float, max_carreras: int = 15) -> np.ndarray:
    """Igual que generar_matriz_poisson_carreras pero con Binomial Negativa
    por equipo (misma media lh/la, dispersion r walk-forward -- ver
    RunsDispersion) en vez de Poisson. Parametrizacion scipy: p = r/(r+mu)
    da media=mu y varianza=mu + mu^2/r (Poisson es el caso limite r->inf)."""
    ph = r / (r + lh)
    pa = r / (r + la)
    k = np.arange(max_carreras + 1)
    fh = nbinom.pmf(k, r, ph)
    fa = nbinom.pmf(k, r, pa)
    m = np.outer(fh, fa)
    return m / m.sum()


class DispersionCarreras:
    """Estima walk-forward (Welford, sin mirar el futuro) el parametro r de
    la Binomial Negativa a partir de las carreras que anota cada equipo por
    partido (home y away como muestras independientes de la misma
    distribucion). var = mean + mean^2/r -> r = mean^2/(var-mean); si
    var<=mean (no deberia pasar con datos reales de carreras, pero por las
    dudas) se cae a un r gigante = limite Poisson."""

    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def actualizar(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def r_actual(self) -> float:
        if self.n < 30:
            return 1e6  # muy poca data todavia -- Poisson de facto
        var = self.m2 / self.n
        if var <= self.mean:
            return 1e6
        return (self.mean ** 2) / (var - self.mean)


def prob_over(matriz: np.ndarray, linea: float) -> float:
    n = matriz.shape[0]
    return float(sum(matriz[h][a] for h in range(n) for a in range(n) if (h + a) > linea))


def prob_home_cubre_runline(matriz: np.ndarray, spread_home: float) -> float:
    """P(home_runs - away_runs > -spread_home) -- ej. spread_home=-1.5
    (favorito) exige ganar por 2+; spread_home=+1.5 (underdog) exige no
    perder por 2+ (empatar el spread es imposible con .5)."""
    n = matriz.shape[0]
    return float(sum(matriz[h][a] for h in range(n) for a in range(n) if (h - a) > -spread_home))


# ── Métricas ──────────────────────────────────────────────────────────────

def accuracy(preds: list[float]) -> float:
    return float(np.mean([1.0 if p > 0.5 else 0.0 for p in preds]))


def brier_binario(probs: list[float], resultados: list[int]) -> float:
    return float(np.mean([(p - y) ** 2 for p, y in zip(probs, resultados)]))


def resumen(nombre: str, probs_modelo, probs_mercado, resultados, acierto_favorito=None):
    n = len(resultados)
    acc_modelo = np.mean([(p >= 0.5) == bool(y) for p, y in zip(probs_modelo, resultados)])
    acc_mercado = np.mean([(p >= 0.5) == bool(y) for p, y in zip(probs_mercado, resultados)])
    brier_modelo = brier_binario(probs_modelo, resultados)
    brier_mercado = brier_binario(probs_mercado, resultados)
    print(f"\n{nombre} (n={n})")
    print(f"  {'Fuente':22} {'Accuracy':>10} {'Brier':>10}")
    print(f"  {'Modelo':22} {acc_modelo*100:9.2f}% {brier_modelo:10.4f}")
    print(f"  {'Mercado (vig-removed)':22} {acc_mercado*100:9.2f}% {brier_mercado:10.4f}")
    if acierto_favorito is not None:
        # acierto_favorito ya es 1/0 = "¿ganó el favorito del mercado?" --
        # se promedia directo, no se compara contra otra variable.
        acc_fav = float(np.mean(acierto_favorito))
        print(f"  {'Favorito del mercado':22} {acc_fav*100:9.2f}%")
    return {"n": n, "acc_modelo": acc_modelo, "brier_modelo": brier_modelo,
            "acc_mercado": acc_mercado, "brier_mercado": brier_mercado}


def _ganancia_unidad(odds: float) -> float:
    """Ganancia neta por unidad apostada si gana, cuota americana."""
    return (odds / 100.0) if odds > 0 else (100.0 / -odds)


def roi_siguiendo_al_modelo(registros: list[dict], odds_lado_a: str, odds_lado_b: str) -> dict:
    """ROI real (stake plano de 1 unidad) de apostar siempre al lado que el
    modelo favorece (p_modelo >= 0.5 -> lado 'a' gana; si no, lado 'b')."""
    ganancia = 0.0
    n = 0
    for r in registros:
        if r.get(odds_lado_a) is None or r.get(odds_lado_b) is None:
            continue
        n += 1
        modelo_elige_a = r["p_modelo"] >= 0.5
        gano = r["y"] == 1 if modelo_elige_a else r["y"] == 0
        odds = r[odds_lado_a] if modelo_elige_a else r[odds_lado_b]
        ganancia += _ganancia_unidad(odds) if gano else -1.0
    return {"n": n, "roi_pct": 100 * ganancia / n if n else None}


def ejecutar():
    partidos = cargar_partidos()

    elo = defaultdict(lambda: ELO_INICIAL)
    anotadas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_carreras_liga, n_equipos_juego_liga = 0.0, 0  # promedio de liga walk-forward
    dispersion = DispersionCarreras()  # r walk-forward para la Binomial Negativa

    registros_ml = []
    registros_ou_poisson, registros_ou_nb = [], []
    registros_rl_poisson, registros_rl_nb = [], []

    for g in partidos:
        home, away = g["home"], g["away"]

        # ---- Moneyline (Elo) ----
        p_home_elo = prob_elo_local(elo[home], elo[away])
        p_home_mkt, p_away_mkt = mercado_2vias(g["home_ml"], g["away_ml"])
        home_gano = 1 if g["home_runs"] > g["away_runs"] else 0
        # favorito del mercado = el lado con menor cuota (mayor prob implícita)
        p_favorito_mkt = max(p_home_mkt, p_away_mkt)
        gano_favorito = home_gano if p_home_mkt >= p_away_mkt else 1 - home_gano

        if g["season"] >= TEMPORADA_EVAL_MIN_ML_OU:
            registros_ml.append({
                "p_modelo": p_home_elo, "p_mercado": p_home_mkt, "y": home_gano,
                "p_favorito": p_favorito_mkt, "acierto_favorito": gano_favorito,
                "home_ml": g["home_ml"], "away_ml": g["away_ml"],
            })

        # ---- Over/Under y Run line (Poisson de carreras) ----
        liga_avg = (suma_carreras_liga / n_equipos_juego_liga) if n_equipos_juego_liga else 4.3
        ok_home = len(anotadas[home]) >= MIN_ROLLING_PARA_CONFIAR and len(permitidas[home]) >= MIN_ROLLING_PARA_CONFIAR
        ok_away = len(anotadas[away]) >= MIN_ROLLING_PARA_CONFIAR and len(permitidas[away]) >= MIN_ROLLING_PARA_CONFIAR

        if ok_home and ok_away:
            ataque_home = np.mean(anotadas[home]) / liga_avg
            defensa_away = np.mean(permitidas[away]) / liga_avg
            ataque_away = np.mean(anotadas[away]) / liga_avg
            defensa_home = np.mean(permitidas[home]) / liga_avg
            lh = max(0.5, liga_avg * ataque_home * defensa_away)
            la = max(0.5, liga_avg * ataque_away * defensa_home)
            matriz_poisson = generar_matriz_poisson_carreras(lh, la)
            r_nb = dispersion.r_actual()
            matriz_nb = generar_matriz_nb_carreras(lh, la, r_nb)

            p_over_poisson = prob_over(matriz_poisson, g["over_under"])
            p_over_nb = prob_over(matriz_nb, g["over_under"])
            # El dataset solo trae UNA cuota de over/under (misma para ambos
            # lados, convención habitual de la época) -- se usa esa cuota
            # tanto para over como under como aproximación del mercado.
            ou_odds = g.get("over_under_odds")
            p_over_mkt, p_under_mkt = (
                mercado_2vias(ou_odds, ou_odds) if ou_odds is not None else (0.5, 0.5)
            )
            real_total = g["home_runs"] + g["away_runs"]
            fue_over = 1 if real_total > g["over_under"] else 0

            if g["season"] >= TEMPORADA_EVAL_MIN_ML_OU and real_total != g["over_under"]:
                registros_ou_poisson.append({
                    "p_modelo": p_over_poisson, "p_mercado": p_over_mkt, "y": fue_over,
                    "odds_over": ou_odds, "odds_under": ou_odds,
                })
                registros_ou_nb.append({
                    "p_modelo": p_over_nb, "p_mercado": p_over_mkt, "y": fue_over,
                    "odds_over": ou_odds, "odds_under": ou_odds,
                })

            if (g["season"] >= TEMPORADA_EVAL_MIN_RUNLINE and g["home_spread"] is not None
                    and g["home_spread_odds"] and g["away_spread_odds"]):
                p_home_cubre_poisson = prob_home_cubre_runline(matriz_poisson, g["home_spread"])
                p_home_cubre_nb = prob_home_cubre_runline(matriz_nb, g["home_spread"])
                p_home_cubre_mkt, _ = mercado_2vias(g["home_spread_odds"], g["away_spread_odds"])
                margen = g["home_runs"] - g["away_runs"]
                home_cubre = 1 if margen > -g["home_spread"] else 0
                registros_rl_poisson.append({
                    "season": g["season"], "p_modelo": p_home_cubre_poisson, "p_mercado": p_home_cubre_mkt, "y": home_cubre,
                    "home_spread_odds": g["home_spread_odds"], "away_spread_odds": g["away_spread_odds"],
                })
                registros_rl_nb.append({
                    "season": g["season"], "p_modelo": p_home_cubre_nb, "p_mercado": p_home_cubre_mkt, "y": home_cubre,
                    "home_spread_odds": g["home_spread_odds"], "away_spread_odds": g["away_spread_odds"],
                })

        # ---- Actualizar estado walk-forward (SIEMPRE después de predecir) ----
        elo_home_antes = elo[home]
        elo[home] = elo[home] + ELO_K * (home_gano - p_home_elo)
        elo[away] = elo[away] - ELO_K * (home_gano - p_home_elo)
        anotadas[home].append(g["home_runs"]); permitidas[home].append(g["away_runs"])
        anotadas[away].append(g["away_runs"]); permitidas[away].append(g["home_runs"])
        suma_carreras_liga += g["home_runs"] + g["away_runs"]
        n_equipos_juego_liga += 2
        dispersion.actualizar(float(g["home_runs"]))
        dispersion.actualizar(float(g["away_runs"]))

    print(f"\nBinomial Negativa -- r final (walk-forward, toda la muestra): {dispersion.r_actual():.1f}  "
          f"(r mas chico = mas sobredispersion respecto de Poisson; r->inf = Poisson puro)")
    return registros_ml, registros_ou_poisson, registros_ou_nb, registros_rl_poisson, registros_rl_nb


if __name__ == "__main__":
    ml, ou_p, ou_nb, rl_p, rl_nb = ejecutar()

    print("\n" + "=" * 70)
    print("MONEYLINE (Elo de equipo walk-forward, temporadas >= 2013)")
    print("=" * 70)
    resumen("Moneyline", [r["p_modelo"] for r in ml], [r["p_mercado"] for r in ml],
            [r["y"] for r in ml], [r["acierto_favorito"] for r in ml])

    print("\n" + "=" * 70)
    print("OVER/UNDER de carreras -- Poisson vs Binomial Negativa (temporadas >= 2013)")
    print("=" * 70)
    resumen("Over/Under (Poisson)", [r["p_modelo"] for r in ou_p], [r["p_mercado"] for r in ou_p],
            [r["y"] for r in ou_p])
    resumen("Over/Under (Binomial Neg.)", [r["p_modelo"] for r in ou_nb], [r["p_mercado"] for r in ou_nb],
            [r["y"] for r in ou_nb])

    print("\n" + "=" * 70)
    print("RUN LINE -- Poisson vs Binomial Negativa (± spread real, temporadas >= 2014)")
    print("=" * 70)
    resumen("Run line (Poisson)", [r["p_modelo"] for r in rl_p], [r["p_mercado"] for r in rl_p],
            [r["y"] for r in rl_p])
    resumen("Run line (Binomial Neg.)", [r["p_modelo"] for r in rl_nb], [r["p_mercado"] for r in rl_nb],
            [r["y"] for r in rl_nb])

    print("\n" + "=" * 70)
    print("ROI real siguiendo SIEMPRE el lado que el modelo favorece (stake=1u)")
    print("=" * 70)
    roi_ml = roi_siguiendo_al_modelo(ml, "home_ml", "away_ml")
    roi_ou_p = roi_siguiendo_al_modelo(ou_p, "odds_over", "odds_under")
    roi_ou_nb = roi_siguiendo_al_modelo(ou_nb, "odds_over", "odds_under")
    roi_rl_p = roi_siguiendo_al_modelo(rl_p, "home_spread_odds", "away_spread_odds")
    roi_rl_nb = roi_siguiendo_al_modelo(rl_nb, "home_spread_odds", "away_spread_odds")
    print(f"  Moneyline              : n={roi_ml['n']:6}  ROI={roi_ml['roi_pct']:+7.2f}%")
    print(f"  Over/Under (Poisson)   : n={roi_ou_p['n']:6}  ROI={roi_ou_p['roi_pct']:+7.2f}%")
    print(f"  Over/Under (Bin. Neg.) : n={roi_ou_nb['n']:6}  ROI={roi_ou_nb['roi_pct']:+7.2f}%")
    print(f"  Run line (Poisson)     : n={roi_rl_p['n']:6}  ROI={roi_rl_p['roi_pct']:+7.2f}%")
    print(f"  Run line (Bin. Neg.)   : n={roi_rl_nb['n']:6}  ROI={roi_rl_nb['roi_pct']:+7.2f}%")
