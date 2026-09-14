#!/usr/bin/env python3
"""
Modelo de NFL (Elo walk-forward + margen Normal) y validacion contra
mercado real, mismo espiritu que backtest_mlb.py pero para futbol
americano. A diferencia de MLB, la fuente historica (nflverse/nfldata,
gratis, sin API key) ya trae marcador real Y cuota de cierre real
(moneyline, spread, total) en el mismo CSV desde 1999 -- no hizo falta
ningun rodeo de Retrosheet/scraping para conseguir esto.

Fuente: https://github.com/nflverse/nfldata (data/games.csv), actualizado
por la comunidad nflverse despues de cada partido -- se puede volver a
descargar en cualquier momento para tener el estado al dia, no hace
falta cachear ni actualizar de forma incremental como con MLB.

IMPORTANTE -- convencion de signo de `spread_line` en este CSV: es el
margen de puntos ESPERADO del local (positivo = local favorito), al
reves de la convencion de casa de apuestas (donde el favorito lleva
signo negativo). Confirmado empiricamente contra home_moneyline/
away_moneyline (ver sesion de diagnostico). Por eso el local cubre si
`margen > spread_line` (sin el signo negado que usa MLB/SharpAPI en
vivo, que sigue la convencion de casa de apuestas de toda la vida) --
ver `home_cubre_spread_line()` mas abajo. Cuando se conecte a cuotas
EN VIVO de SharpAPI (nfl_live_tracking.py), la convencion vuelve a ser
la de casa de apuestas normal, igual que run line de MLB.

Uso:
    python backtest_nfl.py            # descarga, calcula Elo, valida vs mercado real
"""
import io
from math import erf, sqrt

import numpy as np
import requests

GAMES_CSV_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

ELO_INICIAL = 1500.0
ELO_K = 20.0            # constante historica de Elo de NFL (FiveThirtyEight)
HOME_ADV_ELO = 48.0     # idem -- ventaja de local en puntos de Elo (FiveThirtyEight)
PUNTOS_POR_ELO = 25.0   # idem -- factor de conversion elo_diff -> margen de puntos esperado
ROLLING_N = 17          # partidos para tasa de anotacion/permitidos rolling (~1 temporada)
MIN_ROLLING_PARA_CONFIAR = 8


def _implicita(odds: float) -> float:
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def mercado_2vias(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Probabilidades implicitas de un mercado a 2 vias, con el margen de
    la casa (vig) quitado."""
    pa, pb = _implicita(odds_a), _implicita(odds_b)
    total = pa + pb
    return pa / total, pb / total


def prob_elo_local(elo_home: float, elo_away: float) -> float:
    return 1.0 / (1.0 + 10 ** (-((elo_home + HOME_ADV_ELO - elo_away) / 400.0)))


def norm_cdf(x: float, loc: float = 0.0, scale: float = 1.0) -> float:
    return 0.5 * (1.0 + erf((x - loc) / (scale * sqrt(2.0))))


def descargar_partidos() -> list[dict]:
    """Trae el CSV completo (1999-presente) directo de GitHub -- gratis,
    sin API key, se actualiza solo despues de cada partido real. No se
    cachea a disco: es liviano (~2MB) y siempre conviene la version mas
    fresca en vez de arrastrar un archivo viejo."""
    import csv
    r = requests.get(GAMES_CSV_URL, timeout=30)
    r.raise_for_status()
    return list(csv.DictReader(io.StringIO(r.text)))


class DispersionResiduales:
    """Walk-forward (Welford) de la desviacion estandar de un residuo
    (margen real - margen esperado, o total real - total esperado) --
    mismo mecanismo que DispersionCarreras en backtest_mlb.py pero para
    una Normal en vez de una Binomial Negativa."""

    def __init__(self, sigma_inicial: float):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.sigma_inicial = sigma_inicial

    def actualizar(self, residuo: float) -> None:
        self.n += 1
        delta = residuo - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (residuo - self.mean)

    def sigma_actual(self) -> float:
        if self.n < 30:
            return self.sigma_inicial
        return sqrt(self.m2 / self.n)


def construir_estado(partidos: list[dict]) -> dict:
    """Walk-forward sobre TODOS los partidos jugados (con marcador real),
    en orden cronologico real (por `gameday`, no por season/week -- los
    playoffs resetean el numero de semana). Devuelve el estado final:
    Elo de cada equipo, rachas rolling de puntos anotados/permitidos, y
    la dispersion (sigma) de margen y de total, todos calculados sin
    mirar el futuro."""
    jugados = [p for p in partidos if p.get("home_score")]
    jugados.sort(key=lambda p: (p["gameday"], p["game_id"]))

    from collections import defaultdict, deque
    elo = defaultdict(lambda: ELO_INICIAL)
    anotados = defaultdict(lambda: deque(maxlen=ROLLING_N))
    permitidos = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    disp_margen = DispersionResiduales(sigma_inicial=13.5)  # ~sigma historico real de NFL
    disp_total = DispersionResiduales(sigma_inicial=10.0)

    for p in jugados:
        home, away = p["home_team"], p["away_team"]
        hs, aws = float(p["home_score"]), float(p["away_score"])
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 22.0

        # Prediccion PRE-partido (con el estado tal como estaba antes de
        # este resultado) -- asi el residuo walk-forward no mira el futuro.
        p_home = prob_elo_local(elo[home], elo[away])
        margen_esp = (elo[home] + HOME_ADV_ELO - elo[away]) / PUNTOS_POR_ELO
        if len(anotados[home]) >= MIN_ROLLING_PARA_CONFIAR and len(anotados[away]) >= MIN_ROLLING_PARA_CONFIAR:
            ataque_home = np.mean(anotados[home]) / liga_avg
            defensa_away = np.mean(permitidos[away]) / liga_avg
            ataque_away = np.mean(anotados[away]) / liga_avg
            defensa_home = np.mean(permitidos[home]) / liga_avg
            total_esp = liga_avg * (ataque_home * defensa_away + ataque_away * defensa_home)
        else:
            total_esp = 2 * liga_avg

        margen_real = hs - aws
        disp_margen.actualizar(margen_real - margen_esp)
        disp_total.actualizar((hs + aws) - total_esp)

        # Actualizar Elo
        home_gano = 1.0 if hs > aws else 0.0
        elo[home] += ELO_K * (home_gano - p_home)
        elo[away] -= ELO_K * (home_gano - p_home)

        # Actualizar rachas rolling y promedio de liga
        anotados[home].append(hs); permitidos[home].append(aws)
        anotados[away].append(aws); permitidos[away].append(hs)
        suma_liga += hs + aws
        n_juego_liga += 2

    return {
        "elo": dict(elo),
        "anotados": {k: list(v) for k, v in anotados.items()},
        "permitidos": {k: list(v) for k, v in permitidos.items()},
        "liga_avg": suma_liga / n_juego_liga,
        "sigma_margen": disp_margen.sigma_actual(),
        "sigma_total": disp_total.sigma_actual(),
    }


def predecir_margen(estado: dict, home: str, away: str) -> float:
    """Margen de puntos esperado (home - away) segun el Elo del estado."""
    elo = estado["elo"]
    e_home = elo.get(home, ELO_INICIAL)
    e_away = elo.get(away, ELO_INICIAL)
    return (e_home + HOME_ADV_ELO - e_away) / PUNTOS_POR_ELO


def predecir_total(estado: dict, home: str, away: str) -> float:
    """Total de puntos esperado (home + away) segun ataque/defensa rolling."""
    liga_avg = estado["liga_avg"]
    anotados = estado["anotados"]
    permitidos = estado["permitidos"]
    ah = anotados.get(home, [])
    aa = anotados.get(away, [])
    ph = permitidos.get(home, [])
    pa = permitidos.get(away, [])
    if len(ah) < MIN_ROLLING_PARA_CONFIAR or len(aa) < MIN_ROLLING_PARA_CONFIAR:
        return 2 * liga_avg
    ataque_home = np.mean(ah) / liga_avg
    defensa_away = np.mean(pa) / liga_avg
    ataque_away = np.mean(aa) / liga_avg
    defensa_home = np.mean(ph) / liga_avg
    return liga_avg * (ataque_home * defensa_away + ataque_away * defensa_home)


def prob_home_cubre_spread(estado: dict, home: str, away: str, home_spread: float) -> float:
    """P(local cubre `home_spread`), convencion de CASA DE APUESTAS
    (negativo = local favorito) -- la misma que usa SharpAPI en vivo y
    que ya usaba MLB run line. NO es la convencion de `spread_line` del
    CSV historico (ver docstring del modulo)."""
    mu = predecir_margen(estado, home, away)
    sigma = estado["sigma_margen"]
    return float(1.0 - norm_cdf(-home_spread, loc=mu, scale=sigma))


def prob_home_gana(estado: dict, home: str, away: str) -> float:
    return prob_home_cubre_spread(estado, home, away, 0.0)


def prob_over(estado: dict, home: str, away: str, linea_total: float) -> float:
    mu = predecir_total(estado, home, away)
    sigma = estado["sigma_total"]
    return float(1.0 - norm_cdf(linea_total, loc=mu, scale=sigma))


def home_cubre_spread_line(margen: float, spread_line: float) -> bool:
    """Cover segun la convencion de `spread_line` del CSV historico
    (positivo = local favorito) -- ver docstring del modulo."""
    return margen > spread_line


# ── Validacion walk-forward vs mercado real (una sola pasada, no por rondas
# como en MLB -- acá el dataset YA trae cuota real separada de cada lado
# desde el principio, no hizo falta ningun rodeo para conseguirla) ─────────

def _validar_mercado(partidos: list[dict]) -> None:
    jugados = [p for p in partidos if p.get("home_score")]
    jugados.sort(key=lambda p: (p["gameday"], p["game_id"]))

    from collections import defaultdict, deque
    elo = defaultdict(lambda: ELO_INICIAL)
    anotados = defaultdict(lambda: deque(maxlen=ROLLING_N))
    permitidos = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    disp_margen = DispersionResiduales(sigma_inicial=13.5)
    disp_total = DispersionResiduales(sigma_inicial=10.0)

    filas_ml, filas_spread, filas_total = [], [], []

    for p in jugados:
        home, away = p["home_team"], p["away_team"]
        hs, aws = float(p["home_score"]), float(p["away_score"])
        liga_avg = (suma_liga / n_juego_liga) if n_juego_liga else 22.0

        p_home_modelo = prob_elo_local(elo[home], elo[away])
        margen_esp = (elo[home] + HOME_ADV_ELO - elo[away]) / PUNTOS_POR_ELO
        sigma_m = disp_margen.sigma_actual()
        if len(anotados[home]) >= MIN_ROLLING_PARA_CONFIAR and len(anotados[away]) >= MIN_ROLLING_PARA_CONFIAR:
            ataque_home = np.mean(anotados[home]) / liga_avg
            defensa_away = np.mean(permitidos[away]) / liga_avg
            ataque_away = np.mean(anotados[away]) / liga_avg
            defensa_home = np.mean(permitidos[home]) / liga_avg
            total_esp = liga_avg * (ataque_home * defensa_away + ataque_away * defensa_home)
        else:
            total_esp = 2 * liga_avg
        sigma_t = disp_total.sigma_actual()

        home_gano = hs > aws
        margen_real = hs - aws

        # -- moneyline --
        if p.get("home_moneyline") and p.get("away_moneyline"):
            p_mkt_home, _ = mercado_2vias(float(p["home_moneyline"]), float(p["away_moneyline"]))
            filas_ml.append((p_home_modelo, p_mkt_home, home_gano))

        # -- spread (point_spread real, convencion spread_line del CSV) --
        if p.get("spread_line") and p.get("home_spread_odds") and p.get("away_spread_odds"):
            sl = float(p["spread_line"])
            p_modelo_home_cubre = float(1.0 - norm_cdf(sl, loc=margen_esp, scale=sigma_m))
            p_mkt_home_cubre, _ = mercado_2vias(float(p["home_spread_odds"]), float(p["away_spread_odds"]))
            home_cubre = home_cubre_spread_line(margen_real, sl)
            filas_spread.append((p_modelo_home_cubre, p_mkt_home_cubre, home_cubre))

        # -- total --
        if p.get("total_line") and p.get("over_odds") and p.get("under_odds"):
            tl = float(p["total_line"])
            p_modelo_over = float(1.0 - norm_cdf(tl, loc=total_esp, scale=sigma_t))
            p_mkt_over, _ = mercado_2vias(float(p["over_odds"]), float(p["under_odds"]))
            over_real = (hs + aws) > tl
            filas_total.append((p_modelo_over, p_mkt_over, over_real))

        # actualizar estado (despues de registrar la fila de validacion)
        disp_margen.actualizar(margen_real - margen_esp)
        disp_total.actualizar((hs + aws) - total_esp)
        elo[home] += ELO_K * ((1.0 if home_gano else 0.0) - p_home_modelo)
        elo[away] -= ELO_K * ((1.0 if home_gano else 0.0) - p_home_modelo)
        anotados[home].append(hs); permitidos[home].append(aws)
        anotados[away].append(aws); permitidos[away].append(hs)
        suma_liga += hs + aws
        n_juego_liga += 2

    def _reporte(nombre: str, filas: list[tuple[float, float, bool]]) -> None:
        if not filas:
            print(f"{nombre}: sin datos"); return
        n = len(filas)
        acc_m = sum(1 for pm, _, y in filas if (pm > 0.5) == y) / n
        acc_k = sum(1 for _, pk, y in filas if (pk > 0.5) == y) / n
        brier_m = sum((pm - (1.0 if y else 0.0)) ** 2 for pm, _, y in filas) / n
        brier_k = sum((pk - (1.0 if y else 0.0)) ** 2 for _, pk, y in filas) / n
        print(f"\n{nombre} (n={n})")
        print(f"  Modelo (Elo/margen):  accuracy={100*acc_m:.2f}%  Brier={brier_m:.4f}")
        print(f"  Mercado (vig-removed): accuracy={100*acc_k:.2f}%  Brier={brier_k:.4f}")

    _reporte("Moneyline", filas_ml)
    _reporte("Spread", filas_spread)
    _reporte("Total (over/under)", filas_total)


if __name__ == "__main__":
    print("Descargando historico NFL (nflverse, gratis, sin API key)...")
    partidos = descargar_partidos()
    jugados = [p for p in partidos if p.get("home_score")]
    print(f"{len(partidos)} partidos totales en el CSV, {len(jugados)} ya jugados con marcador real.")
    print("\nValidando modelo Elo/margen Normal walk-forward contra mercado real (vig-removed)...")
    _validar_mercado(partidos)
