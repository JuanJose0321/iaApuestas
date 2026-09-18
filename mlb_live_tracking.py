#!/usr/bin/env python3
"""
Seguimiento en vivo del blend de run line (30% modelo Binomial Negativa /
70% mercado, ver mlb_diagnostico_y_diseño.md Ronda 3) contra partidos
reales de la temporada en curso -- sin tocar plata real ni mostrarle nada
al usuario. El objetivo es acumular evidencia reciente (2026 en adelante)
con el tiempo, ya que no se encontró ninguna fuente gratuita de cuotas
históricas 2022+ (ver Ronda 4).

Arquitectura (ver detalle en el diagnóstico):
  1. `estado_desde_retrosheet()` -- reconstruye el Elo de equipo y las
     tasas de anotación rolling walk-forward sobre TODO Retrosheet
     2011-2025 (gratis, sin API key, mismo mecanismo que backtest_mlb.py)
     para tener un estado de "fuerza actual" de cada equipo, actualizado
     hasta el final de 2025. Esto reemplaza al burn-in del backtest --
     no hace falta esperar 2 temporadas para calentar el modelo en vivo.
  2. `obtener_resultados_mlb(fecha)` -- resultados reales del día, MLB
     Stats API (statsapi.mlb.com), gratis, oficial, sin API key.
     CONFIRMADO FUNCIONANDO en este mismo pase.
  3. `obtener_cuotas_run_line(fecha)` -- **stub, pendiente de decisión**.
     No se encontró ninguna fuente de cuotas en vivo confirmada como
     gratis con run line incluido (ver Ronda 4, Paso 1): The Odds API
     explícitamente deja spreads/run line afuera del plan gratis; otras
     (SportsGameOdds, RapidOddsAPI, SharpAPI) dicen tener plan gratis con
     run line pero no se pudo confirmar sin crear una cuenta -- crear una
     cuenta de terceros es una decisión que le corresponde al usuario
     (queda su email/ToS de por medio). Esta función es la única pieza
     que falta conectar: recibe una fecha y debe devolver, por partido,
     el spread de local y las cuotas de cada lado. Mientras tanto se
     puede cargar a mano (ver `cuotas_manuales` en `main()`).
  4. `registrar_predicciones(fecha, cuotas)` -- combina 1+3, calcula la
     predicción del blend para cada partido del día y la guarda en
     `data/mlb_live_predictions.jsonl` (append-only, no se pisa nada).
  5. `reconciliar()` -- para cada predicción ya guardada cuyo partido
     terminó, busca el resultado real (paso 2) y completa el acierto.
  6. `resumen()` -- accuracy/Brier acumulados hasta ahora, con el mismo
     aviso de siempre: con pocos partidos el intervalo de confianza es
     enorme, no sacar conclusiones hasta tener una muestra decente
     (varias docenas de partidos, idealmente cientos).

Nada de esto se conecta a `apuestas` ni a la UI -- el log vive en un
JSONL aparte, separado de cualquier tabla de producción.

Uso:
    python mlb_live_tracking.py estado          # recalcula y guarda el estado
    python mlb_live_tracking.py reconciliar      # completa resultados reales
    python mlb_live_tracking.py resumen          # accuracy/Brier acumulados
"""
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
import backtest_mlb_pitcher as bmp  # reutiliza el downloader/parser de Retrosheet

REPO = Path(__file__).resolve().parent
ESTADO_PATH = REPO / "data" / "mlb_live_state.json"
LOG_PATH = REPO / "data" / "mlb_live_predictions.jsonl"
LOG_PATH_MONEYLINE = REPO / "data" / "mlb_live_predictions_moneyline.jsonl"
LOG_PATH_TOTALES = REPO / "data" / "mlb_live_predictions_totales.jsonl"
LOG_PATH_PRIMERA = REPO / "data" / "mlb_live_predictions_primera_entrada.jsonl"
PESO_MODELO = 0.30  # fijo -- el mismo que se validó en la Ronda 3, no se reajusta.
# NOTA: esa validación fue solo para run line. El pipeline de moneyline
# (mas abajo) reusa el mismo peso por consistencia, pero no está probado
# ahi todavia -- por eso se trackea en un log aparte (LOG_PATH_MONEYLINE)
# con su propio accuracy/Brier, en vez de asumir que funciona igual.

# Nombre completo (como lo da MLB Stats API / la mayoría de las odds APIs)
# -> código Retrosheet de 3 letras, consistente con backtest_mlb_pitcher.py
NOMBRE_A_CODIGO_RETROSHEET = {
    "Los Angeles Angels": "ANA", "Houston Astros": "HOU", "Athletics": "OAK",
    "Oakland Athletics": "OAK", "Toronto Blue Jays": "TOR", "Atlanta Braves": "ATL",
    "Milwaukee Brewers": "MIL", "Chicago Cubs": "CHN", "St. Louis Cardinals": "SLN",
    "Arizona Diamondbacks": "ARI", "Los Angeles Dodgers": "LAN",
    "Cleveland Guardians": "CLE", "Cleveland Indians": "CLE", "Kansas City Royals": "KCA",
    "Seattle Mariners": "SEA", "Miami Marlins": "MIA", "New York Mets": "NYN",
    "Washington Nationals": "WAS", "Baltimore Orioles": "BAL",
    "Philadelphia Phillies": "PHI", "Pittsburgh Pirates": "PIT",
    "Texas Rangers": "TEX", "Boston Red Sox": "BOS", "Cincinnati Reds": "CIN",
    "Colorado Rockies": "COL", "San Diego Padres": "SDN", "San Francisco Giants": "SFN",
    "Tampa Bay Rays": "TBA", "Detroit Tigers": "DET", "Minnesota Twins": "MIN",
    "Chicago White Sox": "CHA", "New York Yankees": "NYA",
}

# Abreviatura de SharpAPI (endpoint /teams, confirmado con llamada real) ->
# código Retrosheet. Difieren en varios equipos (SharpAPI usa las
# abreviaturas "de TV", no las de Retrosheet): CHC/CWS/KC/LAA/LAD/NYM/NYY/
# SD/SF/STL/TB.
SHARPAPI_ABBR_A_CODIGO_RETROSHEET = {
    "ARI": "ARI", "OAK": "OAK", "ATL": "ATL", "BAL": "BAL", "BOS": "BOS",
    "CHC": "CHN", "CWS": "CHA", "CIN": "CIN", "CLE": "CLE", "COL": "COL",
    "DET": "DET", "HOU": "HOU", "KC": "KCA", "LAA": "ANA", "LAD": "LAN",
    "MIA": "MIA", "MIL": "MIL", "MIN": "MIN", "NYM": "NYN", "NYY": "NYA",
    "PHI": "PHI", "PIT": "PIT", "SD": "SDN", "SF": "SFN", "SEA": "SEA",
    "STL": "SLN", "TB": "TBA", "TEX": "TEX", "TOR": "TOR", "WAS": "WAS",
}

SHARPAPI_BASE_URL = "https://api.sharpapi.io/api/v1"
SHARPAPI_RATE_LIMIT_SLEEP_S = 5.5  # 12 req/min permitido -> ~1 cada 5s, con margen

# Import tardio (no al inicio del archivo): backtest_mlb_primera_entrada
# hace `from mlb_live_tracking import NOMBRE_A_CODIGO_RETROSHEET`, que ya
# necesita ese diccionario definido -- importarlo antes de este punto
# genera un import circular fragil (funciona por accidente si este
# archivo se corre como __main__, pero rompe si se importa como modulo).
import backtest_mlb_primera_entrada as bpe


def _sharpapi_key() -> str:
    env_path = REPO / ".env"
    if env_path.exists():
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("SHARPAPI_API_KEY="):
                    return line.strip().split("=", 1)[1]
    raise RuntimeError("Falta SHARPAPI_API_KEY en .env")


def estado_desde_retrosheet() -> dict:
    """Replica el walk-forward de Elo de equipo + tasas de anotacion de
    backtest_mlb.py, pero sobre resultados REALES de Retrosheet
    (2011-2025, sin cuotas) -- da un estado de fuerza de cada equipo
    actualizado a hoy, sin depender de que el dataset de cuotas llegue a
    la temporada actual (no llega, ver Ronda 1/2)."""
    partidos = bmp.cargar_todas_las_temporadas()
    elo = defaultdict(lambda: bm.ELO_INICIAL)
    anotadas = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
    permitidas = defaultdict(lambda: deque(maxlen=bm.ROLLING_N))
    suma_liga, n_juego_liga = 0.0, 0
    dispersion = bm.DispersionCarreras()

    for g in partidos:
        home, away = g["home_code"], g["away_code"]
        p_home = bm.prob_elo_local(elo[home], elo[away])
        home_gano = 1 if g["home_score"] > g["away_score"] else 0
        elo[home] += bm.ELO_K * (home_gano - p_home)
        elo[away] -= bm.ELO_K * (home_gano - p_home)
        anotadas[home].append(g["home_score"]); permitidas[home].append(g["away_score"])
        anotadas[away].append(g["away_score"]); permitidas[away].append(g["home_score"])
        suma_liga += g["home_score"] + g["away_score"]
        n_juego_liga += 2
        dispersion.actualizar(float(g["home_score"]))
        dispersion.actualizar(float(g["away_score"]))

    estado = {
        "elo": dict(elo),
        "anotadas": {k: list(v) for k, v in anotadas.items()},
        "permitidas": {k: list(v) for k, v in permitidas.items()},
        "liga_avg": suma_liga / n_juego_liga,
        "r_nb": dispersion.r_actual(),
        "hasta_temporada": bmp.SEASONS[-1],
        # Agregados internos (prefijo "_") necesarios para poder seguir
        # actualizando liga_avg/r_nb de forma incremental sin recalcular
        # desde cero -- ver actualizar_estado_con_dia().
        "_suma_liga": suma_liga,
        "_n_juego_liga": n_juego_liga,
        "_dispersion": {"n": dispersion.n, "mean": dispersion.mean, "m2": dispersion.m2},
        "partidos_incorporados": [],
    }
    ESTADO_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ESTADO_PATH, "w", encoding="utf-8") as f:
        json.dump(estado, f)
    print(f"Estado guardado en {ESTADO_PATH} -- Elo de {len(estado['elo'])} equipos, "
          f"calculado sobre Retrosheet hasta temporada {estado['hasta_temporada']}.")
    return estado


def actualizar_estado_con_dia(estado: dict, fecha: str) -> int:
    """Incorpora al estado (Elo + rachas rolling + liga_avg + parametro r
    de la Binomial Negativa) los partidos de `fecha` que YA TERMINARON
    segun la MLB Stats API -- mismo mecanismo walk-forward que
    estado_desde_retrosheet(), pero partido a partido sobre la temporada
    en curso (que Retrosheet todavia no publica). Esto hace que el modelo
    "aprenda" con la temporada 2026 en vez de quedarse congelado en el
    ultimo dato de Retrosheet (fin de 2025).

    Idempotente por partido (estado['partidos_incorporados']), no por
    fecha completa -- un dia con partidos pospuestos/suspendidos no
    bloquea incorporar los que si terminaron. Guarda el estado actualizado
    en disco solo si incorporo algo nuevo. Devuelve cuantos partidos
    nuevos se incorporaron."""
    incorporados = set(estado.setdefault("partidos_incorporados", []))
    resultados = obtener_resultados_mlb(fecha)
    if not resultados:
        return 0

    disp_estado = estado.setdefault("_dispersion", {"n": 0, "mean": 0.0, "m2": 0.0})
    disp = bm.DispersionCarreras()
    disp.n, disp.mean, disp.m2 = disp_estado["n"], disp_estado["mean"], disp_estado["m2"]
    suma_liga = estado.get("_suma_liga", estado["liga_avg"])
    n_juego_liga = estado.get("_n_juego_liga", 1)
    elo = estado["elo"]
    anotadas = estado["anotadas"]
    permitidas = estado["permitidas"]

    nuevos = 0
    for (hc, ac), r in resultados.items():
        if not r["final"]:
            continue
        game_id = f"{fecha}_{hc}_{ac}"
        if game_id in incorporados:
            continue
        hs, aws = r["home_score"], r["away_score"]
        elo.setdefault(hc, bm.ELO_INICIAL)
        elo.setdefault(ac, bm.ELO_INICIAL)
        p_home = bm.prob_elo_local(elo[hc], elo[ac])
        home_gano = 1 if hs > aws else 0
        elo[hc] = elo[hc] + bm.ELO_K * (home_gano - p_home)
        elo[ac] = elo[ac] - bm.ELO_K * (home_gano - p_home)

        anotadas.setdefault(hc, []); permitidas.setdefault(hc, [])
        anotadas.setdefault(ac, []); permitidas.setdefault(ac, [])
        anotadas[hc] = (anotadas[hc] + [hs])[-bm.ROLLING_N:]
        permitidas[hc] = (permitidas[hc] + [aws])[-bm.ROLLING_N:]
        anotadas[ac] = (anotadas[ac] + [aws])[-bm.ROLLING_N:]
        permitidas[ac] = (permitidas[ac] + [hs])[-bm.ROLLING_N:]

        suma_liga += hs + aws
        n_juego_liga += 2
        disp.actualizar(float(hs))
        disp.actualizar(float(aws))
        incorporados.add(game_id)
        nuevos += 1

    if nuevos:
        estado["liga_avg"] = suma_liga / n_juego_liga
        estado["r_nb"] = disp.r_actual()
        estado["_suma_liga"] = suma_liga
        estado["_n_juego_liga"] = n_juego_liga
        estado["_dispersion"] = {"n": disp.n, "mean": disp.mean, "m2": disp.m2}
        estado["partidos_incorporados"] = sorted(incorporados)
        with open(ESTADO_PATH, "w", encoding="utf-8") as f:
            json.dump(estado, f)
        print(f"Estado actualizado con {nuevos} partidos reales de {fecha} "
              f"(liga_avg={estado['liga_avg']:.3f}, r_nb={estado['r_nb']:.1f}).")
    return nuevos


def cargar_estado() -> dict:
    if not ESTADO_PATH.exists():
        print("No hay estado guardado todavia -- corriendo estado_desde_retrosheet() primero.")
        return estado_desde_retrosheet()
    with open(ESTADO_PATH, encoding="utf-8") as f:
        return json.load(f)


def obtener_resultados_mlb(fecha: str) -> dict:
    """fecha: 'YYYY-MM-DD'. Devuelve {(home_code, away_code): (home_score, away_score, status)}
    usando la MLB Stats API (gratis, oficial, sin API key -- confirmado
    funcionando: statsapi.mlb.com/api/v1/schedule)."""
    r = requests.get("https://statsapi.mlb.com/api/v1/schedule",
                      params={"sportId": 1, "date": fecha}, timeout=15)
    r.raise_for_status()
    data = r.json()
    out = {}
    for fecha_bloque in data.get("dates", []):
        for game in fecha_bloque["games"]:
            home_name = game["teams"]["home"]["team"]["name"]
            away_name = game["teams"]["away"]["team"]["name"]
            hc = NOMBRE_A_CODIGO_RETROSHEET.get(home_name)
            ac = NOMBRE_A_CODIGO_RETROSHEET.get(away_name)
            if hc is None or ac is None:
                continue
            estado_juego = game["status"]["detailedState"]
            hs = game["teams"]["home"].get("score")
            aws = game["teams"]["away"].get("score")
            out[(hc, ac)] = {"home_score": hs, "away_score": aws,
                              "status": estado_juego, "final": estado_juego == "Final"}
    return out


def _obtener_registros_sharpapi(fecha: str, market: str, liga: str = "mlb") -> dict:
    """Pagina el endpoint /odds de SharpAPI (api.sharpapi.io, plan gratis:
    12 req/min, 2 casas de apuestas -- confirmado con llamada real, no
    solo documentacion, ver Ronda 5 de mlb_diagnostico_y_diseño.md) para
    `market` en la liga `liga` (código de SharpAPI, "mlb" para beisbol o
    p.ej. "england_-_premier_league" para soccer -- ver
    futbol_live_tracking.py), filtra a `fecha` (YYYY-MM-DD) y agrupa por
    evento. Pagina con el limite maximo real del endpoint (200,
    confirmado por el warning que devuelve la API si se pide mas) y
    respeta el rate limit con una pausa entre paginas.

    Devuelve {event_id: [registros de ese evento]}."""
    import re
    import time

    key = _sharpapi_key()
    headers = {"X-API-Key": key}
    registros = []
    cursor = None
    while True:
        params = {"league": liga, "market": market, "limit": 200}
        if cursor:
            params["cursor"] = cursor
        r = requests.get(f"{SHARPAPI_BASE_URL}/odds", headers=headers, params=params, timeout=20)
        r.raise_for_status()
        data = r.json()
        registros.extend(data.get("data", []))
        pag = data.get("pagination", {})
        if not pag.get("has_more"):
            break
        cursor = pag.get("next_cursor")
        if not cursor:
            break
        time.sleep(SHARPAPI_RATE_LIMIT_SLEEP_S)

    # filtra a la fecha pedida (viene codificada en event_id, ej.
    # "mlb_tigers_twins_2026-09-09_b2" -- mas confiable que parsear
    # event_start_time en UTC, que puede cruzar el dia para partidos
    # nocturnos de la costa oeste)
    m_fecha = re.compile(re.escape(fecha))
    por_evento = defaultdict(list)
    for rec in registros:
        if rec.get("market_type") != market or not rec.get("is_main_line"):
            continue
        if not m_fecha.search(rec.get("event_id", "")):
            continue
        por_evento[rec["event_id"]].append(rec)
    return por_evento


def _elegir_libro(recs: list[dict]) -> tuple[str | None, dict | None, dict | None]:
    """De los registros de un mismo evento, elige UN sportsbook (fanduel
    si esta, si no draftkings) para ser consistente con la metodologia
    del dataset historico (una sola cuota de cierre por partido, no un
    promedio). Devuelve (sportsbook, registro_home, registro_away)."""
    libro_elegido = None
    for libro_pref in ("fanduel", "draftkings"):
        if any(x["sportsbook"] == libro_pref for x in recs):
            libro_elegido = libro_pref
            break
    if libro_elegido is None:
        return None, None, None
    del_libro = [x for x in recs if x["sportsbook"] == libro_elegido]
    # algunos registros (visto en tenis ATP) no traen "team_side" -- cae a
    # "selection_type", que trae el mismo valor "home"/"away" cuando existe
    home_rec = next((x for x in del_libro if x.get("team_side", x.get("selection_type")) == "home"), None)
    away_rec = next((x for x in del_libro if x.get("team_side", x.get("selection_type")) == "away"), None)
    return libro_elegido, home_rec, away_rec


def obtener_cuotas_run_line(fecha: str) -> dict:
    """Cuotas de run line (main line, -1.5/+1.5) de MLB para `fecha`.
    Devuelve {(home_code, away_code): {"home_spread", "home_spread_odds",
    "away_spread_odds", "sportsbook"}}."""
    por_evento = _obtener_registros_sharpapi(fecha, "run_line")
    cuotas = {}
    for event_id, recs in por_evento.items():
        home_abbr = recs[0]["home"]["abbreviation"]
        away_abbr = recs[0]["away"]["abbreviation"]
        hc = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(home_abbr)
        ac = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(away_abbr)
        if hc is None or ac is None:
            print(f"  abreviatura sin mapear ({home_abbr}/{away_abbr}), salteando {event_id}")
            continue
        libro_elegido, home_rec, away_rec = _elegir_libro(recs)
        if home_rec is None or away_rec is None:
            continue
        cuotas[(hc, ac)] = {
            "home_spread": home_rec["line"],
            "home_spread_odds": home_rec["odds_american"],
            "away_spread_odds": away_rec["odds_american"],
            "sportsbook": libro_elegido,
        }
    return cuotas


def obtener_cuotas_moneyline(fecha: str) -> dict:
    """Cuotas de moneyline (ganador del partido a secas, sin spread) de
    MLB para `fecha`, mismo mecanismo que `obtener_cuotas_run_line`.
    Devuelve {(home_code, away_code): {"home_odds", "away_odds",
    "sportsbook"}}."""
    por_evento = _obtener_registros_sharpapi(fecha, "moneyline")
    cuotas = {}
    for event_id, recs in por_evento.items():
        home_abbr = recs[0]["home"]["abbreviation"]
        away_abbr = recs[0]["away"]["abbreviation"]
        hc = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(home_abbr)
        ac = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(away_abbr)
        if hc is None or ac is None:
            print(f"  abreviatura sin mapear ({home_abbr}/{away_abbr}), salteando {event_id}")
            continue
        libro_elegido, home_rec, away_rec = _elegir_libro(recs)
        if home_rec is None or away_rec is None:
            continue
        cuotas[(hc, ac)] = {
            "home_odds": home_rec["odds_american"],
            "away_odds": away_rec["odds_american"],
            "sportsbook": libro_elegido,
        }
    return cuotas


def _matriz_carreras(estado: dict, home_code: str, away_code: str):
    """Matriz conjunta Binomial Negativa P(carreras_home=i, carreras_away=j),
    walk-forward sobre el estado ya calculado. Compartida por predecir()
    (run line/moneyline, mira la diferencia) y predecir_total() (totales,
    mira la suma) -- mismo lambda de carreras esperadas para los tres
    mercados, la única diferencia es qué se hace con la matriz despues."""
    liga_avg = estado["liga_avg"]
    anotadas_h = estado["anotadas"].get(home_code, [])
    permitidas_h = estado["permitidas"].get(home_code, [])
    anotadas_a = estado["anotadas"].get(away_code, [])
    permitidas_a = estado["permitidas"].get(away_code, [])
    if len(anotadas_h) < bm.MIN_ROLLING_PARA_CONFIAR or len(anotadas_a) < bm.MIN_ROLLING_PARA_CONFIAR:
        raise ValueError(f"Sin suficiente historial rolling para {home_code}/{away_code}")
    import numpy as np
    ataque_home = np.mean(anotadas_h) / liga_avg
    defensa_away = np.mean(permitidas_a) / liga_avg
    ataque_away = np.mean(anotadas_a) / liga_avg
    defensa_home = np.mean(permitidas_h) / liga_avg
    lh = max(0.5, liga_avg * ataque_home * defensa_away)
    la = max(0.5, liga_avg * ataque_away * defensa_home)
    return bm.generar_matriz_nb_carreras(lh, la, estado["r_nb"])


def _elegir_libro_totales(recs: list[dict]) -> tuple[str | None, dict | None, dict | None]:
    """Igual que _elegir_libro() pero para el mercado de totales, que no
    tiene team_side (over/under es del partido, no de un equipo) -- separa
    por selection_type ("over"/"under") en vez de home/away."""
    libro_elegido = None
    for libro_pref in ("fanduel", "draftkings"):
        if any(x["sportsbook"] == libro_pref for x in recs):
            libro_elegido = libro_pref
            break
    if libro_elegido is None:
        return None, None, None
    del_libro = [x for x in recs if x["sportsbook"] == libro_elegido]
    over_rec = next((x for x in del_libro if x["selection_type"] == "over"), None)
    under_rec = next((x for x in del_libro if x["selection_type"] == "under"), None)
    return libro_elegido, over_rec, under_rec


def obtener_cuotas_totales(fecha: str) -> dict:
    """Cuotas de total de carreras (over/under combinado del partido,
    main line) de MLB para `fecha`, mismo mecanismo que
    obtener_cuotas_run_line/moneyline. El market_type real de SharpAPI
    para esto es "total_runs" -- confirmado con llamada real: "totals" no
    devuelve nada y "total" devuelve "team_total" (el total de UN equipo,
    no el del partido), un error facil de cometer sin probar contra la
    API de verdad.
    Devuelve {(home_code, away_code): {"total_line", "over_odds",
    "under_odds", "sportsbook"}}."""
    por_evento = _obtener_registros_sharpapi(fecha, "total_runs")
    cuotas = {}
    for event_id, recs in por_evento.items():
        home_abbr = recs[0]["home"]["abbreviation"]
        away_abbr = recs[0]["away"]["abbreviation"]
        hc = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(home_abbr)
        ac = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(away_abbr)
        if hc is None or ac is None:
            print(f"  abreviatura sin mapear ({home_abbr}/{away_abbr}), salteando {event_id}")
            continue
        libro_elegido, over_rec, under_rec = _elegir_libro_totales(recs)
        if over_rec is None or under_rec is None:
            continue
        cuotas[(hc, ac)] = {
            "total_line": over_rec["line"],
            "over_odds": over_rec["odds_american"],
            "under_odds": under_rec["odds_american"],
            "sportsbook": libro_elegido,
        }
    return cuotas


def obtener_cuotas_primera_entrada(fecha: str) -> dict:
    """Cuotas de "hay carrera en la 1ra entrada" (over/under, main line
    0.5) de MLB para `fecha`. Market_type real de SharpAPI:
    "1st_inning_total_runs" -- confirmado con llamada real. Devuelve
    {(home_code, away_code): {"linea", "over_odds", "under_odds",
    "sportsbook"}}."""
    por_evento = _obtener_registros_sharpapi(fecha, "1st_inning_total_runs")
    cuotas = {}
    for event_id, recs in por_evento.items():
        if "home" not in recs[0] or "away" not in recs[0]:
            continue
        home_abbr = recs[0]["home"]["abbreviation"]
        away_abbr = recs[0]["away"]["abbreviation"]
        hc = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(home_abbr)
        ac = SHARPAPI_ABBR_A_CODIGO_RETROSHEET.get(away_abbr)
        if hc is None or ac is None:
            continue
        libro_elegido, over_rec, under_rec = _elegir_libro_totales(recs)
        if over_rec is None or under_rec is None:
            continue
        cuotas[(hc, ac)] = {
            "linea": over_rec["line"], "over_odds": over_rec["odds_american"],
            "under_odds": under_rec["odds_american"], "sportsbook": libro_elegido,
        }
    return cuotas


def predecir(estado: dict, home_code: str, away_code: str, home_spread: float) -> float:
    """Devuelve la probabilidad (Binomial Negativa) de que el local cubra
    el spread, usando el estado walk-forward ya calculado."""
    matriz = _matriz_carreras(estado, home_code, away_code)
    return bm.prob_home_cubre_runline(matriz, home_spread)


def predecir_total(estado: dict, home_code: str, away_code: str, linea_total: float) -> float:
    """Devuelve la probabilidad (Binomial Negativa) de que carreras_home +
    carreras_away termine por encima de `linea_total` (over)."""
    matriz = _matriz_carreras(estado, home_code, away_code)
    return bm.prob_over(matriz, linea_total)


def registrar_predicciones(fecha: str, cuotas: dict, estado: dict | None = None) -> int:
    """cuotas: {(home_code, away_code): {"home_spread", "home_spread_odds", "away_spread_odds"}}
    (armado a mano o via obtener_cuotas_run_line una vez conectado el proveedor)."""
    estado = estado or cargar_estado()
    ya_registradas = _leer_log_ids(LOG_PATH)
    n_nuevas = 0
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{hc}_{ac}"
            if game_id in ya_registradas:
                continue
            try:
                p_modelo = predecir(estado, hc, ac, c["home_spread"])
            except ValueError as e:
                print(f"  saltado {game_id}: {e}")
                continue
            p_mkt, _ = bm.mercado_2vias(c["home_spread_odds"], c["away_spread_odds"])
            p_blend = PESO_MODELO * p_modelo + (1 - PESO_MODELO) * p_mkt
            registro = {
                "game_id": game_id, "fecha": fecha, "home_code": hc, "away_code": ac,
                "home_spread": c["home_spread"], "p_modelo": p_modelo, "p_mercado": p_mkt,
                "p_blend": p_blend, "pick": "home" if p_blend >= 0.5 else "away",
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro) + "\n")
            n_nuevas += 1
    print(f"{n_nuevas} predicciones nuevas registradas para {fecha}.")
    return n_nuevas


def registrar_predicciones_moneyline(fecha: str, cuotas: dict, estado: dict | None = None) -> int:
    """cuotas: {(home_code, away_code): {"home_odds", "away_odds", "sportsbook"}}
    (via obtener_cuotas_moneyline). Reusa `predecir()` con spread=0.0, que
    equivale a "el local gana a secas" en vez de "cubre el run line"."""
    estado = estado or cargar_estado()
    ya_registradas = _leer_log_ids(LOG_PATH_MONEYLINE)
    n_nuevas = 0
    with open(LOG_PATH_MONEYLINE, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{hc}_{ac}"
            if game_id in ya_registradas:
                continue
            try:
                p_modelo_home = predecir(estado, hc, ac, 0.0)
            except ValueError as e:
                print(f"  saltado {game_id}: {e}")
                continue
            p_mkt_home, _ = bm.mercado_2vias(c["home_odds"], c["away_odds"])
            p_blend_home = PESO_MODELO * p_modelo_home + (1 - PESO_MODELO) * p_mkt_home
            pick = "home" if p_blend_home >= 0.5 else "away"
            registro = {
                "game_id": game_id, "fecha": fecha, "home_code": hc, "away_code": ac,
                "p_modelo_home": p_modelo_home, "p_mercado_home": p_mkt_home,
                "p_blend_home": p_blend_home, "pick": pick,
                "p_pick": p_blend_home if pick == "home" else 1 - p_blend_home,
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro) + "\n")
            n_nuevas += 1
    print(f"{n_nuevas} predicciones de moneyline nuevas registradas para {fecha}.")
    return n_nuevas


def registrar_predicciones_totales(fecha: str, cuotas: dict, estado: dict | None = None) -> int:
    """cuotas: {(home_code, away_code): {"total_line", "over_odds", "under_odds"}}
    (via obtener_cuotas_totales). Reusa predecir_total(), la misma matriz
    Binomial Negativa que run line/moneyline pero mirando la suma de
    carreras en vez de la diferencia.

    IMPORTANTE -- a diferencia de run line, este peso jamás se validó
    contra un mercado real de over/under: el dataset histórico (ver
    mlb_diagnostico_y_diseño.md, sección "Over/Under de carreras") solo
    traía una cuota combinada, así que esa comparación contra "mercado"
    de esa ronda era en los hechos "accuracy de adivinar siempre over" --
    no dice nada real sobre si el modelo le gana al mercado. Acá sí hay
    cuota real de over y under por separado (SharpAPI), pero el blend
    30/70 se reusa solo por consistencia con run line, igual que se hizo
    con moneyline -- por eso va a un log aparte y no hay que asumir que
    funciona igual de bien hasta tener accuracy/Brier propios."""
    estado = estado or cargar_estado()
    ya_registradas = _leer_log_ids(LOG_PATH_TOTALES)
    n_nuevas = 0
    with open(LOG_PATH_TOTALES, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{hc}_{ac}"
            if game_id in ya_registradas:
                continue
            try:
                p_modelo_over = predecir_total(estado, hc, ac, c["total_line"])
            except ValueError as e:
                print(f"  saltado {game_id}: {e}")
                continue
            p_mkt_over, _ = bm.mercado_2vias(c["over_odds"], c["under_odds"])
            p_blend_over = PESO_MODELO * p_modelo_over + (1 - PESO_MODELO) * p_mkt_over
            pick = "over" if p_blend_over >= 0.5 else "under"
            registro = {
                "game_id": game_id, "fecha": fecha, "home_code": hc, "away_code": ac,
                "total_line": c["total_line"], "p_modelo_over": p_modelo_over,
                "p_mercado_over": p_mkt_over, "p_blend_over": p_blend_over, "pick": pick,
                "p_pick": p_blend_over if pick == "over" else 1 - p_blend_over,
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro) + "\n")
            n_nuevas += 1
    print(f"{n_nuevas} predicciones de totales nuevas registradas para {fecha}.")
    return n_nuevas


def registrar_predicciones_primera_entrada(fecha: str, cuotas: dict, estado_primera: dict) -> int:
    """cuotas: {(home_code, away_code): {"linea", "over_odds", "under_odds"}}
    (via obtener_cuotas_primera_entrada). El modelo (ver
    backtest_mlb_primera_entrada.py) devuelve P(al menos una carrera en
    la 1ra) directamente -- solo es equivalente a "over `linea`" cuando
    la linea es 0.5 (que es la main line real de este mercado); si algun
    dia aparece otra linea principal, se salta el partido en vez de
    inventar una probabilidad para un umbral que el modelo no calcula.

    IMPORTANTE -- igual que totales, este mercado no tiene ninguna
    fuente historica gratis con cuota real de cierre (nadie vende ese
    dataset), asi que el blend 30/70 se reusa solo por consistencia con
    run line, sin ninguna validacion propia -- se trackea aparte, no
    asumir que funciona bien."""
    ya_registradas = _leer_log_ids(LOG_PATH_PRIMERA)
    n_nuevas = 0
    with open(LOG_PATH_PRIMERA, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{hc}_{ac}"
            if game_id in ya_registradas or c["linea"] != 0.5:
                continue
            p_modelo_over = bpe.prob_carrera_1ra_entrada(estado_primera, hc, ac)
            p_mkt_over, _ = bm.mercado_2vias(c["over_odds"], c["under_odds"])
            p_blend_over = PESO_MODELO * p_modelo_over + (1 - PESO_MODELO) * p_mkt_over
            pick = "over" if p_blend_over >= 0.5 else "under"
            registro = {
                "game_id": game_id, "fecha": fecha, "home_code": hc, "away_code": ac,
                "linea": c["linea"], "p_modelo_over": p_modelo_over, "p_mercado_over": p_mkt_over,
                "p_blend_over": p_blend_over, "pick": pick,
                "p_pick": p_blend_over if pick == "over" else 1 - p_blend_over,
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro) + "\n")
            n_nuevas += 1
    print(f"{n_nuevas} predicciones de primera entrada nuevas registradas para {fecha}.")
    return n_nuevas


def _leer_log_ids(path: Path) -> set:
    if not path.exists():
        return set()
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            ids.add(json.loads(line)["game_id"])
    return ids


def _leer_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def reconciliar() -> None:
    registros = _leer_log(LOG_PATH)
    pendientes = [r for r in registros if r["resultado_real"] is None]
    if not pendientes:
        print("No hay predicciones pendientes de reconciliar.")
        return
    fechas = sorted(set(r["fecha"] for r in pendientes))
    actualizados = 0
    por_fecha = {}
    for fecha in fechas:
        por_fecha[fecha] = obtener_resultados_mlb(fecha)
    for r in registros:
        if r["resultado_real"] is not None:
            continue
        resultados_dia = por_fecha.get(r["fecha"], {})
        res = resultados_dia.get((r["home_code"], r["away_code"]))
        if res is None or not res["final"]:
            continue
        margen = res["home_score"] - res["away_score"]
        home_cubre = margen > -r["home_spread"]
        r["resultado_real"] = {"home_score": res["home_score"], "away_score": res["away_score"]}
        r["acerto"] = (r["pick"] == "home") == home_cubre
        actualizados += 1
    if actualizados:
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r) + "\n")
    print(f"{actualizados} predicciones reconciliadas con resultado real.")


def reconciliar_moneyline() -> None:
    registros = _leer_log(LOG_PATH_MONEYLINE)
    pendientes = [r for r in registros if r["resultado_real"] is None]
    if not pendientes:
        print("No hay predicciones de moneyline pendientes de reconciliar.")
        return
    fechas = sorted(set(r["fecha"] for r in pendientes))
    actualizados = 0
    por_fecha = {}
    for fecha in fechas:
        por_fecha[fecha] = obtener_resultados_mlb(fecha)
    for r in registros:
        if r["resultado_real"] is not None:
            continue
        resultados_dia = por_fecha.get(r["fecha"], {})
        res = resultados_dia.get((r["home_code"], r["away_code"]))
        if res is None or not res["final"]:
            continue
        home_gano = res["home_score"] > res["away_score"]
        r["resultado_real"] = {"home_score": res["home_score"], "away_score": res["away_score"]}
        r["acerto"] = (r["pick"] == "home") == home_gano
        actualizados += 1
    if actualizados:
        with open(LOG_PATH_MONEYLINE, "w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r) + "\n")
    print(f"{actualizados} predicciones de moneyline reconciliadas con resultado real.")


def reconciliar_totales() -> None:
    registros = _leer_log(LOG_PATH_TOTALES)
    pendientes = [r for r in registros if r["resultado_real"] is None]
    if not pendientes:
        print("No hay predicciones de totales pendientes de reconciliar.")
        return
    fechas = sorted(set(r["fecha"] for r in pendientes))
    actualizados = 0
    por_fecha = {}
    for fecha in fechas:
        por_fecha[fecha] = obtener_resultados_mlb(fecha)
    for r in registros:
        if r["resultado_real"] is not None:
            continue
        resultados_dia = por_fecha.get(r["fecha"], {})
        res = resultados_dia.get((r["home_code"], r["away_code"]))
        if res is None or not res["final"]:
            continue
        total_real = res["home_score"] + res["away_score"]
        over_real = total_real > r["total_line"]
        r["resultado_real"] = {"home_score": res["home_score"], "away_score": res["away_score"]}
        r["acerto"] = (r["pick"] == "over") == over_real
        actualizados += 1
    if actualizados:
        with open(LOG_PATH_TOTALES, "w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r) + "\n")
    print(f"{actualizados} predicciones de totales reconciliadas con resultado real.")


def reconciliar_primera_entrada() -> None:
    registros = _leer_log(LOG_PATH_PRIMERA)
    pendientes = [r for r in registros if r["resultado_real"] is None]
    if not pendientes:
        print("No hay predicciones de primera entrada pendientes de reconciliar.")
        return
    fechas = sorted(set(r["fecha"] for r in pendientes))
    por_fecha = {}
    for fecha in fechas:
        dia = bpe._descargar_dia(fecha)  # ya viene filtrado a partidos Final
        por_fecha[fecha] = {(p["home_code"], p["away_code"]): p for p in dia}
    actualizados = 0
    for r in registros:
        if r["resultado_real"] is not None:
            continue
        res = por_fecha.get(r["fecha"], {}).get((r["home_code"], r["away_code"]))
        if res is None:
            continue
        over_real = res["home_anota_1ra"] or res["away_anota_1ra"]
        r["resultado_real"] = {"home_anota_1ra": res["home_anota_1ra"], "away_anota_1ra": res["away_anota_1ra"]}
        r["acerto"] = (r["pick"] == "over") == over_real
        actualizados += 1
    if actualizados:
        with open(LOG_PATH_PRIMERA, "w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r) + "\n")
    print(f"{actualizados} predicciones de primera entrada reconciliadas con resultado real.")


def resumen_primera_entrada() -> None:
    registros = [r for r in _leer_log(LOG_PATH_PRIMERA) if r["acerto"] is not None]
    n = len(registros)
    if n == 0:
        print("Todavia no hay predicciones de primera entrada reconciliadas -- nada que resumir.")
        return
    aciertos = sum(1 for r in registros if r["acerto"])
    print(f"\nSeguimiento en vivo (primera entrada) -- {n} partidos reconciliados")
    print(f"Accuracy: {100*aciertos/n:.2f}%")
    if n < 50:
        print(f"AVISO: con n={n} el intervalo de confianza es enorme (need ~cientos de "
              f"partidos para que esto diga algo confiable) -- no sacar conclusiones todavia.")


def resumen() -> None:
    registros = [r for r in _leer_log(LOG_PATH) if r["acerto"] is not None]
    n = len(registros)
    if n == 0:
        print("Todavia no hay predicciones reconciliadas -- nada que resumir.")
        return
    aciertos = sum(1 for r in registros if r["acerto"])
    brier = sum((r["p_blend"] - (1 if r["pick"] == "home" and r["acerto"] or
                                  r["pick"] == "away" and not r["acerto"] else 0)) ** 2
                for r in registros) / n
    print(f"\nSeguimiento en vivo (run line) -- {n} partidos reconciliados")
    print(f"Accuracy: {100*aciertos/n:.2f}%")
    if n < 50:
        print(f"AVISO: con n={n} el intervalo de confianza es enorme (need ~cientos de "
              f"partidos para que esto diga algo confiable) -- no sacar conclusiones todavia.")


def resumen_moneyline() -> None:
    registros = [r for r in _leer_log(LOG_PATH_MONEYLINE) if r["acerto"] is not None]
    n = len(registros)
    if n == 0:
        print("Todavia no hay predicciones de moneyline reconciliadas -- nada que resumir.")
        return
    aciertos = sum(1 for r in registros if r["acerto"])
    brier = sum((r["p_blend_home"] - (1 if r["resultado_real"]["home_score"] > r["resultado_real"]["away_score"] else 0)) ** 2
                for r in registros) / n
    print(f"\nSeguimiento en vivo (moneyline) -- {n} partidos reconciliados")
    print(f"Accuracy: {100*aciertos/n:.2f}%")
    if n < 50:
        print(f"AVISO: con n={n} el intervalo de confianza es enorme (need ~cientos de "
              f"partidos para que esto diga algo confiable) -- no sacar conclusiones todavia.")


def resumen_totales() -> None:
    registros = [r for r in _leer_log(LOG_PATH_TOTALES) if r["acerto"] is not None]
    n = len(registros)
    if n == 0:
        print("Todavia no hay predicciones de totales reconciliadas -- nada que resumir.")
        return
    aciertos = sum(1 for r in registros if r["acerto"])
    brier = sum((r["p_blend_over"] - (1 if r["acerto"] and r["pick"] == "over" or
                                       not r["acerto"] and r["pick"] == "under" else 0)) ** 2
                for r in registros) / n
    print(f"\nSeguimiento en vivo (totales) -- {n} partidos reconciliados")
    print(f"Accuracy: {100*aciertos/n:.2f}%")
    if n < 50:
        print(f"AVISO: con n={n} el intervalo de confianza es enorme (need ~cientos de "
              f"partidos para que esto diga algo confiable) -- no sacar conclusiones todavia.")


def corrida_diaria() -> None:
    """Pensada para correr una vez por dia via el Task Scheduler de
    Windows: primero incorpora al estado (Elo/rachas/liga_avg/r_nb) los
    partidos reales de ayer y de hoy que ya hayan terminado -- asi el
    modelo va "aprendiendo" con la temporada en curso en vez de quedarse
    congelado en el ultimo dato de Retrosheet (ver actualizar_estado_con_dia).
    Recien despues registra las cuotas de run line Y moneyline de hoy
    (SharpAPI) con ese estado ya actualizado, y reconcilia cualquier
    prediccion pendiente (de ambos pipelines) cuyo partido ya haya
    terminado (MLB Stats API). Idempotente -- si ya se registraron los
    partidos de hoy, no los duplica."""
    import datetime
    hoy = datetime.date.today().isoformat()
    ayer = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
    print(f"\n=== Corrida diaria {hoy} ===")
    estado = None
    try:
        estado = cargar_estado()
        actualizar_estado_con_dia(estado, ayer)
        actualizar_estado_con_dia(estado, hoy)
    except Exception as e:
        print(f"  ERROR actualizando estado con resultados reales: {e}")
    try:
        estado = estado or cargar_estado()
        cuotas = obtener_cuotas_run_line(hoy)
        registrar_predicciones(hoy, cuotas, estado)
    except Exception as e:
        print(f"  ERROR registrando predicciones de run line de hoy: {e}")
    try:
        estado = estado or cargar_estado()
        cuotas_ml = obtener_cuotas_moneyline(hoy)
        registrar_predicciones_moneyline(hoy, cuotas_ml, estado)
    except Exception as e:
        print(f"  ERROR registrando predicciones de moneyline de hoy: {e}")
    try:
        estado = estado or cargar_estado()
        cuotas_tot = obtener_cuotas_totales(hoy)
        registrar_predicciones_totales(hoy, cuotas_tot, estado)
    except Exception as e:
        print(f"  ERROR registrando predicciones de totales de hoy: {e}")
    try:
        estado_primera = bpe.cargar_estado()
        cuotas_1ra = obtener_cuotas_primera_entrada(hoy)
        registrar_predicciones_primera_entrada(hoy, cuotas_1ra, estado_primera)
    except Exception as e:
        print(f"  ERROR registrando predicciones de primera entrada de hoy: {e}")
    try:
        reconciliar()
    except Exception as e:
        print(f"  ERROR reconciliando run line: {e}")
    try:
        reconciliar_moneyline()
    except Exception as e:
        print(f"  ERROR reconciliando moneyline: {e}")
    try:
        reconciliar_totales()
    except Exception as e:
        print(f"  ERROR reconciliando totales: {e}")
    try:
        reconciliar_primera_entrada()
    except Exception as e:
        print(f"  ERROR reconciliando primera entrada: {e}")
    resumen()
    resumen_moneyline()
    resumen_totales()
    resumen_primera_entrada()


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else "resumen"
    if accion == "estado":
        estado_desde_retrosheet()
    elif accion == "actualizar_estado":
        fecha_arg = sys.argv[2] if len(sys.argv) > 2 else None
        if not fecha_arg:
            print("Uso: python mlb_live_tracking.py actualizar_estado YYYY-MM-DD")
        else:
            actualizar_estado_con_dia(cargar_estado(), fecha_arg)
    elif accion == "reconciliar":
        reconciliar()
        reconciliar_moneyline()
        reconciliar_totales()
        reconciliar_primera_entrada()
    elif accion == "resumen":
        resumen()
        resumen_moneyline()
        resumen_totales()
        resumen_primera_entrada()
    elif accion == "dia":
        corrida_diaria()
    else:
        print(f"Accion desconocida: {accion}. Usar: estado | actualizar_estado FECHA | reconciliar | resumen | dia")
