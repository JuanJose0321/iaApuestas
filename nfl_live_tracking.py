#!/usr/bin/env python3
"""
Seguimiento en vivo de NFL -- mismo espiritu y misma arquitectura que
mlb_live_tracking.py (ver ese archivo para el detalle del patron), pero
para futbol americano:

  1. `construir_estado()` (en backtest_nfl.py) -- Elo walk-forward +
     margen/total esperado, recalculado desde cero en cada corrida a
     partir del CSV publico de nflverse (gratis, sin API key, se
     actualiza solo despues de cada partido real) -- a diferencia de
     MLB, no hace falta cachear ni actualizar de forma incremental: el
     CSV entero pesa ~2MB y siempre conviene la version mas fresca.
  2. `obtener_resultados_nfl(fecha)` -- resultados reales del dia, API
     publica de ESPN (site.api.espn.com), gratis, sin API key.
  3. `obtener_cuotas_moneyline/spread/totales(fecha)` -- SharpAPI
     (api.sharpapi.io), liga "nfl", mismo mecanismo de paginacion/
     seleccion de libro que ya usa mlb_live_tracking.py (se reutilizan
     esas funciones directamente, son genericas por liga).
  4. `registrar_predicciones_*` -- blend modelo/mercado, guardado en
     `data/nfl_live_predictions_{moneyline,spread,totales}.jsonl`.
  5. `reconciliar_*` / `resumen_*` -- mismo patron que MLB.

AVISO IMPORTANTE, a diferencia de run line de MLB: la validacion
historica contra mercado real (ver backtest_nfl.py, corrida sobre 1999-
2026, ~5300 partidos con cuota real de cada lado) NO encontro ninguna
ventaja del modelo sobre el mercado en ningun mercado -- el mercado le
gana en accuracy Y Brier en moneyline, spread y totales. Esto es
esperable (el mercado de point spread de NFL es de los mas eficientes
que existen: mueve millones, todo el mundo lo mira), pero significa que
el peso del modelo en el blend se dejo deliberadamente bajo (15%, no el
30% de MLB) -- no hay evidencia de que un peso mayor ayude, y si el
modelo pierde contra el mercado, blendear mucho con el solo empeora la
calibracion. Igual que con moneyline/totales de MLB, esto se trackea en
su propio log por separado -- no asumir que funciona bien todavia.

Nada de esto se conecta a `apuestas` ni a la UI.

Uso:
    python nfl_live_tracking.py reconciliar   # completa resultados reales
    python nfl_live_tracking.py resumen       # accuracy/Brier acumulados
    python nfl_live_tracking.py dia           # corrida diaria completa
"""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_nfl as bn
from mlb_live_tracking import (
    _obtener_registros_sharpapi, _elegir_libro, _elegir_libro_totales,
)

REPO = Path(__file__).resolve().parent
LOG_PATH_MONEYLINE = REPO / "data" / "nfl_live_predictions_moneyline.jsonl"
LOG_PATH_SPREAD = REPO / "data" / "nfl_live_predictions_spread.jsonl"
LOG_PATH_TOTALES = REPO / "data" / "nfl_live_predictions_totales.jsonl"

PESO_MODELO = 0.15  # ver AVISO en el docstring del modulo -- deliberadamente
                     # bajo, no validado como ventaja real sobre el mercado.

# Abreviaturas de SharpAPI y de ESPN no coinciden entre si ni con las de
# nflverse en dos equipos (confirmado con llamadas reales a las 3 APIs):
# Rams (nflverse "LA", SharpAPI y ESPN "LAR") y Raiders (nflverse y ESPN
# "LV", SharpAPI "LVR"). Los otros 30 son identicos en las 3 fuentes.
SHARPAPI_ABBR_A_NFLVERSE = {"LAR": "LA", "LVR": "LV"}
ESPN_ABBR_A_NFLVERSE = {"LAR": "LA"}


def _map_sharpapi(abbr: str) -> str:
    return SHARPAPI_ABBR_A_NFLVERSE.get(abbr, abbr)


def _map_espn(abbr: str) -> str:
    return ESPN_ABBR_A_NFLVERSE.get(abbr, abbr)


def cargar_estado() -> dict:
    """A diferencia de MLB, no se cachea a disco -- recalcular el Elo
    walk-forward sobre ~7500 partidos tarda menos de un segundo, y asi
    siempre se usa el resultado mas fresco del CSV de nflverse (que ya
    trae los partidos de esta semana apenas terminan)."""
    partidos = bn.descargar_partidos()
    return bn.construir_estado(partidos)


def obtener_resultados_nfl(fecha: str) -> dict:
    """fecha: 'YYYY-MM-DD'. Devuelve {(home_code, away_code): {"home_score",
    "away_score", "status", "final"}} usando la API publica de ESPN
    (gratis, sin API key -- mismo mecanismo que futbol_live_tracking.py)."""
    fecha_espn = fecha.replace("-", "")
    r = requests.get("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
                      params={"dates": fecha_espn}, timeout=15)
    r.raise_for_status()
    data = r.json()
    out = {}
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
        away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
        hc = _map_espn(home["team"]["abbreviation"])
        ac = _map_espn(away["team"]["abbreviation"])
        estado_juego = comp["status"]["type"]["name"]
        out[(hc, ac)] = {
            "home_score": int(home["score"]) if home.get("score") not in (None, "") else None,
            "away_score": int(away["score"]) if away.get("score") not in (None, "") else None,
            "status": estado_juego, "final": estado_juego == "STATUS_FINAL",
        }
    return out


def obtener_cuotas_moneyline(fecha: str) -> dict:
    por_evento = _obtener_registros_sharpapi(fecha, "moneyline", liga="nfl")
    cuotas = {}
    for event_id, recs in por_evento.items():
        if "home" not in recs[0] or "away" not in recs[0]:
            continue  # "specials" (props de temporada), no un partido real
        hc = _map_sharpapi(recs[0]["home"]["abbreviation"])
        ac = _map_sharpapi(recs[0]["away"]["abbreviation"])
        libro, home_rec, away_rec = _elegir_libro(recs)
        if home_rec is None or away_rec is None:
            continue
        cuotas[(hc, ac)] = {"home_odds": home_rec["odds_american"],
                             "away_odds": away_rec["odds_american"], "sportsbook": libro}
    return cuotas


def obtener_cuotas_spread(fecha: str) -> dict:
    por_evento = _obtener_registros_sharpapi(fecha, "point_spread", liga="nfl")
    cuotas = {}
    for event_id, recs in por_evento.items():
        if "home" not in recs[0] or "away" not in recs[0]:
            continue
        hc = _map_sharpapi(recs[0]["home"]["abbreviation"])
        ac = _map_sharpapi(recs[0]["away"]["abbreviation"])
        libro, home_rec, away_rec = _elegir_libro(recs)
        if home_rec is None or away_rec is None:
            continue
        cuotas[(hc, ac)] = {"home_spread": home_rec["line"], "home_spread_odds": home_rec["odds_american"],
                             "away_spread_odds": away_rec["odds_american"], "sportsbook": libro}
    return cuotas


def obtener_cuotas_totales(fecha: str) -> dict:
    por_evento = _obtener_registros_sharpapi(fecha, "total_points", liga="nfl")
    cuotas = {}
    for event_id, recs in por_evento.items():
        if "home" not in recs[0] or "away" not in recs[0]:
            continue  # "specials" (props de temporada), no un partido real
        hc = _map_sharpapi(recs[0]["home"]["abbreviation"])
        ac = _map_sharpapi(recs[0]["away"]["abbreviation"])
        libro, over_rec, under_rec = _elegir_libro_totales(recs)
        if over_rec is None or under_rec is None:
            continue
        cuotas[(hc, ac)] = {"total_line": over_rec["line"], "over_odds": over_rec["odds_american"],
                             "under_odds": under_rec["odds_american"], "sportsbook": libro}
    return cuotas


def _leer_log_ids(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["game_id"] for line in f}


def _leer_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def registrar_predicciones_moneyline(fecha: str, cuotas: dict, estado: dict) -> int:
    ya = _leer_log_ids(LOG_PATH_MONEYLINE)
    n_nuevas = 0
    with open(LOG_PATH_MONEYLINE, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{hc}_{ac}"
            if game_id in ya:
                continue
            p_modelo_home = bn.prob_home_gana(estado, hc, ac)
            p_mkt_home, _ = bn.mercado_2vias(c["home_odds"], c["away_odds"])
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


def registrar_predicciones_spread(fecha: str, cuotas: dict, estado: dict) -> int:
    ya = _leer_log_ids(LOG_PATH_SPREAD)
    n_nuevas = 0
    with open(LOG_PATH_SPREAD, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{hc}_{ac}"
            if game_id in ya:
                continue
            home_spread = c["home_spread"]
            p_modelo = bn.prob_home_cubre_spread(estado, hc, ac, home_spread)
            p_mkt, _ = bn.mercado_2vias(c["home_spread_odds"], c["away_spread_odds"])
            p_blend = PESO_MODELO * p_modelo + (1 - PESO_MODELO) * p_mkt
            pick = "home" if p_blend >= 0.5 else "away"
            registro = {
                "game_id": game_id, "fecha": fecha, "home_code": hc, "away_code": ac,
                "home_spread": home_spread, "p_modelo": p_modelo, "p_mercado": p_mkt,
                "p_blend": p_blend, "pick": pick,
                "p_pick": p_blend if pick == "home" else 1 - p_blend,
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro) + "\n")
            n_nuevas += 1
    print(f"{n_nuevas} predicciones de spread nuevas registradas para {fecha}.")
    return n_nuevas


def registrar_predicciones_totales(fecha: str, cuotas: dict, estado: dict) -> int:
    ya = _leer_log_ids(LOG_PATH_TOTALES)
    n_nuevas = 0
    with open(LOG_PATH_TOTALES, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{hc}_{ac}"
            if game_id in ya:
                continue
            linea = c["total_line"]
            p_modelo_over = bn.prob_over(estado, hc, ac, linea)
            p_mkt_over, _ = bn.mercado_2vias(c["over_odds"], c["under_odds"])
            p_blend_over = PESO_MODELO * p_modelo_over + (1 - PESO_MODELO) * p_mkt_over
            pick = "over" if p_blend_over >= 0.5 else "under"
            registro = {
                "game_id": game_id, "fecha": fecha, "home_code": hc, "away_code": ac,
                "total_line": linea, "p_modelo_over": p_modelo_over, "p_mercado_over": p_mkt_over,
                "p_blend_over": p_blend_over, "pick": pick,
                "p_pick": p_blend_over if pick == "over" else 1 - p_blend_over,
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro) + "\n")
            n_nuevas += 1
    print(f"{n_nuevas} predicciones de totales nuevas registradas para {fecha}.")
    return n_nuevas


def _reconciliar_generico(log_path: Path, campo_pick_gana, campo_spread=None, campo_total=None) -> int:
    """Comun a los 3 mercados: busca resultado real via ESPN para cada
    predicción pendiente y completa acerto. `campo_pick_gana(r, home_gano)`
    decide el acierto cuando no hay spread/total de por medio."""
    registros = _leer_log(log_path)
    pendientes = [r for r in registros if r["resultado_real"] is None]
    if not pendientes:
        return 0
    fechas = sorted(set(r["fecha"] for r in pendientes))
    por_fecha = {fecha: obtener_resultados_nfl(fecha) for fecha in fechas}
    actualizados = 0
    for r in registros:
        if r["resultado_real"] is not None:
            continue
        res = por_fecha.get(r["fecha"], {}).get((r["home_code"], r["away_code"]))
        if res is None or not res["final"] or res["home_score"] is None:
            continue
        hs, aws = res["home_score"], res["away_score"]
        r["resultado_real"] = {"home_score": hs, "away_score": aws}
        margen = hs - aws
        if campo_spread:
            home_cubre = margen > -r["home_spread"]
            r["acerto"] = (r["pick"] == "home") == home_cubre
        elif campo_total:
            over_real = (hs + aws) > r["total_line"]
            r["acerto"] = (r["pick"] == "over") == over_real
        else:
            home_gano = hs > aws
            r["acerto"] = (r["pick"] == "home") == home_gano
        actualizados += 1
    if actualizados:
        with open(log_path, "w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r) + "\n")
    return actualizados


def reconciliar_moneyline() -> None:
    n = _reconciliar_generico(LOG_PATH_MONEYLINE, campo_pick_gana=True)
    print(f"{n} predicciones de moneyline reconciliadas con resultado real.")


def reconciliar_spread() -> None:
    n = _reconciliar_generico(LOG_PATH_SPREAD, campo_pick_gana=False, campo_spread=True)
    print(f"{n} predicciones de spread reconciliadas con resultado real.")


def reconciliar_totales() -> None:
    n = _reconciliar_generico(LOG_PATH_TOTALES, campo_pick_gana=False, campo_total=True)
    print(f"{n} predicciones de totales reconciliadas con resultado real.")


def _resumen_generico(nombre: str, log_path: Path) -> None:
    registros = [r for r in _leer_log(log_path) if r["acerto"] is not None]
    n = len(registros)
    if n == 0:
        print(f"Todavia no hay predicciones de {nombre} reconciliadas -- nada que resumir.")
        return
    aciertos = sum(1 for r in registros if r["acerto"])
    print(f"\nSeguimiento en vivo NFL ({nombre}) -- {n} partidos reconciliados")
    print(f"Accuracy: {100*aciertos/n:.2f}%")
    if n < 50:
        print(f"AVISO: con n={n} el intervalo de confianza es enorme (need ~cientos de "
              f"partidos para que esto diga algo confiable) -- no sacar conclusiones todavia.")


def resumen_moneyline() -> None:
    _resumen_generico("moneyline", LOG_PATH_MONEYLINE)


def resumen_spread() -> None:
    _resumen_generico("spread", LOG_PATH_SPREAD)


def resumen_totales() -> None:
    _resumen_generico("totales", LOG_PATH_TOTALES)


def corrida_diaria() -> None:
    """Pensada para tarea programada diaria de Windows (igual que MLB/
    futbol) -- NFL solo tiene partidos jue/dom/lun, los demas dias esto
    simplemente registra/reconcilia 0 partidos, sin costo real."""
    import datetime
    hoy = datetime.date.today().isoformat()
    print(f"\n=== Corrida diaria NFL {hoy} ===")
    try:
        estado = cargar_estado()
    except Exception as e:
        print(f"  ERROR calculando estado: {e}")
        return
    for nombre, obtener_cuotas, registrar in (
        ("moneyline", obtener_cuotas_moneyline, registrar_predicciones_moneyline),
        ("spread", obtener_cuotas_spread, registrar_predicciones_spread),
        ("totales", obtener_cuotas_totales, registrar_predicciones_totales),
    ):
        try:
            cuotas = obtener_cuotas(hoy)
            registrar(hoy, cuotas, estado)
        except Exception as e:
            print(f"  ERROR registrando predicciones de {nombre} de hoy: {e}")
    try:
        reconciliar_moneyline()
        reconciliar_spread()
        reconciliar_totales()
    except Exception as e:
        print(f"  ERROR reconciliando: {e}")
    resumen_moneyline()
    resumen_spread()
    resumen_totales()


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else "resumen"
    if accion == "reconciliar":
        reconciliar_moneyline()
        reconciliar_spread()
        reconciliar_totales()
    elif accion == "resumen":
        resumen_moneyline()
        resumen_spread()
        resumen_totales()
    elif accion == "dia":
        corrida_diaria()
    else:
        print(f"Accion desconocida: {accion}. Usar: reconciliar | resumen | dia")
