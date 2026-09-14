#!/usr/bin/env python3
"""
Seguimiento en vivo del motor de fútbol (BettingEngine: ensemble 60% XGBoost
calibrado / 40% Poisson-desde-cuotas, ver src/engines/football.py) contra
partidos reales de las 5 ligas domésticas ya soportadas (config.LIGAS),
mismo patrón que mlb_live_tracking.py -- sin tocar plata real ni la UI.

Motivación (ver futbol_diagnostico_completo.md, líneas 330-375): el
backtest walk-forward con cuotas históricas reales ya mostró que el motor
actual NO le gana al mercado (54.10% Poisson / 53.94% ensemble ML vs.
54.14% de elegir siempre al favorito por cuota). El propio documento
recomienda como siguiente paso "dejar correr producción en modo
solo-seguimiento, sin apostar, para juntar muestra real" -- eso es esto.
No es una búsqueda de valor desde cero: es confirmar o refutar ese
hallazgo con partidos frescos.

Arquitectura:
  1. No hace falta un "estado" tipo Elo propio -- BettingEngine ya carga
     el calibrador entrenado (config.CALIBRATOR_PATH) y el histórico
     rolling-stats (src/providers/loader.py::cargar_todo()) al construirse.
  2. `obtener_cuotas_1x2(fecha, liga)` -- cuotas 1X2 (local/empate/visita)
     vía SharpAPI (misma cuenta/plan gratis que MLB, confirmado con
     llamada real: SÍ cubre soccer, mercado "moneyline" con selección
     "draw"), reusando `mlb_live_tracking._obtener_registros_sharpapi`.
  3. `predecir_futbol()` -- llama a `BettingEngine.analizar()` (la misma
     función que usa /chat en producción) y toma `prob_1x2`.
  4. `registrar_predicciones_futbol()` -- guarda cada predicción en
     `data/futbol_live_predictions.jsonl` (append-only, idempotente por
     game_id).
  5. `reconciliar_futbol()` -- resultado real vía la API pública de ESPN
     (`site.api.espn.com/apis/site/v2/sports/soccer/<liga>/scoreboard`) --
     GRATIS, SIN KEY, igual que la MLB Stats API. No es un endpoint
     oficialmente documentado por ESPN, pero es de uso extendido en la
     comunidad de datos deportivos y se probó en vivo (confirmado: cubre
     las 5 ligas, con status "completed" y goles reales). Alternativa
     descartada: api-football (`src/providers/api_football.py`) requiere
     `API_FOOTBALL_KEY`, que está vacía en `.env` -- se dejó esa función
     sin usar por ahora, no hace falta pedirle una key al usuario.
  6. `resumen_futbol()` -- accuracy acumulado por liga y total.

Mapeo de nombres de equipo: cada proveedor (SharpAPI, ESPN,
football-data.co.uk vía el histórico ya cargado) nombra a los equipos
distinto ("Manchester City" vs "Man City"). Se resuelve con un
diccionario manual por liga (NOMBRE_A_CORTO), igual que
NOMBRE_A_CODIGO_RETROSHEET en mlb_live_tracking.py -- cubre los planteles
vigentes de 2025/26, no todo el historial. Un nombre no mapeado se
saltea con aviso, nunca rompe la corrida.

Uso:
    python futbol_live_tracking.py dia [LIGA]        # registra + reconcilia (todas las ligas, o una)
    python futbol_live_tracking.py reconciliar
    python futbol_live_tracking.py resumen
"""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mlb_live_tracking as mlt  # reusa _obtener_registros_sharpapi/_sharpapi_key
from src.engines.football import BettingEngine

REPO = Path(__file__).resolve().parent
LOG_PATH = REPO / "data" / "futbol_live_predictions.jsonl"

LIGAS = ["E0", "SP1", "D1", "I1", "F1"]

SHARPAPI_LIGA = {
    "E0":  "england_-_premier_league",
    "SP1": "spain_-_la_liga",
    "D1":  "germany_-_bundesliga",
    "I1":  "italy_-_serie_a",
    "F1":  "france_-_ligue_1",
}

# Código de liga en la API pública de ESPN (sin key).
ESPN_LIGA = {
    "E0": "eng.1", "SP1": "esp.1", "D1": "ger.1", "I1": "ita.1", "F1": "fra.1",
}

# Nombre visto en SharpAPI o (a futuro, con API_FOOTBALL_KEY) en
# api-football -> código corto de football-data.co.uk (el que usa el
# histórico ya cargado por BettingEngine). Cubre planteles 2025/26.
NOMBRE_A_CORTO = {
    "E0": {
        "Arsenal": "Arsenal",
        "Aston Villa": "Aston Villa",
        "Bournemouth": "Bournemouth", "AFC Bournemouth": "Bournemouth",
        "Brentford": "Brentford",
        "Brighton": "Brighton", "Brighton & Hove Albion": "Brighton", "Brighton and Hove Albion": "Brighton",
        "Burnley": "Burnley",
        "Chelsea": "Chelsea",
        "Crystal Palace": "Crystal Palace",
        "Everton": "Everton",
        "Fulham": "Fulham",
        "Leeds": "Leeds", "Leeds United": "Leeds",
        "Liverpool": "Liverpool",
        "Manchester City": "Man City", "Man City": "Man City",
        "Manchester United": "Man United", "Man United": "Man United", "Man Utd": "Man United",
        "Newcastle": "Newcastle", "Newcastle United": "Newcastle",
        "Nottingham Forest": "Nott'm Forest", "Nottm Forest": "Nott'm Forest", "Nott'm Forest": "Nott'm Forest",
        "Sunderland": "Sunderland",
        "Tottenham": "Tottenham", "Tottenham Hotspur": "Tottenham",
        "West Ham": "West Ham", "West Ham United": "West Ham",
        "Wolves": "Wolves", "Wolverhampton Wanderers": "Wolves", "Wolverhampton": "Wolves",
    },
    "SP1": {
        "Alaves": "Alaves", "Alavés": "Alaves", "Deportivo Alaves": "Alaves",
        "Athletic Bilbao": "Ath Bilbao", "Athletic Club": "Ath Bilbao",
        "Atletico Madrid": "Ath Madrid", "Atlético Madrid": "Ath Madrid",
        "Barcelona": "Barcelona", "FC Barcelona": "Barcelona",
        "Betis": "Betis", "Real Betis": "Betis",
        "Celta Vigo": "Celta", "Celta": "Celta", "RC Celta": "Celta",
        "Elche": "Elche",
        "Espanyol": "Espanol", "Espanol": "Espanol", "RCD Espanyol": "Espanol",
        "Getafe": "Getafe",
        "Girona": "Girona",
        "Levante": "Levante",
        "Mallorca": "Mallorca", "RCD Mallorca": "Mallorca",
        "Osasuna": "Osasuna",
        "Real Oviedo": "Oviedo", "Oviedo": "Oviedo",
        "Real Madrid": "Real Madrid",
        "Rayo Vallecano": "Vallecano", "Vallecano": "Vallecano",
        "Real Sociedad": "Sociedad", "Sociedad": "Sociedad",
        "Sevilla": "Sevilla",
        "Valencia": "Valencia",
        "Villarreal": "Villarreal",
    },
    "D1": {
        "Augsburg": "Augsburg", "FC Augsburg": "Augsburg",
        "Bayern Munich": "Bayern Munich", "FC Bayern Munich": "Bayern Munich", "Bayern Munchen": "Bayern Munich",
        "Borussia Dortmund": "Dortmund", "Dortmund": "Dortmund",
        "Eintracht Frankfurt": "Ein Frankfurt", "Ein Frankfurt": "Ein Frankfurt",
        "FC Cologne": "FC Koln", "FC Koln": "FC Koln", "1. FC Koln": "FC Koln", "Koln": "FC Koln",
        "Freiburg": "Freiburg", "SC Freiburg": "Freiburg",
        "Hamburg SV": "Hamburg", "Hamburger SV": "Hamburg", "Hamburg": "Hamburg",
        "Heidenheim": "Heidenheim", "1. FC Heidenheim": "Heidenheim",
        "Hoffenheim": "Hoffenheim", "TSG Hoffenheim": "Hoffenheim",
        "Bayer Leverkusen": "Leverkusen", "Leverkusen": "Leverkusen",
        "Borussia Monchengladbach": "M'gladbach", "Borussia Mönchengladbach": "M'gladbach",
        "Mgladbach": "M'gladbach", "M'gladbach": "M'gladbach",
        "Mainz": "Mainz", "Mainz 05": "Mainz", "1. FSV Mainz 05": "Mainz",
        "RB Leipzig": "RB Leipzig",
        "St Pauli": "St Pauli", "FC St. Pauli": "St Pauli", "St. Pauli": "St Pauli",
        "Stuttgart": "Stuttgart", "VfB Stuttgart": "Stuttgart",
        "Union Berlin": "Union Berlin", "1. FC Union Berlin": "Union Berlin",
        "Werder Bremen": "Werder Bremen",
        "Wolfsburg": "Wolfsburg", "VfL Wolfsburg": "Wolfsburg",
    },
    "I1": {
        "AC Milan": "Milan", "Milan": "Milan",
        "AS Roma": "Roma", "Roma": "Roma",
        "Atalanta": "Atalanta",
        "Bologna": "Bologna",
        "Cagliari": "Cagliari",
        "Como": "Como",
        "Cremonese": "Cremonese",
        "Fiorentina": "Fiorentina",
        "Genoa": "Genoa",
        "Inter": "Inter", "Inter Milan": "Inter", "Internazionale": "Inter", "FC Internazionale Milano": "Inter",
        "Juventus": "Juventus",
        "Lazio": "Lazio",
        "Lecce": "Lecce",
        "Napoli": "Napoli", "SSC Napoli": "Napoli",
        "Parma": "Parma",
        "Pisa": "Pisa",
        "Sassuolo": "Sassuolo",
        "Torino": "Torino",
        "Udinese": "Udinese",
        "Hellas Verona": "Verona", "Verona": "Verona",
    },
    "F1": {
        "Angers": "Angers",
        "AJ Auxerre": "Auxerre", "Auxerre": "Auxerre",
        "Stade Brest": "Brest", "Brest": "Brest",
        "Le Havre": "Le Havre", "Le Havre AC": "Le Havre",
        "Lens": "Lens", "RC Lens": "Lens",
        "Lille": "Lille", "LOSC Lille": "Lille",
        "Lorient": "Lorient", "FC Lorient": "Lorient",
        "Lyon": "Lyon", "Olympique Lyonnais": "Lyon",
        "Marseille": "Marseille", "Olympique de Marseille": "Marseille",
        "Metz": "Metz", "FC Metz": "Metz",
        "AS Monaco": "Monaco", "Monaco": "Monaco",
        "Nantes": "Nantes", "FC Nantes": "Nantes",
        "Nice": "Nice", "OGC Nice": "Nice",
        "Paris FC": "Paris FC",
        "Paris Saint-Germain": "Paris SG", "Paris Saint Germain": "Paris SG",
        "Paris St-G": "Paris SG", "Paris St-Germain": "Paris SG", "PSG": "Paris SG",
        "Rennes": "Rennes", "Stade Rennais": "Rennes", "Stade Rennes": "Rennes",
        "Strasbourg": "Strasbourg", "RC Strasbourg": "Strasbourg",
        "Toulouse": "Toulouse",
    },
}


def _obtener_cuotas_1x2(fecha: str, liga: str) -> dict:
    """cuotas 1X2 de `liga` (código corto, ej 'E0') para `fecha` vía
    SharpAPI. Devuelve {(home_corto, away_corto): {"1", "X", "2", "sportsbook"}}."""
    por_evento = mlt._obtener_registros_sharpapi(fecha, "moneyline", liga=SHARPAPI_LIGA[liga])
    mapa = NOMBRE_A_CORTO[liga]
    cuotas = {}
    for event_id, recs in por_evento.items():
        home_nombre = recs[0]["home_team"]
        away_nombre = recs[0]["away_team"]
        hc = mapa.get(home_nombre)
        ac = mapa.get(away_nombre)
        if hc is None or ac is None:
            print(f"  [{liga}] equipo sin mapear ({home_nombre}/{away_nombre}), salteando {event_id}")
            continue
        libro_elegido = None
        for libro_pref in ("fanduel", "draftkings"):
            if any(x["sportsbook"] == libro_pref for x in recs):
                libro_elegido = libro_pref
                break
        if libro_elegido is None:
            continue
        del_libro = [x for x in recs if x["sportsbook"] == libro_elegido]
        home_rec = next((x for x in del_libro if x["team_side"] == "home"), None)
        away_rec = next((x for x in del_libro if x["team_side"] == "away"), None)
        draw_rec = next((x for x in del_libro if x["team_side"] == "draw"), None)
        if home_rec is None or away_rec is None or draw_rec is None:
            continue
        cuotas[(hc, ac)] = {
            "1": home_rec["odds_decimal"], "X": draw_rec["odds_decimal"], "2": away_rec["odds_decimal"],
            "sportsbook": libro_elegido,
        }
    return cuotas


def registrar_predicciones_futbol(fecha: str, liga: str, engine: BettingEngine) -> int:
    cuotas = _obtener_cuotas_1x2(fecha, liga)
    ya_registradas = _leer_log_ids()
    n_nuevas = 0
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        for (hc, ac), c in cuotas.items():
            game_id = f"{fecha}_{liga}_{hc}_{ac}"
            if game_id in ya_registradas:
                continue
            resultado = engine.analizar(hc, ac, {"1X2": {"1": c["1"], "X": c["X"], "2": c["2"]}})
            prob = resultado["prob_1x2"]
            pick = max(prob, key=prob.get)
            registro = {
                "game_id": game_id, "fecha": fecha, "liga": liga,
                "home_code": hc, "away_code": ac,
                "cuotas": {"1": c["1"], "X": c["X"], "2": c["2"]},
                "prob_1x2": prob, "fuente": resultado["fuente_prob_1x2"],
                "pick": pick, "p_pick": prob[pick],
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")
            n_nuevas += 1
    print(f"[{liga}] {n_nuevas} predicciones nuevas registradas para {fecha}.")
    return n_nuevas


def _leer_log_ids() -> set:
    if not LOG_PATH.exists():
        return set()
    ids = set()
    with open(LOG_PATH, encoding="utf-8") as f:
        for line in f:
            ids.add(json.loads(line)["game_id"])
    return ids


def _leer_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _resultado_1x2(goles_local: int, goles_visita: int) -> str:
    if goles_local > goles_visita:
        return "1"
    if goles_local < goles_visita:
        return "2"
    return "X"


def obtener_resultados_espn(fecha: str, liga: str) -> dict:
    """Resultados reales de `liga` para `fecha` ('YYYY-MM-DD') vía la API
    pública de ESPN (gratis, sin key -- ver nota en el docstring del
    módulo). Devuelve {(home_corto, away_corto): (goles_local, goles_visita)}
    solo para partidos ya finalizados."""
    fecha_espn = fecha.replace("-", "")
    r = requests.get(
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/{ESPN_LIGA[liga]}/scoreboard",
        params={"dates": fecha_espn}, timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    mapa = NOMBRE_A_CORTO[liga]
    out = {}
    for ev in data.get("events", []):
        comp = ev["competitions"][0]
        if not comp["status"]["type"].get("completed"):
            continue
        home = next(t for t in comp["competitors"] if t["homeAway"] == "home")
        away = next(t for t in comp["competitors"] if t["homeAway"] == "away")
        hc = mapa.get(home["team"]["displayName"])
        ac = mapa.get(away["team"]["displayName"])
        if hc is None or ac is None:
            continue
        out[(hc, ac)] = (int(home["score"]), int(away["score"]))
    return out


def reconciliar_futbol() -> None:
    registros = _leer_log()
    pendientes = [r for r in registros if r["resultado_real"] is None]
    if not pendientes:
        print("No hay predicciones de fútbol pendientes de reconciliar.")
        return
    claves = sorted(set((r["fecha"], r["liga"]) for r in pendientes))
    actualizados = 0
    resultados_por_clave = {}
    for fecha, liga in claves:
        resultados_por_clave[(fecha, liga)] = obtener_resultados_espn(fecha, liga)
    for r in registros:
        if r["resultado_real"] is not None:
            continue
        por_partido = resultados_por_clave.get((r["fecha"], r["liga"]), {})
        res = por_partido.get((r["home_code"], r["away_code"]))
        if res is None:
            continue
        gh, ga = res
        real = _resultado_1x2(gh, ga)
        r["resultado_real"] = {"goles_local": gh, "goles_visitante": ga, "resultado": real}
        r["acerto"] = (r["pick"] == real)
        actualizados += 1
    if actualizados:
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{actualizados} predicciones de fútbol reconciliadas con resultado real.")


def resumen_futbol() -> None:
    registros = [r for r in _leer_log() if r["acerto"] is not None]
    n = len(registros)
    if n == 0:
        print("Todavia no hay predicciones de futbol reconciliadas -- nada que resumir "
              "(revisa que API_FOOTBALL_KEY este configurada en .env).")
        return
    aciertos = sum(1 for r in registros if r["acerto"])
    print(f"\nSeguimiento en vivo (futbol) -- {n} partidos reconciliados")
    print(f"Accuracy: {100*aciertos/n:.2f}%")
    for liga in LIGAS:
        regs_liga = [r for r in registros if r["liga"] == liga]
        if not regs_liga:
            continue
        ac_liga = sum(1 for r in regs_liga if r["acerto"])
        print(f"  {liga}: {ac_liga}/{len(regs_liga)} ({100*ac_liga/len(regs_liga):.1f}%)")
    if n < 50:
        print(f"AVISO: con n={n} el intervalo de confianza es enorme -- no sacar conclusiones todavia.")


def corrida_diaria(liga_filtro: str | None = None) -> None:
    import datetime
    hoy = datetime.date.today().isoformat()
    print(f"\n=== Corrida diaria futbol {hoy} ===")
    ligas = [liga_filtro] if liga_filtro else LIGAS
    engine = BettingEngine()
    for liga in ligas:
        try:
            registrar_predicciones_futbol(hoy, liga, engine)
        except Exception as e:
            print(f"  ERROR registrando {liga}: {e}")
    try:
        reconciliar_futbol()
    except Exception as e:
        print(f"  ERROR reconciliando: {e}")
    resumen_futbol()


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else "resumen"
    liga_arg = sys.argv[2] if len(sys.argv) > 2 else None
    if accion == "reconciliar":
        reconciliar_futbol()
    elif accion == "resumen":
        resumen_futbol()
    elif accion == "dia":
        corrida_diaria(liga_arg)
    else:
        print(f"Accion desconocida: {accion}. Usar: reconciliar | resumen | dia [LIGA]")
