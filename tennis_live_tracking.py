#!/usr/bin/env python3
"""
Seguimiento en vivo de tenis (ATP/WTA) -- mismo espiritu que
mlb_live_tracking.py, pero reusa el motor YA validado y en produccion
(TennisImprovedEngine + Elo calibrado, ver src/engines/tennis_improved.py
y `_get_tennis_engine()` en app.py) en vez de inventar un modelo nuevo.

Solo se trackea moneyline (quien gana el partido): se probaron varios
nombres de mercado de total de games para tenis en SharpAPI y ninguno
devolvio datos reales (solo esta disponible el match winner en el plan
gratis) -- no hay cuota real contra la que comparar total_games, asi que
queda afuera de este seguimiento.

Simplificaciones deliberadas (documentadas, no aproximaciones ocultas):
  - superficie: siempre "hard" (factor neutro 1.0 en SURFACE_ELO_FACTOR,
    ver tennis_improved.py) -- no hay fuente gratis confiable de
    superficie por partido al momento de registrar la prediccion, y
    "hard" es la unica opcion que no sesga el Elo de entrada.
  - formato: "best_of_5" solo para individuales masculinos (ATP) en un
    torneo que ESPN marca "major" (Grand Slam) ese dia -- el resto (todo
    WTA, y ATP fuera de un Slam) es "best_of_3", la regla real del
    circuito. Se detecta cruzando los nombres de SharpAPI contra el
    scoreboard de ESPN de esa fecha (ver obtener_partidos_espn).
  - forma reciente: se usa si esta en el archivo de Elo calibrado
    (no se recalcula en vivo). H2H no se trackea (no hay fuente gratis
    de historial cabeza a cabeza en vivo).
  - el pick es 100% el modelo (Elo + forma si hay), SIN blend con
    mercado -- a diferencia de MLB. Es el mismo criterio que ya usa la
    app en produccion (ver MIN_PROB_PICK/tennis_validacion_filtro_ev.md):
    la validacion de tenis mostro que filtrar por probabilidad del
    modelo funciona, blendear con EV/mercado no. La cuota de mercado se
    guarda solo a fines informativos/Brier, no decide el pick.

Uso:
    python tennis_live_tracking.py reconciliar
    python tennis_live_tracking.py resumen
    python tennis_live_tracking.py dia
"""
import json
import sys
import unicodedata
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_mlb as bm
from mlb_live_tracking import _obtener_registros_sharpapi, _elegir_libro
from src.engines.tennis_improved import TennisImprovedEngine

REPO = Path(__file__).resolve().parent
ELO_PATH = REPO / "src" / "data" / "tennis_elo_ratings.json"
LOG_PATH = REPO / "data" / "tennis_live_predictions.jsonl"

DECAY_POR_MES_ACTIVO = 0.25  # mismo valor ya validado que usa la app (ver app.py)

_engine: TennisImprovedEngine | None = None


def _normalizar(nombre: str) -> str:
    nombre = unicodedata.normalize("NFKD", nombre or "")
    nombre = "".join(c for c in nombre if not unicodedata.combining(c))
    return " ".join(nombre.lower().replace(".", "").split())


def cargar_jugadores() -> dict:
    """Mismo archivo y misma logica de carga que _get_tennis_engine() en
    app.py -- el snapshot de Elo calibrado ya en produccion, no se
    recalcula aca."""
    with open(ELO_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("jugadores", {})


def _indice_normalizado(jugadores: dict) -> dict:
    indice = {}
    for nombre in jugadores:
        indice.setdefault(_normalizar(nombre), nombre)
    return indice


def buscar_jugador(nombre_odds: str, jugadores: dict, indice: dict) -> str | None:
    if nombre_odds in jugadores:
        return nombre_odds
    return indice.get(_normalizar(nombre_odds))


def meses_inactivo(ultima_fecha: str | None, fecha_hoy: str) -> float | None:
    if not ultima_fecha:
        return None
    from datetime import date
    d1 = date.fromisoformat(ultima_fecha[:10])
    d2 = date.fromisoformat(fecha_hoy)
    return max(0.0, (d2 - d1).days / 30.44)


def obtener_partidos_espn(fecha: str) -> dict:
    """Combina ATP + WTA del scoreboard publico de ESPN (gratis, sin API
    key) para `fecha`. Devuelve:
      "resultados": {frozenset({norm_a, norm_b}): {"ganador_norm", "final"}}
      "majors": {frozenset({norm_a, norm_b}), ...} -- partidos de
        individuales masculinos en un torneo marcado Grand Slam ese dia
        (unico caso real de best_of_5)."""
    resultados = {}
    majors = set()
    for liga, slug_esperado in (("atp", "mens-singles"), ("wta", "womens-singles")):
        r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/tennis/{liga}/scoreboard",
                          params={"dates": fecha.replace("-", "")}, timeout=15)
        r.raise_for_status()
        data = r.json()
        for ev in data.get("events", []):
            es_major = bool(ev.get("major"))
            for g in ev.get("groupings", []):
                if g["grouping"]["slug"] != slug_esperado:
                    continue
                for comp in g["competitions"]:
                    if not comp.get("date", "").startswith(fecha):
                        continue
                    competitors = comp.get("competitors", [])
                    if len(competitors) != 2:
                        continue
                    nombres = [c.get("athlete", {}).get("displayName") for c in competitors]
                    if not all(nombres):
                        continue
                    n1, n2 = _normalizar(nombres[0]), _normalizar(nombres[1])
                    clave = frozenset({n1, n2})
                    if liga == "atp" and es_major:
                        majors.add(clave)
                    tipo_estado = comp["status"]["type"]
                    final = bool(tipo_estado.get("completed"))
                    ganador_norm = None
                    if final:
                        ganador = next((c for c in competitors if c.get("winner")), None)
                        if ganador is not None:
                            ganador_norm = _normalizar(ganador["athlete"]["displayName"])
                    resultados[clave] = {"ganador_norm": ganador_norm, "final": final}
    return {"resultados": resultados, "majors": majors}


def obtener_cuotas_tenis(fecha: str, liga: str) -> dict:
    """liga: "atp" o "wta". Devuelve {(home_name, away_name): {"home_odds",
    "away_odds", "sportsbook"}} -- misma paginacion/seleccion de libro que
    MLB, reutilizada tal cual (ya es generica por liga y por team_side)."""
    por_evento = _obtener_registros_sharpapi(fecha, "moneyline", liga=liga)
    cuotas = {}
    for event_id, recs in por_evento.items():
        if "home" not in recs[0] or "away" not in recs[0]:
            continue
        home_name = recs[0]["home"]["name"]
        away_name = recs[0]["away"]["name"]
        libro, home_rec, away_rec = _elegir_libro(recs)
        if home_rec is None or away_rec is None:
            continue
        cuotas[(home_name, away_name)] = {"home_odds": home_rec["odds_american"],
                                           "away_odds": away_rec["odds_american"], "sportsbook": libro}
    return cuotas


def _get_engine(jugadores: dict) -> TennisImprovedEngine:
    global _engine
    if _engine is None:
        elo_ratings = {n: s.get("elo", 1500.0) for n, s in jugadores.items()}
        form_stats = {n: s["forma"] for n, s in jugadores.items() if "forma" in s}
        _engine = TennisImprovedEngine(elo_ratings=elo_ratings, form_stats=form_stats)
    return _engine


def _leer_log_ids() -> set:
    if not LOG_PATH.exists():
        return set()
    with open(LOG_PATH, encoding="utf-8") as f:
        return {json.loads(line)["game_id"] for line in f}


def _leer_log() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def registrar_predicciones(fecha: str, liga: str) -> int:
    jugadores = cargar_jugadores()
    indice = _indice_normalizado(jugadores)
    engine = _get_engine(jugadores)
    cuotas = obtener_cuotas_tenis(fecha, liga)
    espn = obtener_partidos_espn(fecha)
    ya = _leer_log_ids()
    n_nuevas = 0
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        for (home_name, away_name), c in cuotas.items():
            j1 = buscar_jugador(home_name, jugadores, indice)
            j2 = buscar_jugador(away_name, jugadores, indice)
            if j1 is None or j2 is None:
                continue  # sin Elo calibrado -- no hay con que predecir
            game_id = f"{fecha}_{liga}_{j1}_{j2}".replace(" ", "_")
            if game_id in ya:
                continue
            elo1 = jugadores[j1].get("elo", 1500.0)
            elo2 = jugadores[j2].get("elo", 1500.0)
            es_major = frozenset({_normalizar(home_name), _normalizar(away_name)}) in espn["majors"]
            formato = "best_of_5" if (liga == "atp" and es_major) else "best_of_3"
            mi1 = meses_inactivo(jugadores[j1].get("ultima_fecha"), fecha)
            mi2 = meses_inactivo(jugadores[j2].get("ultima_fecha"), fecha)
            resultado = engine.prob_match_winner_ensemble(
                elo1, elo2, j1, j2, superficie="hard", formato=formato,
                meses_inactivo1=mi1, meses_inactivo2=mi2, decay_por_mes=DECAY_POR_MES_ACTIVO,
            )
            p_j1 = resultado["prob_j1"]
            p_mkt_home, _ = bm.mercado_2vias(c["home_odds"], c["away_odds"])
            pick = "home" if p_j1 >= 0.5 else "away"
            registro = {
                "game_id": game_id, "fecha": fecha, "liga": liga,
                "jugador_home": j1, "jugador_away": j2,
                "elo_home": elo1, "elo_away": elo2, "formato": formato,
                "p_modelo_home": p_j1, "p_mercado_home": p_mkt_home, "pick": pick,
                "p_pick": p_j1 if pick == "home" else 1 - p_j1,
                "resultado_real": None, "acerto": None,
            }
            f.write(json.dumps(registro) + "\n")
            n_nuevas += 1
    return n_nuevas


def reconciliar() -> None:
    registros = _leer_log()
    pendientes = [r for r in registros if r["resultado_real"] is None]
    if not pendientes:
        print("No hay predicciones de tenis pendientes de reconciliar.")
        return
    fechas = sorted(set(r["fecha"] for r in pendientes))
    por_fecha = {fecha: obtener_partidos_espn(fecha) for fecha in fechas}
    actualizados = 0
    for r in registros:
        if r["resultado_real"] is not None:
            continue
        resultados = por_fecha.get(r["fecha"], {}).get("resultados", {})
        clave = frozenset({_normalizar(r["jugador_home"]), _normalizar(r["jugador_away"])})
        info = resultados.get(clave)
        if info is None or not info["final"] or info["ganador_norm"] is None:
            continue
        ganador_home = info["ganador_norm"] == _normalizar(r["jugador_home"])
        r["resultado_real"] = {"ganador": r["jugador_home"] if ganador_home else r["jugador_away"]}
        r["acerto"] = (r["pick"] == "home") == ganador_home
        actualizados += 1
    if actualizados:
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            for r in registros:
                f.write(json.dumps(r) + "\n")
    print(f"{actualizados} predicciones de tenis reconciliadas con resultado real.")


def resumen() -> None:
    registros = [r for r in _leer_log() if r["acerto"] is not None]
    n = len(registros)
    if n == 0:
        print("Todavia no hay predicciones de tenis reconciliadas -- nada que resumir.")
        return
    aciertos = sum(1 for r in registros if r["acerto"])
    print(f"\nSeguimiento en vivo de tenis -- {n} partidos reconciliados")
    print(f"Accuracy: {100*aciertos/n:.2f}%")
    if n < 50:
        print(f"AVISO: con n={n} el intervalo de confianza es enorme (need ~cientos de "
              f"partidos para que esto diga algo confiable) -- no sacar conclusiones todavia.")


def corrida_diaria() -> None:
    import datetime
    hoy = datetime.date.today().isoformat()
    print(f"\n=== Corrida diaria tenis {hoy} ===")
    for liga in ("atp", "wta"):
        try:
            n = registrar_predicciones(hoy, liga)
            print(f"{n} predicciones nuevas registradas para {liga} {hoy}.")
        except Exception as e:
            print(f"  ERROR registrando {liga}: {e}")
    try:
        reconciliar()
    except Exception as e:
        print(f"  ERROR reconciliando: {e}")
    resumen()


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else "resumen"
    if accion == "reconciliar":
        reconciliar()
    elif accion == "resumen":
        resumen()
    elif accion == "dia":
        corrida_diaria()
    else:
        print(f"Accion desconocida: {accion}. Usar: reconciliar | resumen | dia")
