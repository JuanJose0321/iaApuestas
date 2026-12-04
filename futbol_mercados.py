#!/usr/bin/env python3
"""
Fútbol: picks de más mercados que el 1X2 -- ganador, doble oportunidad,
over/under de goles, ambos anotan y over/under de corners -- para las 5
ligas europeas (Premier, LaLiga, Bundesliga, Serie A, Ligue 1) y la Liga MX
(historial de ESPN, desde el Apertura 2025). Arma un reporte
(Word -> PDF -> Telegram) y lleva el récord de cada pick.

Qué dice el backtest (backtest_futbol_mercados.py, 5,750 partidos de
2023/24 a 2026/27 contra el promedio de momios de las casas):
  * Goles y ganador: nuestro modelo (tasas de goles y tiros a puerta de
    cada equipo) NO le gana a la casa. Mezclarlo con la casa siempre
    empeora, y apostar donde "ve valor" perdió 5-15%. Por eso en estos
    mercados la probabilidad que se usa es LA DE LA CASA (sin su margen)
    y el pick es "lo más probable", no "valor". Ejemplo: favoritos con
    60%+ en la casa acertaron 73% con ROI ~0%; over/under del lado
    favorito, 63% con ROI -3%.
  * Corners: no hay momios históricos de corners, así que no se puede
    medir contra la casa. El modelo sí distingue partidos: cuando dice
    65%+ de over 9.5 pasó 60%; under 10.5 con 65%+ pasó 66%. Picks de
    corners = EXPERIMENTALES, se miden en vivo.

Uso:
    python futbol_mercados.py dia [fecha]       # registra (default: mañana) + reconcilia
    python futbol_mercados.py reporte [fecha]   # Word/PDF + Telegram (--sin-enviar para no mandar)
    python futbol_mercados.py reconciliar
    python futbol_mercados.py resumen
"""
import csv
import datetime as dt
import json
import math
import re
import sys
import time
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import futbol_live_tracking as flt
import mlb_live_tracking as mlt

REPO = Path(__file__).resolve().parent
RAW = REPO / "data" / "raw"
LOG = REPO / "data" / "futbol_mercados.jsonl"
SALIDA = REPO / "reportes"

LIGAS_EUROPA = flt.LIGAS
TEMPORADA = "2627"
TEMPS = ["2425", "2526", "2627"]

# Competiciones cuyo historial sale de ESPN (football-data no las trae con
# corners/tiros). Cada una junta varias "fuentes" de ESPN: en las copas se usan
# también los partidos de liga de esos equipos (si no, cada equipo tendría 1-3
# partidos). Los nombres de equipo dentro de una competición son los de ESPN.
#   fuentes: códigos ESPN; la primera es la competición misma (para resultados)
#   tabla: si se muestra el lugar en la tabla (no en copas ni liguilla)
LIGAS_ESPN = {
    "MX": {"nombre": "Liga MX", "sharp": "mexico_-_liga_mx", "fuentes": ["mex.1"],
           "inicio_temporada": "2026-06-01", "tabla": False},
    "UCL": {"nombre": "Champions League", "sharp": "uefa_-_champions_league", "fuentes": ["uefa.champions"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    "UEL": {"nombre": "Europa League", "sharp": "uefa_-_europa_league", "fuentes": ["uefa.europa"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    "KSA": {"nombre": "Liga de Arabia", "sharp": "saudi_arabia_-_saudi_league", "fuentes": ["ksa.1"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    "CDR": {"nombre": "Copa del Rey", "sharp": "spain_-_copa_del_rey",
            "fuentes": ["esp.copa_del_rey", "esp.1", "esp.2"], "inicio_temporada": "2026-07-01", "tabla": False},
    "CIT": {"nombre": "Copa Italia", "sharp": "italy_-_coppa_italia",
            "fuentes": ["ita.coppa_italia", "ita.1", "ita.2"], "inicio_temporada": "2026-07-01", "tabla": False},
    "KNVB": {"nombre": "Copa de Holanda", "sharp": "netherlands_-_knvb_beker", "fuentes": ["ned.cup", "ned.1"],
             "inicio_temporada": "2026-07-01", "tabla": False},
    # 2026-12-03 (pedido del usuario): más ligas con partidos fuera de las 5 grandes
    "ERE": {"nombre": "Eredivisie", "sharp": "netherlands_-_eredivisie", "fuentes": ["ned.1"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    "CHA": {"nombre": "Championship", "sharp": "england_-_championship", "fuentes": ["eng.2"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    "POR": {"nombre": "Liga Portugal", "sharp": "portugal_-_primeira_liga", "fuentes": ["por.1"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    "TUR": {"nombre": "Superliga de Turquía", "sharp": "turkey_-_super_lig", "fuentes": ["tur.1"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    "RUS": {"nombre": "Premier de Rusia", "sharp": "russia_-_premier_league", "fuentes": ["rus.1"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    # Japón pasó a temporada otoño-primavera: la 2026/27 empezó en agosto de 2026
    "JPN": {"nombre": "Liga de Japón (J1)", "sharp": "japan_-_j1_league", "fuentes": ["jpn.1"],
            "inicio_temporada": "2026-07-01", "tabla": True},
    # FA Cup: entran equipos hasta de 5a división; se juega en fin de semana (no martes-jueves)
    "FAC": {"nombre": "FA Cup", "sharp": "england_-_fa_cup",
            "fuentes": ["eng.fa", "eng.1", "eng.2", "eng.3", "eng.4", "eng.5"],
            "inicio_temporada": "2026-07-01", "tabla": False, "dias": tuple(range(7))},
}
# copas cuyo calendario ESPN no trae fechas sueltas y no se juegan martes-jueves
COPAS = ("CDR", "CIT", "KNVB", "FAC")
DIAS_FUENTE = {cfg["fuentes"][0]: cfg["dias"] for cfg in LIGAS_ESPN.values() if "dias" in cfg}
ESPN_DESDE = "2025-07-01"
ESPN_TEMPORADAS = [2025, 2026]        # años en que empieza cada temporada que se baja
DIAS_COPA = (1, 2, 3)                 # si ESPN no da calendario (copas): martes, miércoles y jueves

LIGAS = LIGAS_EUROPA + list(LIGAS_ESPN)
NOMBRE_LIGA = {"E0": "Premier League", "SP1": "LaLiga", "I1": "Serie A", "D1": "Bundesliga", "F1": "Ligue 1",
               **{k: v["nombre"] for k, v in LIGAS_ESPN.items()}}
SHARP_LIGA = {**flt.SHARPAPI_LIGA, **{k: v["sharp"] for k, v in LIGAS_ESPN.items()}}
ESPN_LIGA = {**flt.ESPN_LIGA, **{k: v["fuentes"][0] for k, v in LIGAS_ESPN.items()}}
# Nombre en SharpAPI -> nombre en ESPN (lo que no esté aquí se busca por parecido)
MX_ALIAS = {
    "Club America": "América", "America": "América", "CF America": "América",
    "Guadalajara": "Guadalajara", "Chivas": "Guadalajara", "Guadalajara Chivas": "Guadalajara",
    "CD Guadalajara": "Guadalajara",
    "UNAM Pumas": "Pumas UNAM", "Pumas": "Pumas UNAM", "Pumas UNAM": "Pumas UNAM",
    "Tigres UANL": "Tigres UANL", "Tigres": "Tigres UANL", "UANL Tigres": "Tigres UANL",
    "Monterrey": "Monterrey", "CF Monterrey": "Monterrey", "Rayados": "Monterrey",
    "Club Leon": "León", "Leon": "León", "León": "León",
    "Atletico San Luis": "Atlético de San Luis", "Atletico de San Luis": "Atlético de San Luis",
    "San Luis": "Atlético de San Luis",
    "Queretaro": "Querétaro", "Querétaro": "Querétaro", "Queretaro FC": "Querétaro",
    "Mazatlan": "Mazatlán FC", "Mazatlan FC": "Mazatlán FC", "Mazatlán FC": "Mazatlán FC",
    "Club Tijuana": "Tijuana", "Tijuana": "Tijuana", "Xolos": "Tijuana",
    "Santos Laguna": "Santos", "Santos": "Santos",
    "Atlas": "Atlas", "Atlas FC": "Atlas",
    "Necaxa": "Necaxa", "Club Necaxa": "Necaxa",
    "Pachuca": "Pachuca", "CF Pachuca": "Pachuca",
    "Puebla": "Puebla", "Club Puebla": "Puebla",
    "Toluca": "Toluca", "Deportivo Toluca": "Toluca",
    "Cruz Azul": "Cruz Azul", "Juarez": "FC Juárez", "FC Juarez": "FC Juárez", "FC Juárez": "FC Juárez",
}

# Competiciones ESPN (Champions, Eredivisie, FA Cup...): nombre en SharpAPI -> nombre en ESPN (lo demás se busca por parecido)
UCL_ALIAS = {
    "Paris St-Germain": "Paris Saint-Germain", "Paris Saint Germain": "Paris Saint-Germain", "PSG": "Paris Saint-Germain",
    "Bayern Munchen": "Bayern Munich", "Bayern München": "Bayern Munich", "FC Bayern Munich": "Bayern Munich",
    "Inter Milan": "Internazionale", "Inter": "Internazionale",
    "Sporting Lisbon": "Sporting CP", "Sporting": "Sporting CP",
    "Atletico Madrid": "Atlético Madrid", "Dortmund": "Borussia Dortmund", "Porto": "FC Porto",
    "Stuttgart": "VfB Stuttgart", "Viking": "Viking FK", "Feyenoord": "Feyenoord Rotterdam",
    "Bodo Glimt": "Bodo/Glimt", "Bodø/Glimt": "Bodo/Glimt", "Roma": "AS Roma",
    "Man City": "Manchester City", "Man United": "Manchester United", "Sabah": "Sabah FK",
    "MK Dons": "Milton Keynes Dons", "Sporting Lisbon": "Sporting CP",
}

P_MIN_PROBABLE = 0.60    # probabilidad (casa) mínima para "lo más probable"
MOMIO_MIN = 1.30          # menos que esto no vale la pena
MAX_PROBABLES = 10
MAX_FIJAS = 3
P_FIJA = 0.65             # "fija" = de lo más probable, las más seguras (65%+ en la casa)
PESO_MODELO_CORNERS = 0.40
VENTAJA_CORNERS = 0.04
P_MODELO_CORNERS_MIN = 0.58
MAX_CORNERS = 4
R_CORNERS = 12.0          # dispersión de la binomial negativa (corners)

MERCADOS_SHARP = ["moneyline", "double_chance", "total_goals", "both_teams_to_score", "total_corners"]


# ────────────────────────────────────────────────────────────
# Datos históricos (football-data.co.uk)
# ────────────────────────────────────────────────────────────
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def refrescar_datos(max_horas: float = 20) -> None:
    from src.providers.loader import descargar_temporada
    for liga in LIGAS_EUROPA:
        p = RAW / f"{liga}_{TEMPORADA}.csv"
        if not p.exists() or time.time() - p.stat().st_mtime > max_horas * 3600:
            descargar_temporada(liga, TEMPORADA)
    for fuente in sorted({f for cfg in LIGAS_ESPN.values() for f in cfg["fuentes"]}):
        try:
            actualizar_espn(fuente)
        except Exception as e:
            print(f"  aviso: no se pudo actualizar el historial ESPN de {fuente}: {e}")


def _espn_scoreboard(liga, yyyymmdd):
    """`liga`: clave de competición (E0, MX, CDR...) o código ESPN directo (esp.1)."""
    codigo = ESPN_LIGA.get(liga, liga)
    r = requests.get(f"https://site.web.api.espn.com/apis/site/v2/sports/soccer/{codigo}/scoreboard",
                     params={"dates": yyyymmdd}, timeout=15)
    r.raise_for_status()
    return r.json()


def _cache_espn(fuente: str) -> Path:
    return REPO / "data" / "espn_futbol" / f"{fuente}.json"


def _partido_espn(e):
    """Marcador + corners + tiros a puerta de un evento ESPN terminado (o None)."""
    c = e["competitions"][0]
    if not c["status"]["type"].get("completed"):
        return None
    eq = {t["homeAway"]: t for t in c["competitors"]}

    def stat(t, nombre):
        return next((_f(s.get("displayValue")) for s in t.get("statistics", []) if s["name"] == nombre), None)

    hg, ag = int(eq["home"]["score"]), int(eq["away"]["score"])
    # tarjetas (amarillas + rojas) por lado, del detalle de eventos. Sin detalle = ESPN no lo trae -> None
    # (no cero; un 0-0 sin tarjetas también queda en None, es rarísimo)
    ht = at = None
    det = c.get("details")
    if det:
        lado = {t["team"]["id"]: t["homeAway"] for t in c["competitors"]}
        ht = at = 0
        for x in det:
            if x.get("yellowCard") or x.get("redCard"):
                if lado.get((x.get("team") or {}).get("id")) == "home":
                    ht += 1
                elif lado.get((x.get("team") or {}).get("id")) == "away":
                    at += 1
    return {"fecha_utc": e["date"], "h": eq["home"]["team"]["displayName"], "a": eq["away"]["team"]["displayName"],
            "hg": hg, "ag": ag,
            "hc": stat(eq["home"], "wonCorners"), "ac": stat(eq["away"], "wonCorners"),
            "hs": stat(eq["home"], "shotsOnTarget"), "as": stat(eq["away"], "shotsOnTarget"),
            "ht": ht, "at": at}


def actualizar_espn(fuente: str) -> dict:
    """Baja de ESPN los partidos de una fuente (código ESPN) fecha por fecha; solo las que faltan o son
    recientes. Fechas: el calendario de ESPN si lo da (ligas); si no (copas), martes a jueves."""
    path = _cache_espn(fuente)
    path.parent.mkdir(exist_ok=True)
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    hoy = dt.date.today()
    desde = dt.date.fromisoformat(ESPN_DESDE)
    fechas = set()
    con_calendario = False
    for anio in ESPN_TEMPORADAS:
        d = _espn_scoreboard(fuente, f"{anio}1015" if anio < hoy.year else hoy.strftime("%Y%m%d"))
        cal = (d.get("leagues") or [{}])[0].get("calendar", [])
        if cal and isinstance(cal[0], str):
            con_calendario = True
            for c in cal:
                f = dt.datetime.fromisoformat(c.replace("Z", "+00:00")).date()
                if desde <= f <= hoy:
                    fechas.add(f)
    if not con_calendario:
        f = desde
        while f <= hoy:
            if f.weekday() in DIAS_FUENTE.get(fuente, DIAS_COPA):
                fechas.add(f)
            f += dt.timedelta(days=1)
    nuevas = 0
    for f in sorted(fechas):
        clave = f.isoformat()
        # "ht" se agregó el 2026-12-03 (tarjetas): las fechas viejas sin ese campo se vuelven a bajar una vez
        if clave in cache and (hoy - f).days > 4 and all("ht" in p for p in cache[clave]):
            continue
        try:
            evs = _espn_scoreboard(fuente, f.strftime("%Y%m%d")).get("events", [])
        except Exception as e:
            print(f"  aviso ESPN {fuente} {clave}: {e}")
            continue
        cache[clave] = [p for p in (_partido_espn(e) for e in evs) if p]
        nuevas += 1
        if nuevas % 25 == 0:  # guardar por partes: si se corta, no se pierde lo bajado
            path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    if nuevas:
        print(f"  ESPN {fuente}: {nuevas} fechas actualizadas, {sum(len(v) for v in cache.values())} partidos")
    return cache


def historial_espn(liga: str) -> list[dict]:
    """Partidos de todas las fuentes de una competición ESPN, etiquetados con la competición."""
    cfg = LIGAS_ESPN[liga]
    filas, vistos = [], set()
    for fuente in cfg["fuentes"]:
        path = _cache_espn(fuente)
        if not path.exists():
            continue
        for fecha, ps in json.loads(path.read_text(encoding="utf-8")).items():
            for p in ps:
                clave = (p["h"], p["a"], p["fecha_utc"])
                if clave in vistos:
                    continue
                vistos.add(clave)
                filas.append({"liga": liga, "fuente": fuente,
                              "temp": TEMPORADA if fecha >= cfg["inicio_temporada"] else "2526",
                              "fecha": fecha, **{k: p[k] for k in ("h", "a", "hg", "ag", "hc", "ac", "hs", "as")},
                              "ht": p.get("ht"), "at": p.get("at")})
    return filas


def _tarjetas(amarillas, rojas):
    y, r = _f(amarillas), _f(rojas)
    return None if y is None else y + (r or 0)


def historial() -> list[dict]:
    filas = [f for liga in LIGAS_ESPN for f in historial_espn(liga)]
    for liga in LIGAS_EUROPA:
        for t in TEMPS:
            p = RAW / f"{liga}_{t}.csv"
            if not p.exists():
                continue
            with open(p, encoding="utf-8-sig", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if not r.get("HomeTeam") or _f(r.get("FTHG")) is None:
                        continue
                    try:
                        fecha = dt.datetime.strptime(r["Date"], "%d/%m/%Y").date()
                    except ValueError:
                        fecha = dt.datetime.strptime(r["Date"], "%d/%m/%y").date()
                    filas.append({"liga": liga, "temp": t, "fecha": fecha.isoformat(),
                                  "h": r["HomeTeam"], "a": r["AwayTeam"],
                                  "hg": int(_f(r["FTHG"])), "ag": int(_f(r["FTAG"])),
                                  "hc": _f(r.get("HC")), "ac": _f(r.get("AC")),
                                  "hs": _f(r.get("HST")), "as": _f(r.get("AST")),
                                  "ht": _tarjetas(r.get("HY"), r.get("HR")),
                                  "at": _tarjetas(r.get("AY"), r.get("AR"))})
    filas.sort(key=lambda r: (r["fecha"], r["liga"]))
    return filas


# ────────────────────────────────────────────────────────────
# Modelo (mismo que backtest_futbol_mercados.py)
# ────────────────────────────────────────────────────────────
def pois(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def nb_pmf(k, mu, r=R_CORNERS):
    p = r / (r + mu)
    return math.exp(math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) + r * math.log(p) + k * math.log(1 - p))


def p_over_corners(mu, linea):
    """P(over) sin contar el empate con la línea (si la línea es entera, la casa devuelve)."""
    k = math.floor(linea)
    menor_igual = sum(nb_pmf(i, mu) for i in range(k + 1))
    if linea == k:
        empate = nb_pmf(k, mu)
        return (1 - menor_igual) / (1 - empate)
    return 1 - menor_igual


class Tasas:
    def __init__(self, n, k, requeridos=("c", "s")):
        self.n, self.k, self.requeridos = n, k, requeridos
        self.eq = defaultdict(lambda: deque(maxlen=n))
        self.liga = defaultdict(lambda: deque(maxlen=400))

    def agregar(self, r):
        if any(r.get(f"h{c}") is None or r.get(f"a{c}") is None for c in self.requeridos):
            return
        # equipos separados por competición: el mismo partido de LaLiga viene de football-data (SP1) y de
        # ESPN (esp.1 dentro de Copa del Rey), y con la llave compartida se contaría dos veces
        L = r["liga"]
        self.liga[L].append(r)
        self.eq[f"{L}|{r['h']}"].append({"gf": r["hg"], "ga": r["ag"], "cf": r["hc"], "ca": r["ac"],
                                          "sf": r["hs"], "sa": r["as"], "tf": r.get("ht"), "ta": r.get("at")})
        self.eq[f"{L}|{r['a']}"].append({"gf": r["ag"], "ga": r["hg"], "cf": r["ac"], "ca": r["hc"],
                                          "sf": r["as"], "sa": r["hs"], "tf": r.get("at"), "ta": r.get("ht")})

    def lambdas(self, liga, h, a, campo, minimo=4):
        L = self.liga[liga]
        eh, ea = self.eq.get(f"{liga}|{h}") or [], self.eq.get(f"{liga}|{a}") or []
        if len(L) < 60 or len(eh) < minimo or len(ea) < minimo:
            return None
        avg_h = sum(x[f"h{campo}"] for x in L) / len(L)
        avg_a = sum(x[f"a{campo}"] for x in L) / len(L)
        avg = (avg_h + avg_a) / 2

        def tasa(lista, clave):
            v = [x[clave] for x in lista]
            return (sum(v) + self.k * avg) / (len(v) + self.k)

        return (avg_h * tasa(eh, f"{campo}f") / avg * tasa(ea, f"{campo}a") / avg,
                avg_a * tasa(ea, f"{campo}f") / avg * tasa(eh, f"{campo}a") / avg)

    def conversion(self, liga):
        L = self.liga[liga]
        return sum(x["hg"] + x["ag"] for x in L) / max(1, sum(x["hs"] + x["as"] for x in L))


def construir_modelo(filas, antes_de: str):
    # tarjetas: misma ventana (20) y dispersión que corners. Backtest 2025/26-2026/27 en las 5 ligas
    # (2,255 partidos, líneas 3.5/4.5/5.5): logloss 0.618 vs 0.622 del promedio de liga; cuando dice 75%
    # acierta ~73%. Sin árbitro (no lo tenemos para todas las ligas).
    tg, tc, tt = Tasas(10, 4), Tasas(20, 6), Tasas(20, 6, requeridos=("t",))
    for r in filas:
        if r["fecha"] >= antes_de:
            break
        tg.agregar(r)
        tc.agregar(r)
        tt.agregar(r)
    return tg, tc, tt


def proyeccion_tarjetas(tt, liga, h, a, minimo=4):
    lt = tt.lambdas(liga, h, a, "t", minimo)
    return {"tarjetas_local": lt[0], "tarjetas_visita": lt[1]} if lt else None


def proyeccion_parcial(tc, tt, liga, h, a):
    """Cuando un equipo tiene menos de 4 partidos (los chicos de copa) no proyectamos goles, pero corners y
    tarjetas sí: el que no tiene historial cuenta como equipo promedio de la competición (la fórmula ya lo
    jala al promedio cuando hay pocos datos). Se marca como estimado en el reporte."""
    nh, na = len(tc.eq.get(f"{liga}|{h}") or []), len(tc.eq.get(f"{liga}|{a}") or [])
    if max(nh, na) < 4:
        return None
    lc = tc.lambdas(liga, h, a, "c", minimo=0)
    if not lc:
        return None
    pr = {"corners_local": lc[0], "corners_visita": lc[1], "parcial": True,
          "pocos_datos": [x for x, n in ((h, nh), (a, na)) if n < 4]}
    pr.update(proyeccion_tarjetas(tt, liga, h, a, minimo=0) or {})
    return pr


def proyeccion(tg, tc, liga, h, a):
    lg = tg.lambdas(liga, h, a, "g")
    ls = tg.lambdas(liga, h, a, "s")
    lc = tc.lambdas(liga, h, a, "c")
    if not lg or not ls or not lc:
        return None
    conv = tg.conversion(liga)
    gh = (lg[0] + ls[0] * conv) / 2
    ga = (lg[1] + ls[1] * conv) / 2
    return {"goles_local": gh, "goles_visita": ga, "corners_local": lc[0], "corners_visita": lc[1]}


def probs_modelo(pr: dict) -> dict:
    lh, la = pr["goles_local"], pr["goles_visita"]
    m = [[pois(i, lh) * pois(j, la) for j in range(11)] for i in range(11)]
    p1 = sum(m[i][j] for i in range(11) for j in range(11) if i > j)
    pX = sum(m[i][i] for i in range(11))
    p2 = 1 - p1 - pX
    tot = defaultdict(float)
    for i in range(11):
        for j in range(11):
            tot[i + j] += m[i][j]
    return {"1": p1, "X": pX, "2": p2, "1X": p1 + pX, "X2": pX + p2, "12": p1 + p2,
            "tot": tot, "btts_si": (1 - pois(0, lh)) * (1 - pois(0, la))}


def p_over_goles(tot, linea):
    k = math.floor(linea)
    menor_igual = sum(tot[i] for i in range(k + 1))
    if linea == k:
        return (1 - menor_igual) / (1 - tot[k])
    return 1 - menor_igual


# ────────────────────────────────────────────────────────────
# Contexto de cada equipo (para explicar en palabras)
# ────────────────────────────────────────────────────────────
def tabla_liga(filas, liga, antes_de):
    pts = defaultdict(lambda: [0, 0, 0, 0])  # pts, pj, gf, gc
    for r in filas:
        if r["liga"] != liga or r["temp"] != TEMPORADA or r["fecha"] >= antes_de:
            continue
        for eq, gf, gc in ((r["h"], r["hg"], r["ag"]), (r["a"], r["ag"], r["hg"])):
            t = pts[eq]
            t[0] += 3 if gf > gc else (1 if gf == gc else 0)
            t[1] += 1
            t[2] += gf
            t[3] += gc
    orden = sorted(pts, key=lambda e: (-pts[e][0], -(pts[e][2] - pts[e][3]), -pts[e][2]))
    return {e: {"lugar": i + 1, "pts": pts[e][0], "pj": pts[e][1], "n": len(orden)} for i, e in enumerate(orden)}


def contexto_equipo(filas, liga, equipo, antes_de, n=10):
    ps = [r for r in filas if r["liga"] == liga and r["fecha"] < antes_de and equipo in (r["h"], r["a"])][-n:]
    if not ps:
        return None
    out = {"n": len(ps), "forma": "", "gf": 0, "gc": 0, "cf": 0, "cc": 0, "anoto": 0, "recibio": 0,
           "totales_goles": [], "totales_corners": [], "local": [], "visita": []}
    for r in ps:
        local = r["h"] == equipo
        gf, gc = (r["hg"], r["ag"]) if local else (r["ag"], r["hg"])
        cf, cc = (r["hc"], r["ac"]) if local else (r["ac"], r["hc"])
        out["gf"] += gf
        out["gc"] += gc
        out["cf"] += cf or 0
        out["cc"] += cc or 0
        out["anoto"] += gf > 0
        out["recibio"] += gc > 0
        out["totales_goles"].append(gf + gc)
        if cf is not None:
            out["totales_corners"].append(cf + cc)
        (out["local"] if local else out["visita"]).append("G" if gf > gc else ("E" if gf == gc else "P"))
    out["forma"] = "".join("G" if ((r["hg"] > r["ag"]) if r["h"] == equipo else (r["ag"] > r["hg"]))
                           else ("E" if r["hg"] == r["ag"] else "P") for r in ps[-5:])
    for k in ("gf", "gc", "cf", "cc"):
        out[k] = out[k] / len(ps)
    return out


# ────────────────────────────────────────────────────────────
# Momios (SharpAPI)
# ────────────────────────────────────────────────────────────
def _norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    quitar = {"fc", "cf", "afc", "sc", "ac", "as", "ssc", "rc", "rcd", "ogc", "losc", "vfl", "vfb", "tsg", "sv",
              "fsv", "1", "05", "04", "07", "club", "de", "calcio", "hotspur", "town", "city", "albion"}
    return " ".join(w for w in s.split() if w not in quitar)


_CORTOS: dict[str, set] = {}
_JUEGOS: dict[str, dict] = {}   # liga -> {equipo: partidos en el historial}, para desempatar nombres parecidos


def corto(liga, nombre):
    # los nombres ESPN son los mismos en todas sus competiciones: UCL_ALIAS sirve para todas (menos Liga MX)
    m = MX_ALIAS if liga == "MX" else UCL_ALIAS if liga in LIGAS_ESPN else flt.NOMBRE_A_CORTO.get(liga, {})
    if nombre in m:
        return m[nombre]
    if liga not in _CORTOS:
        _CORTOS[liga] = {r["h"] for r in historial() if r["liga"] == liga and r["temp"] == TEMPORADA}
    if nombre in _CORTOS[liga]:
        return nombre
    n = _norm(nombre)
    cand = [c for c in _CORTOS[liga] if _norm(c) and (_norm(c) in n or n in _norm(c))]
    if len(cand) == 1:
        return cand[0]
    return _parecido(liga, nombre)


def _parecido(liga, nombre):
    """Segundo intento, con TODOS los equipos de la competición (local o visita, cualquier temporada): mismas
    palabras en otro orden ('Volendam RKAV' = 'RKAV Volendam'), nombre contenido ('Zaragoza' en 'Real Zaragoza')
    o escritura parecida ('Al-Taawon' ~ 'Al Taawoun'). Si hay varios, el de más partidos ('Ajax' -> 'Ajax
    Amsterdam' y no 'Ajax Amateurs')."""
    import difflib
    if liga not in _JUEGOS:
        cuenta = defaultdict(int)
        for r in historial():
            if r["liga"] == liga:
                cuenta[r["h"]] += 1
                cuenta[r["a"]] += 1
        _JUEGOS[liga] = dict(cuenta)
    n = _norm(nombre)
    if not n:
        return None
    tn = set(n.split())
    mejores = []
    for c, juegos in _JUEGOS[liga].items():
        nc = _norm(c)
        if not nc:
            continue
        tc = set(nc.split())
        if tc == tn:
            score = 1.0
        elif nc in n or n in nc or tn <= tc or tc <= tn:
            score = 0.9
        else:
            score = difflib.SequenceMatcher(None, n, nc).ratio()
        if score >= 0.85:
            mejores.append((score, juegos, c))
    if not mejores:
        return None
    mejores.sort(reverse=True)
    return mejores[0][2]


def fecha_local(iso_utc: str | None) -> str | None:
    """Fecha en el centro de México (UTC-6) de un horario UTC."""
    if not iso_utc:
        return None
    t = dt.datetime.fromisoformat(iso_utc.replace("Z", "+00:00")) - dt.timedelta(hours=6)
    return t.date().isoformat()


def _sharp(fecha, market, liga):
    """Eventos de `liga` cuya hora de inicio cae en `fecha` HORA MÉXICO. El event_id de SharpAPI trae la fecha
    UTC (un partido de Liga MX a las 21:00 del día 3 sale como día 4), así que se piden todos y se filtra aquí."""
    for i in range(4):
        try:
            todos = mlt._obtener_registros_sharpapi("", market, liga=SHARP_LIGA[liga])
            time.sleep(mlt.SHARPAPI_RATE_LIMIT_SLEEP_S)
            return {ev: recs for ev, recs in todos.items() if fecha_local(recs[0].get("event_start_time")) == fecha}
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 429 or i == 3:
                raise
            time.sleep(65)
    return {}


def _libro(recs):
    for libro in ("fanduel", "draftkings"):
        rs = [x for x in recs if x["sportsbook"] == libro]
        if rs:
            return libro, rs
    return None, []


def _sel(x):
    return (x.get("selection_type") or x.get("team_side") or "").lower()


def cuotas_liga(fecha, liga) -> dict:
    """{event_id: {home, away, hora, opciones: {clave: (momio, linea)}, sportsbook}}"""
    eventos = {}
    ml = _sharp(fecha, "moneyline", liga)
    for ev, recs in ml.items():
        libro, rs = _libro(recs)
        lado = {x.get("team_side") or _sel(x): x for x in rs}
        if not {"home", "away", "draw"} <= set(lado):
            continue
        eventos[ev] = {"home": recs[0]["home_team"], "away": recs[0]["away_team"],
                       "hora": recs[0].get("event_start_time"), "sportsbook": libro,
                       "opciones": {"1": (lado["home"]["odds_decimal"], None), "X": (lado["draw"]["odds_decimal"], None),
                                    "2": (lado["away"]["odds_decimal"], None)}}
    if not eventos:
        return {}
    for market in MERCADOS_SHARP[1:]:
        for ev, recs in _sharp(fecha, market, liga).items():
            if ev not in eventos:
                continue
            libro, rs = _libro(recs)
            op = eventos[ev]["opciones"]
            if market == "double_chance":
                for x in rs:
                    clave = {"home_draw": "1X", "away_draw": "X2", "home_away": "12"}.get(_sel(x))
                    if clave:
                        op[clave] = (x["odds_decimal"], None)
            elif market == "both_teams_to_score":
                for x in rs:
                    clave = {"yes": "btts_si", "no": "btts_no"}.get(_sel(x))
                    if clave:
                        op[clave] = (x["odds_decimal"], None)
            else:
                sufijo = "goles" if market == "total_goals" else "corners"
                o = next((x for x in rs if _sel(x) == "over"), None)
                u = next((x for x in rs if _sel(x) == "under" and o and x.get("line") == o.get("line")), None)
                if o and u and o.get("line") is not None:
                    op[f"over_{sufijo}"] = (o["odds_decimal"], o["line"])
                    op[f"under_{sufijo}"] = (u["odds_decimal"], u["line"])
    return eventos


# ────────────────────────────────────────────────────────────
# Opciones y picks
# ────────────────────────────────────────────────────────────
GRUPOS = [("1", "X", "2"), ("1X", "X2", "12"), ("over_goles", "under_goles"), ("btts_si", "btts_no"),
          ("over_corners", "under_corners")]
MERCADO = {"1": "Ganador", "X": "Ganador", "2": "Ganador", "1X": "Doble oportunidad", "X2": "Doble oportunidad",
           "12": "Doble oportunidad", "over_goles": "Goles", "under_goles": "Goles", "btts_si": "Ambos anotan",
           "btts_no": "Ambos anotan", "over_corners": "Corners", "under_corners": "Corners"}


def etiqueta(clave, linea, local, visita):
    return {"1": f"Gana {local}", "X": "Empate", "2": f"Gana {visita}",
            "1X": f"{local} o empate", "X2": f"{visita} o empate", "12": "Que no haya empate",
            "over_goles": f"Más de {linea:g} goles" if linea is not None else "",
            "under_goles": f"Menos de {linea:g} goles" if linea is not None else "",
            "btts_si": "Ambos anotan: Sí", "btts_no": "Ambos anotan: No",
            "over_corners": f"Más de {linea:g} corners" if linea is not None else "",
            "under_corners": f"Menos de {linea:g} corners" if linea is not None else ""}[clave]


def armar_opciones(op: dict, pr: dict | None, local, visita) -> list[dict]:
    pm = probs_modelo(pr) if pr and "goles_local" in pr else None
    out = []
    for grupo in GRUPOS:
        if not all(k in op for k in grupo):
            continue
        inv = {k: 1 / op[k][0] for k in grupo}
        s = sum(inv.values())
        if grupo == ("1X", "X2", "12"):
            s = s / 2  # cada resultado aparece en 2 de las 3 opciones
        for k in grupo:
            momio, linea = op[k]
            p_mod = None
            if pr and k.endswith("corners"):
                po = p_over_corners(pr["corners_local"] + pr["corners_visita"], linea)
                p_mod = po if k.startswith("over") else 1 - po
            elif pm:
                if k in pm:
                    p_mod = pm[k]
                elif k == "btts_no":
                    p_mod = 1 - pm["btts_si"]
                elif k.endswith("goles"):
                    po = p_over_goles(pm["tot"], linea)
                    p_mod = po if k.startswith("over") else 1 - po
                elif k.endswith("corners"):
                    po = p_over_corners(pr["corners_local"] + pr["corners_visita"], linea)
                    p_mod = po if k.startswith("over") else 1 - po
            out.append({"clave": k, "mercado": MERCADO[k], "etiqueta": etiqueta(k, linea, local, visita),
                        "momio": momio, "linea": linea, "p_casa": inv[k] / s, "p_modelo": p_mod})
    return out


def _candidato_probable(r):
    ok = [o for o in r["opciones"] if o["mercado"] != "Corners" and o["clave"] != "X"
          and o["p_casa"] >= P_MIN_PROBABLE and o["momio"] >= MOMIO_MIN]
    return max(ok, key=lambda o: (o["momio"], o["p_casa"])) if ok else None


def _candidato_corners(r):
    mejor = None
    for o in r["opciones"]:
        if o["mercado"] != "Corners" or o["p_modelo"] is None or o["linea"] is None or o["linea"] % 1 != 0.5:
            continue
        p = PESO_MODELO_CORNERS * o["p_modelo"] + (1 - PESO_MODELO_CORNERS) * o["p_casa"]
        v = p * o["momio"] - 1
        if v >= VENTAJA_CORNERS and o["p_modelo"] >= P_MODELO_CORNERS_MIN and (mejor is None or v > mejor[1]):
            mejor = (o, v, p)
    return mejor


def elegir(registros):
    prob = sorted(((r, _candidato_probable(r)) for r in registros), key=lambda t: -(t[1]["p_casa"] if t[1] else 0))
    for r, o in prob[:MAX_PROBABLES]:
        if o:
            r["picks"].append({"clave": o["clave"], "nivel": "probable", "p": o["p_casa"]})
    cor = sorted(((r, _candidato_corners(r)) for r in registros), key=lambda t: -(t[1][1] if t[1] else 0))
    for r, c in cor[:MAX_CORNERS]:
        if c:
            r["picks"].append({"clave": c[0]["clave"], "nivel": "corners", "p": c[2], "ventaja": c[1]})


# ────────────────────────────────────────────────────────────
# Registro y reconciliación
# ────────────────────────────────────────────────────────────
def _leer():
    if not LOG.exists():
        return []
    with open(LOG, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _escribir(regs):
    with open(LOG, "w", encoding="utf-8") as f:
        for r in regs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def registrar(fecha: str, refrescar: bool = True) -> list[dict]:
    if refrescar:
        refrescar_datos()
    filas = historial()
    tg, tc, tt = construir_modelo(filas, fecha)
    nuevos = []
    for liga in LIGAS:
        try:
            eventos = cuotas_liga(fecha, liga)
        except Exception as e:
            print(f"  [{liga}] error de momios: {e}")
            continue
        # sin tabla en copas ni en la liguilla de Liga MX (mezclaría fases)
        con_tabla = liga in LIGAS_EUROPA or LIGAS_ESPN[liga]["tabla"]
        tabla = tabla_liga(filas, liga, fecha) if con_tabla else {}
        for ev, e in eventos.items():
            h, a = corto(liga, e["home"]), corto(liga, e["away"])
            if liga in LIGAS_ESPN:
                # equipos chicos de copa sin historial: se quedan con su nombre; el partido entra igual
                # con las probabilidades de la casa (sin proyección propia)
                h, a = h or e["home"], a or e["away"]
            if not h or not a:
                print(f"  [{liga}] equipo sin mapear: {e['home']} / {e['away']}")
                continue
            pr = proyeccion(tg, tc, liga, h, a)
            if pr:
                pr.update(proyeccion_tarjetas(tt, liga, h, a) or {})
            else:
                pr = proyeccion_parcial(tc, tt, liga, h, a)
            nuevos.append({
                "game_id": f"{fecha}_{liga}_{h}_{a}", "fecha": fecha, "liga": liga, "event_id": ev,
                "hora": e["hora"], "local": h, "visita": a, "local_nombre": e["home"], "visita_nombre": e["away"],
                "sportsbook": e["sportsbook"], "proyeccion": pr,
                "opciones": armar_opciones(e["opciones"], pr, e["home"], e["away"]),
                "contexto": {"local": contexto_equipo(filas, liga, h, fecha),
                             "visita": contexto_equipo(filas, liga, a, fecha),
                             "tabla_local": tabla.get(h), "tabla_visita": tabla.get(a)},
                "picks": [], "resultado_real": None, "aciertos": {}})
        print(f"  [{liga}] {sum(1 for n in nuevos if n['liga'] == liga)} partidos")
    elegir(nuevos)
    viejos = [r for r in _leer() if r["fecha"] != fecha]
    _escribir(viejos + nuevos)
    print(f"{len(nuevos)} partidos registrados para {fecha}; "
          f"{sum(len(r['picks']) for r in nuevos)} picks.")
    return nuevos


def gana(clave, linea, res):
    hg, ag = res["goles_local"], res["goles_visita"]
    if clave in ("1", "X", "2"):
        return {"1": hg > ag, "X": hg == ag, "2": ag > hg}[clave]
    if clave in ("1X", "X2", "12"):
        return {"1X": hg >= ag, "X2": ag >= hg, "12": hg != ag}[clave]
    if clave.startswith("btts"):
        si = hg > 0 and ag > 0
        return si if clave == "btts_si" else not si
    total = hg + ag if clave.endswith("goles") else res.get("corners_total")
    if total is None or total == linea:
        return None
    return (total > linea) if clave.startswith("over") else (total < linea)


def resultados_espn(fecha, liga):
    out = {}
    d0 = dt.date.fromisoformat(fecha)
    # ESPN agrupa por fecha de EE.UU.; los partidos nocturnos de Liga MX pueden caer en el día de antes o después
    for d in (d0 - dt.timedelta(days=1), d0, d0 + dt.timedelta(days=1)):
        for e in _espn_scoreboard(liga, d.strftime("%Y%m%d")).get("events", []):
            p = _partido_espn(e)
            if not p:
                continue
            ch, ca = p["hc"], p["ac"]
            out[(corto(liga, p["h"]), corto(liga, p["a"]))] = {
                "goles_local": p["hg"], "goles_visita": p["ag"], "corners_local": ch, "corners_visita": ca,
                "corners_total": ch + ca if ch is not None and ca is not None else None,
                "tarjetas_total": p["ht"] + p["at"] if p["ht"] is not None else None}
    return out


def reconciliar() -> None:
    regs = _leer()
    hoy = dt.date.today().isoformat()
    cache = {}
    n = 0
    for r in regs:
        if r["resultado_real"] is not None or r["fecha"] > hoy:
            continue
        k = (r["fecha"], r["liga"])
        if k not in cache:
            try:
                cache[k] = resultados_espn(*k)
            except Exception as e:
                print(f"  error ESPN {k}: {e}")
                cache[k] = {}
        res = cache[k].get((r["local"], r["visita"]))
        if not res:
            continue
        r["resultado_real"] = res
        r["aciertos"] = {o["clave"]: gana(o["clave"], o["linea"], res) for o in r["opciones"]}
        n += 1
    _escribir(regs)
    print(f"{n} partidos de fútbol (mercados) reconciliados.")


def picks_planos(fecha: str | None = None, nivel: str | None = None) -> list[dict]:
    out = []
    for r in _leer():
        if fecha and r["fecha"] != fecha:
            continue
        ops = {o["clave"]: o for o in r["opciones"]}
        for p in r["picks"]:
            if nivel and p["nivel"] != nivel:
                continue
            o = ops[p["clave"]]
            out.append({**o, **p, "registro": r, "acerto": r["aciertos"].get(p["clave"]) if r["aciertos"] else None,
                        "fecha": r["fecha"], "partido": f"{r['local_nombre']} vs {r['visita_nombre']}"})
    return out


def record(ps) -> str:
    rs = [p for p in ps if p["acerto"] is not None]
    if not rs:
        return "—"
    a = sum(p["acerto"] for p in rs)
    return f"{a}-{len(rs) - a} ({a / len(rs):.0%})"


def resumen() -> None:
    todos = picks_planos()
    print(f"Fútbol mercados: 'lo más probable' {record([p for p in todos if p['nivel'] == 'probable'])} | "
          f"corners {record([p for p in todos if p['nivel'] == 'corners'])}")
    for m in ("Ganador", "Doble oportunidad", "Goles", "Ambos anotan", "Corners"):
        rs = [p for p in todos if p["mercado"] == m]
        if rs:
            print(f"  {m}: {record(rs)}")


# ────────────────────────────────────────────────────────────
# Textos en palabras
# ────────────────────────────────────────────────────────────
def _lugar(t):
    return f"va {t['lugar']}° de {t['n']} con {t['pts']} puntos" if t else ""


def _forma(c):
    g, e, p = c["forma"].count("G"), c["forma"].count("E"), c["forma"].count("P")
    return f"{g} ganados, {e} empates y {p} perdidos en sus últimos {len(c['forma'])}"


def por_que(r, o) -> str:
    cx = r["contexto"]
    L, V = r["local_nombre"], r["visita_nombre"]
    cl, cv = cx["local"], cx["visita"]
    if not cl or not cv:
        return f"La casa le da {o['p_casa']:.0%}."
    c = o["clave"]
    partes = []
    if c in ("1", "1X", "2", "X2", "12"):
        fav, cf, tf, otro, co, to = ((L, cl, cx["tabla_local"], V, cv, cx["tabla_visita"]) if c in ("1", "1X")
                                     else (V, cv, cx["tabla_visita"], L, cl, cx["tabla_local"]))
        if c == "12":
            el = (cl["local"] + cl["visita"]).count("E")
            ev = (cv["local"] + cv["visita"]).count("E")
            partes.append(f"{L} empató {el} de sus últimos {cl['n']} y {V} {ev} de {cv['n']}. La casa ve más "
                          f"probable que alguien gane ({_lugar(cx['tabla_local']) and L + ' ' + _lugar(cx['tabla_local'])}"
                          f"{'; ' + V + ' ' + _lugar(cx['tabla_visita']) if cx['tabla_visita'] else ''}).")
        else:
            partes.append(f"{fav} {_lugar(tf) + ' y ' if tf else ''}lleva {_forma(cf)}; "
                          f"{otro} {_lugar(to) + ' y ' if to else ''}lleva {_forma(co)}.")
            partes.append(f"{fav} mete {cf['gf']:.1f} goles por partido y recibe {cf['gc']:.1f}; "
                          f"{otro} mete {co['gf']:.1f} y recibe {co['gc']:.1f}.")
            if c in ("1", "1X") and cl["local"]:
                partes.append(f"En casa {L} lleva {''.join(cl['local'])}.")
            if c in ("2", "X2") and cv["visita"]:
                partes.append(f"De visita {V} lleva {''.join(cv['visita'])}.")
    elif c.endswith("goles"):
        linea = o["linea"]
        pasan_l = sum(t > linea for t in cl["totales_goles"])
        pasan_v = sum(t > linea for t in cv["totales_goles"])
        partes.append(f"Los partidos de {L} promedian {cl['gf'] + cl['gc']:.1f} goles y los de {V} "
                      f"{cv['gf'] + cv['gc']:.1f}.")
        if c.startswith("over"):
            partes.append(f"Pasaron de {linea:g} goles {pasan_l} de los últimos {cl['n']} de {L} y "
                          f"{pasan_v} de {cv['n']} de {V}.")
        else:
            partes.append(f"Se quedaron debajo de {linea:g} goles {cl['n'] - pasan_l} de los últimos {cl['n']} de {L} "
                          f"y {cv['n'] - pasan_v} de {cv['n']} de {V}.")
    elif c.startswith("btts"):
        partes.append(f"{L} anotó en {cl['anoto']} de sus últimos {cl['n']} y recibió gol en {cl['recibio']}; "
                      f"{V} anotó en {cv['anoto']} de {cv['n']} y recibió en {cv['recibio']}.")
    else:  # corners
        linea = o["linea"]
        pr = r["proyeccion"]
        tl = [t for t in cl["totales_corners"]]
        tv = [t for t in cv["totales_corners"]]
        pasan = sum(t > linea for t in tl) + sum(t > linea for t in tv)
        partes.append(f"{L} saca {cl['cf']:.1f} corners por partido y le sacan {cl['cc']:.1f}; "
                      f"{V} saca {cv['cf']:.1f} y le sacan {cv['cc']:.1f}.")
        if pr:
            partes.append(f"Con eso esperamos unos {pr['corners_local'] + pr['corners_visita']:.1f} corners "
                          f"y la línea está en {linea:g}.")
        if c.startswith("over"):
            partes.append(f"Pasó de {linea:g} en {pasan} de sus últimos {len(tl) + len(tv)} partidos (sumando los dos).")
        else:
            partes.append(f"Se quedó debajo de {linea:g} en {len(tl) + len(tv) - pasan} de sus últimos "
                          f"{len(tl) + len(tv)} partidos (sumando los dos).")
        if r["liga"] == "MX":
            partes.append("Ojo: en Liga MX el modelo de corners se probó con pocos partidos (435) y su señal es "
                          "más débil que en Europa.")
        if r["liga"] == "UCL":
            partes.append("Ojo: en Champions cada equipo juega pocos partidos y enfrenta rivales de otras ligas; "
                          "los promedios de corners salen de muestras chicas.")
        if r["liga"] in COPAS:
            partes.append("Ojo: en copa los equipos grandes suelen rotar titulares y los promedios mezclan liga y "
                          "copa.")
    if r["liga"] in COPAS and c in ("1", "1X", "2", "X2"):
        partes.append("En copa el grande suele meter suplentes; la casa ya lo toma en cuenta en el momio.")
    return " ".join(partes)


def por_que_elegido(p) -> str:
    """La razón de selección, aparte de los números de los equipos."""
    if p["nivel"] == "corners":
        return (f"Nuestro modelo le da {p['p_modelo']:.0%} y la casa {p['p_casa']:.0%}. Mezclando los dos (le "
                f"creemos más a la casa) sale {p['p']:.0%}, y con momio {p['momio']:.2f} eso deja una ventaja de "
                f"{p['ventaja']:+.0%} por peso apostado.")
    fija = " Es de las más seguras del día (65%+)." if p["p_casa"] >= P_FIJA else ""
    return (f"Es lo más probable de este partido según la casa ({p['p_casa']:.0%}, ya sin su comisión) y todavía "
            f"paga {p['momio']:.2f}.{fija}")


def que_espera_modelo(r, p) -> str:
    """Lo que dice NUESTRO modelo (goles/tiros a puerta y corners de cada equipo) sobre el pick."""
    pr = r.get("proyeccion")
    pm = p.get("p_modelo")
    if not pr or pm is None or ("goles_local" not in pr and not p["clave"].endswith("corners")):
        return ("Nuestro modelo no tiene suficientes partidos de estos dos equipos en esta competición para "
                "opinar; este pick va solo con la casa.")
    L, V, c = r["local_nombre"], r["visita_nombre"], p["clave"]
    gl, gv = pr.get("goles_local"), pr.get("goles_visita")
    if c.endswith("corners"):
        txt = (f"Esperamos {pr['corners_local'] + pr['corners_visita']:.1f} corners ({L} {pr['corners_local']:.1f}, "
               f"{V} {pr['corners_visita']:.1f}) y le damos {pm:.0%} a '{p['etiqueta']}'.")
    elif c.endswith("goles"):
        txt = f"Esperamos {gl + gv:.1f} goles ({L} {gl:.1f}, {V} {gv:.1f}) y le damos {pm:.0%} a '{p['etiqueta']}'."
    elif c.startswith("btts"):
        txt = (f"Esperamos que {L} meta {gl:.1f} y {V} {gv:.1f}; a '{p['etiqueta']}' le damos {pm:.0%}.")
    else:
        pmod = probs_modelo(pr)
        txt = (f"Esperamos algo como {gl:.1f} a {gv:.1f}: {L} {pmod['1']:.0%}, empate {pmod['X']:.0%}, "
               f"{V} {pmod['2']:.0%}. A '{p['etiqueta']}' le damos {pm:.0%}.")
    d = pm - p["p_casa"]
    if abs(d) < 0.05:
        txt += f" Coincide con la casa ({p['p_casa']:.0%})."
    elif d > 0:
        txt += f" Lo vemos todavía más claro que la casa ({p['p_casa']:.0%})."
    else:
        txt += (f" Somos más cautos que la casa ({p['p_casa']:.0%})"
                + ("; en goles y ganador la casa ha sido más acertada que nuestro modelo, por eso manda ella."
                   if not c.endswith("corners") else "."))
    return txt


def _inclina(p_over, linea, cosa) -> str:
    """'el modelo se inclina por MÁS de 2.5 (58%)' o 'parejo'."""
    if p_over is None:
        return ""
    if abs(p_over - 0.5) < 0.03:
        return f"parejo en {linea:g} ({p_over:.0%} más)"
    return (f"MÁS de {linea:g} {cosa} ({p_over:.0%})" if p_over > 0.5
            else f"MENOS de {linea:g} {cosa} ({1 - p_over:.0%})")


def _lineas_modelo(mu, lineas, cosa) -> str:
    return " · ".join(_inclina(p_over_corners(mu, ln), ln, cosa) for ln in lineas)


def riesgo(r, o) -> str:
    c = o["clave"]
    if c in ("1", "2"):
        return "Un gol tempranero del otro equipo o una roja cambian todo; en fútbol hasta el favorito empata seguido."
    if c in ("1X", "X2"):
        return "Paga poco: solo vale si el momio en Draftea es igual o mejor."
    if c == "12":
        return "Si el partido se traba y llega 0-0 al final, se pierde."
    if c == "over_goles":
        return "Si nadie anota en la primera media hora, el partido suele cerrarse."
    if c == "under_goles":
        return "Un gol tempranero abre el partido y obliga al otro a atacar."
    if c.startswith("btts"):
        return "Depende de un solo gol: un penal o un error lo cambia."
    if c == "over_corners":
        return "Si un equipo se adelanta pronto y el otro no tiene con qué atacar, los corners se caen."
    return "Si el partido se vuelve de ida y vuelta o alguien necesita remontar, los corners se disparan."


# ────────────────────────────────────────────────────────────
# Reporte Word / PDF / Telegram
# ────────────────────────────────────────────────────────────
def _hora_local(iso):
    if not iso:
        return ""
    try:
        # hora del centro de México (UTC-6, sin horario de verano desde 2022), con el día: los partidos
        # nocturnos de Liga MX caen en la fecha UTC del día siguiente
        t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00")) - dt.timedelta(hours=6)
        dias = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
        return f"{dias[t.weekday()]} {t.day} · {t.strftime('%H:%M')}"
    except ValueError:
        return ""


def _pendiente(r) -> bool:
    """El partido todavía no empieza (para mandar a media jornada solo lo que falta)."""
    if not r.get("hora"):
        return True
    return dt.datetime.fromisoformat(r["hora"].replace("Z", "+00:00")) > dt.datetime.now(dt.timezone.utc)


def generar(fecha: str, solo_restantes: bool = False) -> Path:
    import reporte_deportes as rd
    from docx.shared import Pt, RGBColor
    from nba_reporte_word import AZUL, GRIS, VERDE, ROJO, _sin_bordes, _sombrear, _texto, _titulo_seccion, _vinieta

    regs = [r for r in _leer() if r["fecha"] == fecha and (not solo_restantes or _pendiente(r))]
    regs.sort(key=lambda r: (r["hora"] or "", r["liga"]))
    vivos = {r["game_id"] for r in regs}
    probables = [p for p in picks_planos(fecha, "probable") if p["registro"]["game_id"] in vivos]
    corners = [p for p in picks_planos(fecha, "corners") if p["registro"]["game_id"] in vivos]
    hist = picks_planos()
    doc = rd._nuevo_doc("⚽ FÚTBOL · PICKS DEL DÍA", f"{fecha}  ·  ganador, doble oportunidad, goles, ambos anotan, corners y tarjetas")
    rd._cifras(doc, [("Partidos", str(len(regs))), ("Lo más probable", str(len(probables))),
                     ("Corners", str(len(corners))),
                     ("Récord total", record([p for p in hist if p["nivel"] in ("probable", "corners")]))])

    def _gris(texto):
        run = doc.add_paragraph().add_run(texto)
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor.from_string("595959")

    fijas = [p for p in del_dia_fijas(fecha) if p["registro"]["game_id"] in vivos]
    _titulo_seccion(doc, "⭐ Fijas de hoy")
    if not fijas:
        doc.add_paragraph("Hoy ningún pick llega al 65% con momio de 1.30 o más. Mejor ir con poco o solo verlos.")
    else:
        _gris(f"Las {len(fijas)} más seguras del día (65% o más según la casa, momio 1.30+). 'Modelo' es lo que "
              "le da nuestro modelo. Abajo viene el porqué de cada una.")
        t, an = rd._tabla(doc, ["Pick", "Partido", "Hora", "Momio", "Casa", "Modelo"], [4.6, 5.6, 2.4, 1.5, 1.5, 1.5])
        for p in fijas:
            r = p["registro"]
            f = t.add_row().cells
            _texto(f[0], p["etiqueta"], negrita=True, tam=9.5)
            _texto(f[1], f"{r['local_nombre']} vs {r['visita_nombre']} ({NOMBRE_LIGA[r['liga']]})", tam=8.5)
            _texto(f[2], _hora_local(r["hora"]), tam=8.5, centro=True)
            _texto(f[3], f"{p['momio']:.2f}", tam=9.5, centro=True)
            _texto(f[4], f"{p['p_casa']:.0%}", tam=9.5, centro=True)
            _texto(f[5], f"{p['p_modelo']:.0%}" if p.get("p_modelo") is not None else "—", tam=9.5, centro=True)
            if p["acerto"] is not None:
                _sombrear(f[0], "E8F5E9" if p["acerto"] else "FFEBEE")
        rd._anchos(t, an)
    doc.add_paragraph()

    _titulo_seccion(doc, "✅ Lo más probable hoy")
    _gris("Lo que más seguro se ve de cada partido, con momio de 1.30 o más. La probabilidad es la de la casa (le "
          "quitamos su comisión): en goles y ganador la casa sabe más que cualquier modelo nuestro, así que estos "
          "picks aciertan seguido pero no son 'regalos'. En el pasado: favoritos con 60%+ acertaron 73% y "
          "salieron tablas en dinero.")
    if not probables:
        doc.add_paragraph("Hoy ningún pick pasa el 60% con momio decente.")
    for p in sorted(probables, key=lambda p: -p["p_casa"]):
        r = p["registro"]
        t = doc.add_table(rows=1, cols=1)
        _sin_bordes(t)
        c = t.rows[0].cells[0]
        _sombrear(c, GRIS)
        _texto(c, f"{p['etiqueta']}  ·  momio {p['momio']:.2f}", negrita=True, color=AZUL, tam=12)
        _texto(c, f"{r['local_nombre']} vs {r['visita_nombre']}  ·  {NOMBRE_LIGA[r['liga']]}  ·  "
                  f"{_hora_local(r['hora'])} h  ·  casa {p['p_casa']:.0%}"
                  + (f" · modelo {p['p_modelo']:.0%}" if p.get("p_modelo") is not None else ""),
               color="404040", tam=9, nuevo=True)
        _texto(c, "¿Por qué lo elegimos? " + por_que_elegido(p), tam=9.5, nuevo=True)
        _texto(c, "Los números: " + por_que(r, p), tam=9.5, nuevo=True)
        _texto(c, "Qué espera nuestro modelo: " + que_espera_modelo(r, p), tam=9.5, nuevo=True)
        _texto(c, "Ojo: " + riesgo(r, p), tam=8.5, color="8D6E63", nuevo=True)
        if p["acerto"] is not None:
            _texto(c, "✔ ACERTÓ" if p["acerto"] else "✘ FALLÓ", negrita=True, color=VERDE if p["acerto"] else ROJO,
                   tam=9, nuevo=True)
        doc.add_paragraph().paragraph_format.space_after = Pt(0)

    _titulo_seccion(doc, "🚩 Corners (experimental)")
    _gris("Aquí sí usamos nuestro modelo: cuántos corners saca y permite cada equipo. Probado con 5,750 partidos, "
          "cuando el modelo está muy seguro acierta 58-66%, pero no tenemos momios viejos de corners para saber si la "
          "casa ya lo sabe. Se apuesta poquito hasta tener récord.")
    if not corners:
        doc.add_paragraph("Hoy ninguna línea de corners se ve fuera de lugar.")
    for p in corners:
        r = p["registro"]
        t = doc.add_table(rows=1, cols=1)
        _sin_bordes(t)
        c = t.rows[0].cells[0]
        _sombrear(c, GRIS)
        _texto(c, f"{p['etiqueta']}  ·  momio {p['momio']:.2f}", negrita=True, color=AZUL, tam=12)
        _texto(c, f"{r['local_nombre']} vs {r['visita_nombre']}  ·  {NOMBRE_LIGA[r['liga']]}  ·  "
                  f"{_hora_local(r['hora'])} h  ·  modelo {p['p_modelo']:.0%} vs casa {p['p_casa']:.0%}",
               color="404040", tam=9, nuevo=True)
        _texto(c, "¿Por qué lo elegimos? " + por_que_elegido(p), tam=9.5, nuevo=True)
        _texto(c, "Los números: " + por_que(r, p), tam=9.5, nuevo=True)
        _texto(c, "Qué espera nuestro modelo: " + que_espera_modelo(r, p), tam=9.5, nuevo=True)
        _texto(c, "Ojo: " + riesgo(r, p), tam=8.5, color="8D6E63", nuevo=True)
        doc.add_paragraph().paragraph_format.space_after = Pt(0)

    _titulo_seccion(doc, "📋 Todos los partidos")
    _gris("En goles, corners y tarjetas va hacia dónde se inclina NUESTRO modelo y con qué probabilidad. Tarjetas = "
          "amarillas + rojas; nuestra fuente no trae momios de tarjetas, así que compara con la línea de Draftea. "
          "Probado con 2,255 partidos de Europa: cuando dice 70-75% acierta 66-73%. No toma en cuenta al árbitro.")
    for r in regs:
        t = doc.add_table(rows=1, cols=1)
        _sin_bordes(t)
        c = t.rows[0].cells[0]
        _sombrear(c, GRIS)
        _texto(c, f"{r['local_nombre']} vs {r['visita_nombre']}", negrita=True, color=AZUL, tam=11)
        cx = r["contexto"]
        sub = f"{NOMBRE_LIGA[r['liga']]} · {_hora_local(r['hora'])} h"
        if cx["tabla_local"] and cx["tabla_visita"]:
            sub += (f" · {r['local_nombre']} {cx['tabla_local']['lugar']}° ({cx['local']['forma'] if cx['local'] else ''})"
                    f" vs {r['visita_nombre']} {cx['tabla_visita']['lugar']}° ({cx['visita']['forma'] if cx['visita'] else ''})")
        _texto(c, sub, color="404040", tam=8.5, nuevo=True)
        ops = {o["clave"]: o for o in r["opciones"]}
        lineas = []
        if all(k in ops for k in ("1", "X", "2")):
            lineas.append(f"Ganador (casa): {r['local_nombre']} {ops['1']['p_casa']:.0%} ({ops['1']['momio']:.2f}) · "
                          f"empate {ops['X']['p_casa']:.0%} ({ops['X']['momio']:.2f}) · {r['visita_nombre']} "
                          f"{ops['2']['p_casa']:.0%} ({ops['2']['momio']:.2f})")
        if "1X" in ops and "X2" in ops:
            lineas.append(f"Doble oportunidad: {ops['1X']['etiqueta']} {ops['1X']['p_casa']:.0%} "
                          f"({ops['1X']['momio']:.2f}) · {ops['X2']['etiqueta']} {ops['X2']['p_casa']:.0%} "
                          f"({ops['X2']['momio']:.2f})")
        pr = r["proyeccion"]
        if "over_goles" in ops:
            o, u = ops["over_goles"], ops["under_goles"]
            txt = (f"Goles {o['linea']:g}: más {o['p_casa']:.0%} ({o['momio']:.2f}) · menos {u['p_casa']:.0%} "
                   f"({u['momio']:.2f})")
            if pr and "goles_local" in pr:
                txt += (f" · esperamos {pr['goles_local'] + pr['goles_visita']:.1f} goles → el modelo: "
                        + _inclina(o["p_modelo"], o["linea"], "goles"))
            lineas.append(txt)
        if "btts_si" in ops:
            lineas.append(f"Ambos anotan: sí {ops['btts_si']['p_casa']:.0%} ({ops['btts_si']['momio']:.2f}) · "
                          f"no {ops['btts_no']['p_casa']:.0%} ({ops['btts_no']['momio']:.2f})")
        if "over_corners" in ops:
            o = ops["over_corners"]
            txt = f"Corners {o['linea']:g}: más {o['p_casa']:.0%} ({o['momio']:.2f}) · menos {ops['under_corners']['p_casa']:.0%} ({ops['under_corners']['momio']:.2f})"
            if pr:
                txt += (f" · esperamos {pr['corners_local'] + pr['corners_visita']:.1f} "
                        f"({r['local_nombre']} {pr['corners_local']:.1f}, {r['visita_nombre']} {pr['corners_visita']:.1f})"
                        f" → el modelo: " + _inclina(o["p_modelo"], o["linea"], "corners"))
            lineas.append(txt)
        elif pr:
            mu = pr["corners_local"] + pr["corners_visita"]
            base = math.floor(mu) + 0.5
            lineas.append(f"Corners (sin momio de la casa): esperamos {mu:.1f} ({r['local_nombre']} "
                          f"{pr['corners_local']:.1f}, {r['visita_nombre']} {pr['corners_visita']:.1f}) → "
                          + _lineas_modelo(mu, (base - 1, base, base + 1), "corners"))
        if pr and pr.get("tarjetas_local") is not None:
            mu = pr["tarjetas_local"] + pr["tarjetas_visita"]
            base = math.floor(mu) + 0.5
            lineas.append(f"Tarjetas: esperamos {mu:.1f} ({r['local_nombre']} {pr['tarjetas_local']:.1f}, "
                          f"{r['visita_nombre']} {pr['tarjetas_visita']:.1f}) → "
                          + _lineas_modelo(mu, (base - 1, base, base + 1), "tarjetas"))
        if pr and pr.get("parcial"):
            lineas.append(f"Corners y tarjetas estimados: {', '.join(pr['pocos_datos'])} casi no tiene partidos en "
                          "nuestro historial, así que lo contamos como un equipo promedio. Tómalo con pinzas.")
        for ln in lineas:
            _texto(c, "• " + ln, tam=8.5, nuevo=True)
        elegidos = [p for p in r["picks"]]
        if elegidos:
            _texto(c, "Pick: " + " · ".join(ops[p["clave"]]["etiqueta"] for p in elegidos), negrita=True,
                   color=VERDE, tam=9, nuevo=True)
        if r["resultado_real"]:
            res = r["resultado_real"]
            _texto(c, f"Resultado: {res['goles_local']}-{res['goles_visita']}"
                      + (f", {res['corners_total']:.0f} corners" if res.get("corners_total") is not None else "")
                      + (f", {res['tarjetas_total']:.0f} tarjetas" if res.get("tarjetas_total") is not None else ""),
                   color="404040", tam=8.5, nuevo=True)
        doc.add_paragraph().paragraph_format.space_after = Pt(0)

    _titulo_seccion(doc, "Cómo jugarlo")
    _vinieta(doc, "sencillas y con poco dinero. Si juntas 'lo más probable' en un parlay, cada pata le quita "
                  "probabilidad: 3 de 70% juntas son 34%.", "Mejor: ")
    _vinieta(doc, "si en Draftea el momio es menor al que sale aquí, ya no conviene. La línea de goles/corners "
                  "también tiene que ser la misma o más fácil.", "Momio mínimo: ")
    _vinieta(doc, "no metas dos picks del mismo partido que dependan de lo mismo (ej. 'más de 2.5 goles' y "
                  "'ambos anotan'): si falla uno suele fallar el otro.", "Ojo: ")

    _titulo_seccion(doc, "¿Cómo le ha ido?")
    t, an = rd._tabla(doc, ["Tipo / mercado", "Récord"], [8, 6])
    filas = [("Lo más probable", [p for p in hist if p["nivel"] == "probable"]),
             ("Corners (experimental)", [p for p in hist if p["nivel"] == "corners"])]
    filas += [(f"   {m}", [p for p in hist if p["mercado"] == m])
              for m in ("Ganador", "Doble oportunidad", "Goles", "Ambos anotan", "Corners")]
    for nombre, ps in filas:
        f = t.add_row().cells
        _texto(f[0], nombre, tam=9.5, negrita=not nombre.startswith(" "))
        _texto(f[1], record(ps), tam=9.5, centro=True)
    rd._anchos(t, an)
    _gris("Modelo de mercados de fútbol nuevo (desde 2026-12-03). Un récord con menos de 30 picks no demuestra nada.")

    SALIDA.mkdir(exist_ok=True)
    path = SALIDA / f"futbol_picks_{fecha}{'_restantes' if solo_restantes else ''}.docx"
    doc.save(path)
    print(f"Word guardado en {path}")
    return path


def del_dia_fijas(fecha: str) -> list[dict]:
    """Fijas = las más seguras de 'lo más probable' (65%+ en la casa), máximo 3."""
    ps = sorted(picks_planos(fecha, "probable"), key=lambda p: -p["p_casa"])
    return [p for p in ps if p["p_casa"] >= P_FIJA][:MAX_FIJAS]


def texto_telegram(fecha: str, solo_restantes: bool = False) -> str:
    vivos = {r["game_id"] for r in _leer() if r["fecha"] == fecha and (not solo_restantes or _pendiente(r))}
    fijas = [p for p in del_dia_fijas(fecha) if p["registro"]["game_id"] in vivos]
    ids_fijas = {(p["registro"]["game_id"], p["clave"]) for p in fijas}
    probables = [p for p in sorted(picks_planos(fecha, "probable"), key=lambda p: -p["p_casa"])
                 if (p["registro"]["game_id"], p["clave"]) not in ids_fijas and p["registro"]["game_id"] in vivos]
    corners = [p for p in picks_planos(fecha, "corners") if p["registro"]["game_id"] in vivos]
    n = len(vivos)
    t = f"⚽ Fútbol — picks del {fecha}" + (" (los que faltan)" if solo_restantes else "") + "\n\n"
    if fijas:
        t += "⭐ Fijas:\n" + "\n".join(
            f"• {p['etiqueta']} ({p['partido']}, {_hora_local(p['registro']['hora'])}) — {p['p_casa']:.0%}, "
            f"momio {p['momio']:.2f}" for p in fijas) + "\n\n"
    if probables:
        t += "✅ Lo más probable:\n" + "\n".join(
            f"• {p['etiqueta']} ({p['partido']}) — {p['p_casa']:.0%}, momio {p['momio']:.2f}" for p in probables)
    elif not fijas:
        t += "Hoy nada pasa el 60% con momio decente."
    if corners:
        t += "\n\n🚩 Corners (experimental):\n" + "\n".join(
            f"• {p['etiqueta']} ({p['partido']}) — momio {p['momio']:.2f}" for p in corners)
    t += f"\n\n{n} partidos analizados en el PDF. Sencillas y con poco dinero."
    return t


def corrida_diaria(fecha: str) -> list[dict]:
    print(f"=== Fútbol mercados {fecha} ===")
    reconciliar()
    regs = registrar(fecha)
    resumen()
    return regs


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cmd = args[0] if args else "dia"
    manana = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    fecha = args[1] if len(args) > 1 else manana
    if cmd == "dia":
        corrida_diaria(fecha)
    elif cmd == "reporte":
        rest = "--restantes" in sys.argv
        path = generar(fecha, solo_restantes=rest)
        if "--sin-enviar" not in sys.argv:
            import nba_picks_davion as nd
            nd.enviar_telegram(nd.a_pdf(path), texto_telegram(fecha, solo_restantes=rest))
    elif cmd == "reconciliar":
        reconciliar()
    elif cmd == "resumen":
        resumen()
    else:
        print(__doc__)
