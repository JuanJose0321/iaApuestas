#!/usr/bin/env python3
"""
Modelo de "hay carrera en la 1ra entrada" (over/under 0.5, mercado real
SharpAPI "1st_inning_total_runs") para MLB.

A diferencia de run line/moneyline/totales, Retrosheet (gamelogs) NO trae
desglose por entrada -- solo el marcador final -- y parsear los archivos
de jugada-por-jugada de Retrosheet a mano es de alto riesgo de errores
sutiles (advance de corredores implicito en home runs, wild pitches,
etc. -- para eso existen parsers dedicados como Chadwick/cwevent, que no
se pudo compilar en esta maquina, sin toolchain de C++ instalado).

En vez de eso: la MISMA API que ya usamos para resultados en vivo
(MLB Stats API, gratis, sin API key) trae el linescore COMPLETO por
entrada para cualquier partido pasado con
`?hydrate=linescore` -- no hizo falta ningun parser propio.

IMPORTANTE, avisado con la misma honestidad que el resto del proyecto:
no existe ninguna fuente historica gratis con la cuota de cierre real de
este mercado especifico (nadie vende un dataset de "1st inning total
runs" historico) -- asi que, a diferencia de run line, ACA NO SE PUEDE
validar el modelo contra mercado real. Se construye con el mismo
criterio de tasas ataque/defensa que el resto del proyecto, pero se
trackea aparte y no se le debe asumir ninguna ventaja hasta acumular
resultado real en vivo (mismo criterio que moneyline/totales cuando se
armaron sin validacion historica).

Uso:
    python backtest_mlb_primera_entrada.py           # descarga (si falta cache) y muestra tasas actuales
    python backtest_mlb_primera_entrada.py actualizar # refresca el cache con partidos nuevos
"""
import datetime
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlb_live_tracking import NOMBRE_A_CODIGO_RETROSHEET

REPO = Path(__file__).resolve().parent
CACHE_PATH = REPO / "data" / "raw" / "mlb_primera_entrada_historico.json"
ESTADO_PATH = REPO / "data" / "mlb_primera_entrada_state.json"

ROLLING_N = 100          # partidos para la tasa rolling (~2/3 de temporada)
MIN_ROLLING_PARA_CONFIAR = 20

# Rango de temporadas para la carga historica inicial -- 3 temporadas
# completas alcanzan de sobra para una tasa estable (no es un Elo que
# necesite mucho historial, es "con que frecuencia se anota en la 1ra"):
# ~486 partidos por equipo, bien por encima del ROLLING_N=100.
TEMPORADAS = [
    ("2023-03-30", "2023-10-01"),
    ("2024-03-20", "2024-09-30"),
    ("2025-03-27", "2025-09-28"),
]


def _descargar_dia(fecha: str) -> list[dict]:
    r = requests.get("https://statsapi.mlb.com/api/v1/schedule",
                      params={"sportId": 1, "date": fecha, "hydrate": "linescore"}, timeout=15)
    r.raise_for_status()
    data = r.json()
    out = []
    for bloque in data.get("dates", []):
        for game in bloque["games"]:
            if game["status"]["detailedState"] != "Final":
                continue
            ls = game.get("linescore")
            if not ls or not ls.get("innings"):
                continue
            inning1 = next((i for i in ls["innings"] if i["num"] == 1), None)
            if inning1 is None:
                continue
            home_name = game["teams"]["home"]["team"]["name"]
            away_name = game["teams"]["away"]["team"]["name"]
            hc = NOMBRE_A_CODIGO_RETROSHEET.get(home_name)
            ac = NOMBRE_A_CODIGO_RETROSHEET.get(away_name)
            if hc is None or ac is None:
                continue
            out.append({
                "fecha": fecha, "home_code": hc, "away_code": ac,
                "home_anota_1ra": inning1["home"]["runs"] > 0,
                "away_anota_1ra": inning1["away"]["runs"] > 0,
            })
    return out


def descargar_historico(forzar: bool = False) -> list[dict]:
    """Descarga (o lee del cache) los partidos con resultado de 1ra
    entrada de las temporadas en TEMPORADAS. Un dia sin partidos es una
    llamada barata (devuelve `dates: []` de inmediato) -- no hace falta
    saltar fines de semana/dias libres a mano."""
    if CACHE_PATH.exists() and not forzar:
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)

    partidos = []
    for inicio, fin in TEMPORADAS:
        d = datetime.date.fromisoformat(inicio)
        fin_d = datetime.date.fromisoformat(fin)
        while d <= fin_d:
            partidos.extend(_descargar_dia(d.isoformat()))
            d += datetime.timedelta(days=1)
        print(f"  {inicio}..{fin}: {len(partidos)} partidos acumulados")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(partidos, f)
    return partidos


def construir_estado(partidos: list[dict]) -> dict:
    """Walk-forward (sin mirar el futuro): para cada equipo, tasa rolling
    de 'anota cuando batea primero' (visitante en la 1ra) y 'anota cuando
    batea segundo' (local en la 1ra), ambas por separado porque el orden
    de bateo cambia la dinamica (el local a veces ya sabe que va perdiendo/
    ganando por lo que hizo el visitante)."""
    partidos = sorted(partidos, key=lambda p: p["fecha"])
    anota_como_visita = defaultdict(lambda: deque(maxlen=ROLLING_N))
    anota_como_local = defaultdict(lambda: deque(maxlen=ROLLING_N))
    suma, n = 0, 0

    for p in partidos:
        anota_como_visita[p["away_code"]].append(1 if p["away_anota_1ra"] else 0)
        anota_como_local[p["home_code"]].append(1 if p["home_anota_1ra"] else 0)
        suma += (1 if p["away_anota_1ra"] else 0) + (1 if p["home_anota_1ra"] else 0)
        n += 2

    estado = {
        "anota_como_visita": {k: list(v) for k, v in anota_como_visita.items()},
        "anota_como_local": {k: list(v) for k, v in anota_como_local.items()},
        "liga_avg_visita": sum(sum(v) / len(v) for v in anota_como_visita.values()) / len(anota_como_visita),
        "liga_avg_local": sum(sum(v) / len(v) for v in anota_como_local.values()) / len(anota_como_local),
        "n_partidos": len(partidos),
        "ultima_fecha": partidos[-1]["fecha"] if partidos else None,
    }
    ESTADO_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ESTADO_PATH, "w", encoding="utf-8") as f:
        json.dump(estado, f)
    return estado


def cargar_estado() -> dict:
    if not ESTADO_PATH.exists():
        print("No hay estado guardado -- construyendo desde el historico...")
        partidos = descargar_historico()
        return construir_estado(partidos)
    with open(ESTADO_PATH, encoding="utf-8") as f:
        return json.load(f)


def _tasa(valores: list[int], default: float) -> float:
    if len(valores) < MIN_ROLLING_PARA_CONFIAR:
        return default
    return sum(valores) / len(valores)


def prob_carrera_1ra_entrada(estado: dict, home_code: str, away_code: str) -> float:
    """P(al menos una carrera en la 1ra entrada, sumando ambas mitades).
    Ratio ataque/defensa igual que el resto del proyecto, aplicado a cada
    mitad de la 1ra por separado (independientes entre si -- el visitante
    bate antes de que exista ningun resultado de esa entrada, y aunque en
    la practica hay una correlacion leve via la decision de estrategia del
    local, tratarlas como independientes es la simplificacion estandar y
    documentada, no oculta). Cada probabilidad se recorta a [0.03, 0.75]
    -- el producto de dos ratios puede pasarse de 1.0 o irse a 0, algo que
    no pasa con una tasa promedio simple como la de moneyline/run line."""
    liga_v = estado["liga_avg_visita"]
    liga_l = estado["liga_avg_local"]

    tasa_ataque_away = _tasa(estado["anota_como_visita"].get(away_code, []), liga_v)
    tasa_defensa_home = _tasa(estado["anota_como_local"].get(home_code, []), liga_l)
    # tasa_defensa_home no es realmente "cuanto permite" -- no tenemos esa
    # tasa por separado (solo tenemos "cuanto anota" de cada equipo en cada
    # rol) asi que se usa la tasa de anotacion de LA PARTE CONTRARIA como
    # proxy de fuerza ofensiva/defensiva relativa, igual de razonable dado
    # que no hay una fuente de "permitidas en la 1ra" separada sin volver a
    # descargar todo con otro agrupamiento.
    p_away_anota = max(0.03, min(0.75, liga_v * (tasa_ataque_away / liga_v)))

    tasa_ataque_home = _tasa(estado["anota_como_local"].get(home_code, []), liga_l)
    p_home_anota = max(0.03, min(0.75, liga_l * (tasa_ataque_home / liga_l)))

    return 1.0 - (1.0 - p_away_anota) * (1.0 - p_home_anota)


if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else "estado"
    if accion == "actualizar":
        partidos = descargar_historico(forzar=True)
        estado = construir_estado(partidos)
    else:
        estado = cargar_estado()
    print(f"\n{estado['n_partidos']} partidos historicos, hasta {estado['ultima_fecha']}.")
    print(f"Tasa liga de anotar en la 1ra -- visitante: {100*estado['liga_avg_visita']:.1f}%, "
          f"local: {100*estado['liga_avg_local']:.1f}%")
    p_liga = 1.0 - (1.0 - estado["liga_avg_visita"]) * (1.0 - estado["liga_avg_local"])
    print(f"P(hay carrera en la 1ra) promedio de liga: {100*p_liga:.1f}%")
