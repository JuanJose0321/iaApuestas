#!/usr/bin/env python3
"""
Backtest de mercados de fútbol más allá del 1X2: over/under de goles,
over/under de corners, ambos anotan, doble oportunidad.

Modelo: tasas por equipo (goles/corners a favor y en contra, últimos N
partidos, encogidas hacia el promedio de la liga) -> lambda local/visita ->
Poisson (goles) o binomial negativa (corners). Datos: football-data.co.uk
(data/raw/*.csv), que trae goles, corners y momios de 1X2 y O/U 2.5
(promedio de casas, antes del partido y al cierre).

Lo que se puede validar contra la casa: 1X2 (y por ende doble oportunidad)
y O/U 2.5 goles. Corners y BTTS no tienen momios históricos: solo se mide
si el modelo distingue partidos de muchos/pocos corners (calibración).

Uso:  python backtest_futbol_mercados.py
"""
import csv
import math
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

RAW = Path(__file__).resolve().parent / "data" / "raw"
LIGAS = ["E0", "SP1", "D1", "I1", "F1"]
TEMPS = ["2122", "2223", "2324", "2425", "2526", "2627"]
PRUEBA_DESDE = "2324"   # las 2 primeras temporadas solo calientan las tasas


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cargar():
    filas = []
    for liga in LIGAS:
        for t in TEMPS:
            p = RAW / f"{liga}_{t}.csv"
            if not p.exists():
                continue
            with open(p, encoding="utf-8-sig", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if not r.get("HomeTeam") or _f(r.get("FTHG")) is None:
                        continue
                    try:
                        fecha = datetime.strptime(r["Date"], "%d/%m/%Y")
                    except ValueError:
                        fecha = datetime.strptime(r["Date"], "%d/%m/%y")
                    filas.append({
                        "liga": liga, "temp": t, "fecha": fecha,
                        "h": r["HomeTeam"], "a": r["AwayTeam"],
                        "hg": int(_f(r["FTHG"])), "ag": int(_f(r["FTAG"])),
                        "hc": _f(r.get("HC")), "ac": _f(r.get("AC")),
                        "o1": _f(r.get("AvgH")), "oX": _f(r.get("AvgD")), "o2": _f(r.get("AvgA")),
                        "oO": _f(r.get("Avg>2.5")), "oU": _f(r.get("Avg<2.5")),
                    })
    filas.sort(key=lambda r: (r["fecha"], r["liga"]))
    return filas


def pois(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


def nbinom_cdf(k, mu, r):
    """P(X<=k) binomial negativa con media mu y dispersión r (var = mu + mu^2/r)."""
    p = r / (r + mu)
    s, term = 0.0, p ** r
    for i in range(k + 1):
        if i > 0:
            term *= (i - 1 + r) / i * (1 - p)
        s += term
    return s


def matriz(lh, la, n=11):
    return [[pois(i, lh) * pois(j, la) for j in range(n)] for i in range(n)]


def probs_goles(lh, la):
    m = matriz(lh, la)
    p1 = sum(m[i][j] for i in range(11) for j in range(11) if i > j)
    pX = sum(m[i][i] for i in range(11))
    p2 = 1 - p1 - pX
    tot = defaultdict(float)
    for i in range(11):
        for j in range(11):
            tot[i + j] += m[i][j]
    btts = (1 - pois(0, lh)) * (1 - pois(0, la))
    return p1, pX, p2, tot, btts


class Tasas:
    def __init__(self, n=10, k=4):
        self.n, self.k = n, k
        self.eq = defaultdict(lambda: deque(maxlen=n))
        self.liga = defaultdict(lambda: deque(maxlen=400))

    def lambdas(self, liga, h, a, campo="g"):
        L = self.liga[liga]
        if len(L) < 60:
            return None
        avg_h = sum(x[f"h{campo}"] for x in L) / len(L)
        avg_a = sum(x[f"a{campo}"] for x in L) / len(L)
        avg = (avg_h + avg_a) / 2
        eh, ea = self.eq[h], self.eq[a]
        if len(eh) < 4 or len(ea) < 4:
            return None

        def tasa(lista, clave):
            v = [x[clave] for x in lista if x[clave] is not None]
            return (sum(v) + self.k * avg) / (len(v) + self.k)

        att_h = tasa(eh, f"{campo}f") / avg
        def_h = tasa(eh, f"{campo}a") / avg
        att_a = tasa(ea, f"{campo}f") / avg
        def_a = tasa(ea, f"{campo}a") / avg
        return avg_h * att_h * def_a, avg_a * att_a * def_h

    def agregar(self, r):
        if r["hc"] is None:
            return
        self.liga[r["liga"]].append({"hg": r["hg"], "ag": r["ag"], "hc": r["hc"], "ac": r["ac"]})
        self.eq[r["h"]].append({"gf": r["hg"], "ga": r["ag"], "cf": r["hc"], "ca": r["ac"]})
        self.eq[r["a"]].append({"gf": r["ag"], "ga": r["hg"], "cf": r["ac"], "ca": r["hc"]})


def ll(p, y):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def correr(n=10, k=4, r_corners=12.0):
    filas = cargar()
    T = Tasas(n, k)
    reg = []
    for r in filas:
        lg = T.lambdas(r["liga"], r["h"], r["a"], "g")
        lc = T.lambdas(r["liga"], r["h"], r["a"], "c")
        if lg and lc and r["temp"] >= PRUEBA_DESDE:
            p1, pX, p2, tot, btts = probs_goles(*lg)
            po25 = 1 - sum(tot[i] for i in range(3))
            mu_c = lc[0] + lc[1]
            reg.append({**r, "p1": p1, "pX": pX, "p2": p2, "po25": po25, "btts": btts,
                        "mu_c": mu_c, "lg": lg,
                        "pc": {L: 1 - nbinom_cdf(int(L), mu_c, r_corners) for L in (8.5, 9.5, 10.5, 11.5)}})
        T.agregar(r)
    return reg


def evaluar_ou(reg):
    print("\n=== Over/Under 2.5 goles (vs promedio de casas) ===")
    datos = [x for x in reg if x["oO"] and x["oU"]]
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
        L = 0.0
        for x in datos:
            imp_o = (1 / x["oO"]) / (1 / x["oO"] + 1 / x["oU"])
            p = w * x["po25"] + (1 - w) * imp_o
            L += ll(p, x["hg"] + x["ag"] > 2)
        print(f"  peso modelo {w:.1f}: logloss {L / len(datos):.4f}  (n={len(datos)})")
    for w in (0.2, 0.3):
        for thr in (0.03, 0.05, 0.08):
            n = g = 0
            ganancia = 0.0
            for x in datos:
                imp_o = (1 / x["oO"]) / (1 / x["oO"] + 1 / x["oU"])
                p = w * x["po25"] + (1 - w) * imp_o
                for lado, pl, odd, gano in (("O", p, x["oO"], x["hg"] + x["ag"] > 2),
                                             ("U", 1 - p, x["oU"], x["hg"] + x["ag"] <= 2)):
                    if pl * odd - 1 > thr:
                        n += 1
                        g += gano
                        ganancia += (odd - 1) if gano else -1
            if n:
                print(f"  w={w} ventaja>{thr:.2f}: {n} apuestas, {g / n:.1%} aciertos, ROI {ganancia / n:+.1%}")


def evaluar_1x2(reg):
    print("\n=== 1X2 / doble oportunidad (vs promedio de casas) ===")
    datos = [x for x in reg if x["o1"] and x["oX"] and x["o2"]]
    for w in (0.0, 0.1, 0.2, 0.3, 1.0):
        L = 0.0
        for x in datos:
            s = 1 / x["o1"] + 1 / x["oX"] + 1 / x["o2"]
            imp = [1 / x["o1"] / s, 1 / x["oX"] / s, 1 / x["o2"] / s]
            mod = [x["p1"], x["pX"], x["p2"]]
            y = 0 if x["hg"] > x["ag"] else (1 if x["hg"] == x["ag"] else 2)
            p = w * mod[y] + (1 - w) * imp[y]
            L += -math.log(max(p, 1e-6))
        print(f"  peso modelo {w:.1f}: logloss {L / len(datos):.4f}  (n={len(datos)})")
    # doble oportunidad: el momio justo se arma con el 1X2 de la casa (Draftea lo paga con margen similar)
    for w in (0.2, 0.3):
        for thr in (0.03, 0.05):
            n = g = 0
            gan = 0.0
            for x in datos:
                s = 1 / x["o1"] + 1 / x["oX"] + 1 / x["o2"]
                imp = [1 / x["o1"] / s, 1 / x["oX"] / s, 1 / x["o2"] / s]
                mod = [x["p1"], x["pX"], x["p2"]]
                p = [w * mod[i] + (1 - w) * imp[i] for i in range(3)]
                y = 0 if x["hg"] > x["ag"] else (1 if x["hg"] == x["ag"] else 2)
                for combo in ((0, 1), (1, 2)):
                    pc = p[combo[0]] + p[combo[1]]
                    odd = 1 / ((imp[combo[0]] + imp[combo[1]]) * 1.05)   # margen típico 5%
                    if pc * odd - 1 > thr:
                        n += 1
                        ok = y in combo
                        g += ok
                        gan += (odd - 1) if ok else -1
            if n:
                print(f"  DC w={w} ventaja>{thr:.2f}: {n} apuestas, {g / n:.1%} aciertos, ROI {gan / n:+.1%}")


def evaluar_calibracion(reg, clave, real, etiqueta):
    datos = sorted(((clave(x), real(x)) for x in reg if real(x) is not None), key=lambda t: t[0])
    if not datos:
        return
    base = sum(y for _, y in datos) / len(datos)
    brier_base = sum((base - y) ** 2 for _, y in datos) / len(datos)
    brier = sum((p - y) ** 2 for p, y in datos) / len(datos)
    print(f"\n=== {etiqueta} (n={len(datos)}, frecuencia real {base:.1%}) ===")
    print(f"  Brier modelo {brier:.4f} vs siempre-promedio {brier_base:.4f}  "
          f"({'mejor' if brier < brier_base else 'peor'} {abs(1 - brier / brier_base):.1%})")
    q = len(datos) // 5
    for i in range(5):
        trozo = datos[i * q:(i + 1) * q] if i < 4 else datos[i * q:]
        pm = sum(p for p, _ in trozo) / len(trozo)
        pr = sum(y for _, y in trozo) / len(trozo)
        print(f"  quintil {i + 1}: modelo dice {pm:.1%}, pasó {pr:.1%}")


if __name__ == "__main__":
    for n, k in ((10, 4), (20, 6)):
        print(f"\n################ ventana {n} partidos, encogimiento {k} ################")
        reg = correr(n, k)
        evaluar_ou(reg)
        evaluar_1x2(reg)
        evaluar_calibracion(reg, lambda x: x["btts"], lambda x: int(x["hg"] > 0 and x["ag"] > 0), "Ambos anotan")
        for L in (9.5, 10.5):
            evaluar_calibracion(reg, lambda x, L=L: x["pc"][L],
                                lambda x, L=L: None if x["hc"] is None else int(x["hc"] + x["ac"] > L),
                                f"Corners over {L}")
