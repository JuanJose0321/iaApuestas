#!/usr/bin/env python3
"""
Resumen diario automatico de los 4 seguimientos en vivo (MLB, futbol,
NFL, tenis) -- pensado para correr una vez por dia, tarde en la noche
(despues de que terminen los partidos), via tarea programada de Windows.

Reconciliar de nuevo antes de resumir (por si algun partido tardio
todavia no se habia reconciliado en la corrida de la mañana), y despues
escribe:
  - data/resumen_diario_{fecha}.txt -- resumen completo, legible.
  - data/resumen_diario_ultimo_corto.txt -- una linea, para la
    notificacion de Windows (ver run_resumen_diario.bat).

No inventa nada si un deporte no tuvo partidos ese dia -- lo dice
explicitamente en vez de omitirlo en silencio.
"""
import datetime
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
PYTHON = sys.executable


def _leer_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _reconciliar(script: str, accion: str = "reconciliar") -> None:
    try:
        subprocess.run([PYTHON, str(REPO / script), accion], cwd=REPO,
                        capture_output=True, timeout=120)
    except Exception as e:
        print(f"  aviso: no se pudo reconciliar {script}: {e}")


def _stats(registros: list[dict], fecha: str) -> dict:
    del_dia = [r for r in registros if r["fecha"] == fecha]
    reconciliados = [r for r in del_dia if r.get("acerto") is not None]
    pendientes = len(del_dia) - len(reconciliados)
    aciertos = sum(1 for r in reconciliados if r["acerto"])
    return {"total": len(del_dia), "reconciliados": len(reconciliados),
            "aciertos": aciertos, "pendientes": pendientes,
            "fallos_detalle": [r for r in reconciliados if not r["acerto"]]}


def _linea_mercado(nombre: str, st: dict) -> str:
    if st["total"] == 0:
        return f"  {nombre}: sin partidos hoy"
    if st["reconciliados"] == 0:
        return f"  {nombre}: {st['total']} partidos, ninguno reconciliado todavia"
    pct = 100 * st["aciertos"] / st["reconciliados"]
    extra = f" ({st['pendientes']} pendientes)" if st["pendientes"] else ""
    return f"  {nombre}: {st['aciertos']}/{st['reconciliados']} aciertos ({pct:.1f}%){extra}"


def main() -> None:
    fecha = datetime.date.today().isoformat()
    lineas = [f"=== Resumen diario de picks -- {fecha} ===", ""]
    cortas = []

    print("Reconciliando los 4 seguimientos antes de resumir...")
    _reconciliar("mlb_live_tracking.py")
    _reconciliar("futbol_live_tracking.py")
    _reconciliar("nfl_live_tracking.py")
    _reconciliar("tennis_live_tracking.py")

    # --- MLB ---
    lineas.append("MLB")
    rl = _stats(_leer_jsonl(REPO / "data" / "mlb_live_predictions.jsonl"), fecha)
    ml = _stats(_leer_jsonl(REPO / "data" / "mlb_live_predictions_moneyline.jsonl"), fecha)
    tot = _stats(_leer_jsonl(REPO / "data" / "mlb_live_predictions_totales.jsonl"), fecha)
    pe = _stats(_leer_jsonl(REPO / "data" / "mlb_live_predictions_primera_entrada.jsonl"), fecha)
    lineas.append(_linea_mercado("Run Line", rl))
    lineas.append(_linea_mercado("Moneyline", ml))
    lineas.append(_linea_mercado("Totales", tot))
    lineas.append(_linea_mercado("Primera entrada", pe))
    if ml["reconciliados"]:
        cortas.append(f"MLB ML {ml['aciertos']}/{ml['reconciliados']}")
    lineas.append("")

    # --- Futbol ---
    lineas.append("FUTBOL")
    fb = _stats(_leer_jsonl(REPO / "data" / "futbol_live_predictions.jsonl"), fecha)
    lineas.append(_linea_mercado("1X2", fb))
    if fb["reconciliados"]:
        cortas.append(f"Futbol {fb['aciertos']}/{fb['reconciliados']}")
    lineas.append("")

    # --- NFL ---
    lineas.append("NFL")
    nfl_ml = _stats(_leer_jsonl(REPO / "data" / "nfl_live_predictions_moneyline.jsonl"), fecha)
    nfl_sp = _stats(_leer_jsonl(REPO / "data" / "nfl_live_predictions_spread.jsonl"), fecha)
    nfl_tot = _stats(_leer_jsonl(REPO / "data" / "nfl_live_predictions_totales.jsonl"), fecha)
    lineas.append(_linea_mercado("Moneyline", nfl_ml))
    lineas.append(_linea_mercado("Spread", nfl_sp))
    lineas.append(_linea_mercado("Totales", nfl_tot))
    if nfl_ml["reconciliados"]:
        cortas.append(f"NFL ML {nfl_ml['aciertos']}/{nfl_ml['reconciliados']}")
    lineas.append("")

    # --- Tenis ---
    lineas.append("TENIS")
    tn = _stats(_leer_jsonl(REPO / "data" / "tennis_live_predictions.jsonl"), fecha)
    lineas.append(_linea_mercado("Moneyline", tn))
    if tn["reconciliados"]:
        cortas.append(f"Tenis {tn['aciertos']}/{tn['reconciliados']}")
    lineas.append("")

    # --- Detalle de fallos (para leer con calma, no solo el numero) ---
    lineas.append("Fallos de hoy:")
    hubo_fallos = False
    for nombre, st, campo_home, campo_away in (
        ("MLB Run Line", rl, "home_code", "away_code"),
        ("MLB Moneyline", ml, "home_code", "away_code"),
        ("MLB Totales", tot, "home_code", "away_code"),
        ("MLB Primera entrada", pe, "home_code", "away_code"),
        ("Futbol", fb, "home_code", "away_code"),
        ("NFL Moneyline", nfl_ml, "home_code", "away_code"),
        ("NFL Spread", nfl_sp, "home_code", "away_code"),
        ("NFL Totales", nfl_tot, "home_code", "away_code"),
    ):
        for r in st["fallos_detalle"]:
            hubo_fallos = True
            lineas.append(f"  [{nombre}] {r[campo_home]} vs {r[campo_away]} -- pick: {r['pick']}, "
                          f"resultado real: {r.get('resultado_real')}")
    for r in tn["fallos_detalle"]:
        hubo_fallos = True
        lineas.append(f"  [Tenis] {r['jugador_home']} vs {r['jugador_away']} -- pick: {r['pick']}, "
                      f"ganador real: {r.get('resultado_real', {}).get('ganador')}")
    if not hubo_fallos:
        lineas.append("  (ninguno reconciliado con fallo todavia)")

    contenido = "\n".join(lineas)
    out_path = REPO / "data" / f"resumen_diario_{fecha}.txt"
    out_path.write_text(contenido, encoding="utf-8")
    print(contenido)

    corta = f"Resumen {fecha}: " + (", ".join(cortas) if cortas else "sin partidos reconciliados todavia")
    (REPO / "data" / "resumen_diario_ultimo_corto.txt").write_text(corta, encoding="utf-8")
    print(f"\nGuardado en {out_path}")


if __name__ == "__main__":
    main()
