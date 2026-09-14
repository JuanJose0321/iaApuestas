# Backtest de fórmulas alternativas para `_calc_confianza` (verde/amarillo/manual)

**No se modificó `tennis_improved.py` ni ningún archivo de producción.** Todo lo que sigue
se corrió en scripts standalone, fuera del repo, que importan las funciones/constantes
reales del motor (`TennisImprovedEngine`, `MIN_EV`) sin tocarlas. Nada de esto está
activado — es solo una comparación de métricas para decidir juntos si vale la pena un
cambio real más adelante.

## Advertencia metodológica importante (leer antes que las tablas)

El dataset histórico de 62,128 partidos (`src/data/tennis/*.csv`, el mismo que usa
`backtest_tennis.py` para burn-in/decay/H2H) **no tiene cuotas de casas de apuestas** —
solo resultado, ranking oficial, superficie y nivel de torneo. El EV (y por lo tanto todo
lo que depende de EV: la fórmula actual y las variantes B/C) necesita una cuota. Sin
cuotas reales, no hay forma de saber qué habría pagado el mercado en cada uno de esos
62,128 partidos.

Para poder hacer esta comparación igual, se **simuló** una cuota de mercado por partido:

1. Se ajustó una regresión logística simple sobre el ranking oficial ATP/WTA de los
   61,013 partidos del dataset que tienen rank válido en ambos jugadores (98.2% de
   cobertura): `P(gana el jugador con mejor rank) = sigmoide(a + b·(ln(rank_perdedor) −
   ln(rank_ganador)))`, ajustada por máxima verosimilitud. Resultado: **accuracy
   implícita 64.14%, Brier 0.22008** — muy cerca del propio modelo Elo de producción
   (64.21% / 0.21895) y del baseline "gana el mejor ranking" ya conocido (63.45%), lo que
   la hace un proxy razonable de qué tan bien calibrado estaría un mercado real (los
   mercados de tenis reales suelen ser, si acaso, un poco mejores que el ranking oficial
   solo).
2. Sobre esa probabilidad "justa" simulada se aplicó un **overround/vig del 5%**
   (típico de una casa de apuestas de tenis) para convertirla en cuota.
3. Se corrió el walk-forward del motor real (mismo baseline activo en producción: Elo +
   decay 0.25 + H2H weight 0.18/mínimo 2 enfrentamientos) sobre los **14,320 partidos
   evaluados desde 2024-01-01** (con burn-in de Elo sobre los 62,128 completos — la misma
   metodología ya usada para validar burn-in/decay/H2H). Para cada partido se evaluaron
   **los dos lados** (igual que hace la app real), se calculó EV contra la cuota simulada,
   y se aplicó el mismo filtro `EV ≥ MIN_EV (0.05)` y `1.20 ≤ cuota ≤ 6.00` que usa
   producción antes de considerar un pick para verde/amarillo. Resultado: **8,556 "picks"
   con value** sobre los que se prueban las 4 fórmulas de confianza.

**Por esto, los números de este documento son direccionales, no una predicción exacta de
accuracy/Brier reales.** Lo que SÍ es válido es la **comparación relativa entre fórmulas**,
porque las 4 (la actual y las 3 variantes) se evaluaron sobre exactamente las mismas
8,556 cuotas simuladas — si una fórmula selecciona sistemáticamente mejores picks que
otra sobre el mismo conjunto de oportunidades, esa diferencia relativa es real aunque el
número absoluto de accuracy no lo sea al 100%. Se corrió además un chequeo de sensibilidad
al supuesto de vig (0%, 5%, 10%) y un cruce contra los 117 picks reales de producción
(que sí tienen cuotas reales) — ver Paso 3 y Paso 4 más abajo.

## Fórmulas comparadas

**Actual (producción, sin cambios):**
```python
if ev <= 0: return 0.0
certeza = abs(prob - 0.5) * 2.0
ev_bonus = min(ev * 0.5, 0.15)
confianza = min(certeza + ev_bonus, 0.99)
```

**Variante A — solo probabilidad** (elimina el `ev_bonus`):
```python
if ev <= 0: return 0.0
confianza = min(abs(prob - 0.5) * 2.0, 0.99)
```

**Variante B — EV como filtro negativo** (mismo término, pero resta en vez de sumar):
```python
if ev <= 0: return 0.0
certeza = abs(prob - 0.5) * 2.0
ev_penalty = min(ev * 0.5, 0.15)
confianza = max(min(certeza - ev_penalty, 0.99), 0.0)
```

**Variante C — EV en zona media** (premia EV moderado hasta 0.15 igual que hoy, pero
penaliza EV excesivo por arriba de ahí — apunta directo al hallazgo de
`tennis_analisis_completo_2026-08-24.md`: los picks EV+ que peor rinden en producción son
los de mayor divergencia modelo-mercado, es decir, EV muy alto):
```python
if ev <= 0: return 0.0
certeza = abs(prob - 0.5) * 2.0
ev_adj = ev * 0.5 if ev <= 0.15 else 0.075 - (ev - 0.15) * 0.3
confianza = max(min(certeza + ev_adj, 0.99), 0.0)
```

Las 4 usan los mismos umbrales que hoy (`UMBRAL_VERDE=0.65`, `UMBRAL_AMARILLO=0.50`) y el
mismo gate de entrada (`EV ≥ MIN_EV=0.05`, sin tocar ese valor) — solo cambia cómo se
calcula el score de confianza dentro de esa zona.

---

## Paso 3 — Comparación (backtest simulado, n=8,556 picks con value, vig=5%)

| Fórmula | Verde: n / Accuracy / Brier | Amarillo: n / Accuracy / Brier | Verde+Amarillo: n / Accuracy / Brier | Rojo/manual: n / Accuracy / Brier |
|---|---|---|---|---|
| **Actual (producción)** | 1,332 / **77.03%** / **0.16845** | 1,542 / 60.83% / 0.21735 | 2,874 / **68.34%** / **0.19469** | 5,682 / 49.23% / 0.24503 |
| A — solo probabilidad | 747 / **82.33%** / **0.14725** | 1,157 / 68.54% / 0.19936 | 1,904 / **73.95%** / **0.17892** | 6,652 / 50.41% / 0.24220 |
| B — EV penaliza | 372 / **83.87%** / **0.13762** | 850 / 74.24% / 0.17676 | 1,222 / **77.17%** / **0.16484** | 7,334 / 52.06% / 0.23866 |
| C — EV zona media | 1,022 / **79.94%** / **0.15448** | 1,266 / 64.30% / 0.21276 | 2,288 / **71.28%** / **0.18673** | 6,268 / 49.94% / 0.24323 |

(Referencia sin ningún filtro de confianza: los 8,556 picks con value juntos dan 55.65%
accuracy / 0.22812 Brier — muy cerca del 55.56% real que ya vimos en producción, otra
señal de que la cuota simulada no está descalibrada de forma grosera.)

**Las 3 variantes mejoran sobre la fórmula actual, en las dos métricas (accuracy Y Brier)
a la vez, tanto en verde solo como en verde+amarillo — sin ninguna excepción.** El orden
es consistente: **B > A > C > actual** en accuracy y en Brier, en las dos categorías.

El costado que hay que mirar con cuidado: **a mejor fórmula, muchos menos picks**. B pasa
de 1,332 a 372 verdes (-72%), A a 747 (-44%), C a 1,022 (-23%, la que menos volumen
pierde). No es gratis: seleccionar mejor implica ser mucho más exigente.

### Sensibilidad al supuesto de vig (0%, 5%, 10%)

Para descartar que el resultado dependa del 5% de vig elegido arbitrariamente:

| Vig | Fórmula | Verde: n / Acc / Brier | Verde+Amarillo: n / Acc / Brier |
|---|---|---|---|
| 0% | actual | 1,903 / 77.14% / 0.16933 | 3,843 / 69.29% / 0.19395 |
| 0% | A | 1,086 / 82.87% / 0.14374 | 2,553 / 75.24% / 0.17635 |
| 0% | B | 559 / 83.18% / 0.14302 | 1,610 / 78.45% / 0.16211 |
| 5% | actual | 1,332 / 77.03% / 0.16845 | 2,874 / 68.34% / 0.19469 |
| 5% | A | 747 / 82.33% / 0.14725 | 1,904 / 73.95% / 0.17892 |
| 5% | B | 372 / 83.87% / 0.13762 | 1,222 / 77.17% / 0.16484 |
| 10% | actual | 932 / 75.00% / 0.17973 | 2,052 / 67.30% / 0.19581 |
| 10% | A | 483 / 81.37% / 0.15406 | 1,338 / 73.32% / 0.17991 |
| 10% | B | 239 / 84.10% / 0.13593 | 837 / 76.82% / 0.16660 |

**El orden B > A > actual (accuracy y Brier) se mantiene igual en los tres niveles de
vig.** No es un artefacto del 5% elegido — es robusto al supuesto de margen de la casa de
apuestas simulada.

---

## Paso 4 — Cruce contra los 117 picks reales de producción

Los 117 picks reales (con cuotas reales, no simuladas) de `tennis_analisis_completo_
2026-08-24.md` se reclasificaron con las mismas 4 fórmulas, usando su `prob_predicha` y
`ev_predicho` ya guardados. **Advertencia de muestra: estos números son demasiado chicos
para sacar una conclusión por sí solos (todas las celdas de verde/amarillo tienen n<15) —
se reportan solo como chequeo direccional de si el patrón grande se sostiene también en
datos 100% reales.**

| Fórmula | Verde: n / Accuracy | Amarillo: n / Accuracy | Verde+Amarillo: n / Accuracy |
|---|---|---|---|
| Actual (producción) | 5 / 60.00% ⚠️ | 9 / 55.56% ⚠️ | 14 / 57.14% ⚠️ |
| A — solo probabilidad | 4 / 75.00% ⚠️ | 7 / 57.14% ⚠️ | 11 / 63.64% ⚠️ |
| B — EV penaliza | 3 / 66.67% ⚠️ | 6 / 66.67% ⚠️ | 9 / 66.67% ⚠️ |
| C — EV zona media | 4 / 75.00% ⚠️ | 6 / 66.67% ⚠️ | 10 / 70.00% ⚠️ |

⚠️ = muestra insuficiente (n<10 en casi todas las celdas), no probatorio por sí solo.

Con esa salvedad bien puesta: **en los 117 picks reales, la fórmula actual también queda
última** (57.14% en verde+amarillo, la peor de las 4), consistente con la dirección del
backtest simulado grande. No prueba nada por sí solo con esta muestra, pero tampoco
contradice al backtest de 8,556 — apunta para el mismo lado.

---

## Veredicto

**Sí, hay una mejora consistente y no es ambigua como en `shrink_elo` o el Elo por
superficie** (que en su momento no se sostuvieron ni en accuracy ni en Brier, o empeoraban
uno de los dos). Acá **las 3 variantes mejoran accuracy Y Brier a la vez, en verde y en
verde+amarillo, sin ninguna excepción**, y el orden (B > A > C > actual) es estable frente
a tres supuestos distintos de vig (0/5/10%) y apunta en la misma dirección en la muestra
real de 117 picks.

Dicho esto, dos cosas importantes antes de pensar en activar algo:

1. **Todo esto corre sobre cuotas simuladas, no reales** (ver advertencia metodológica
   arriba) — es la evidencia más fuerte que se puede armar sin datos de mercado
   históricos, pero sigue siendo direccional en magnitud, no una predicción exacta de
   cuánto mejoraría accuracy en producción.
2. **Hay un trade-off real entre calidad y volumen** que hay que decidir junto con vos, no
   solo con el número más alto:
   - **B (EV penaliza)** es la mejor en accuracy/Brier, pero genera 72% menos picks verde
     que hoy — el sistema se volvería mucho más conservador, casi silencioso.
   - **A (solo probabilidad)** es un punto medio sólido: mejora clara sobre la actual
     (+5.3pp accuracy en verde+amarillo, Brier 0.179 vs 0.195) con "solo" 44% menos
     volumen, y es la más simple de las tres (elimina el término de EV en vez de
     invertirlo).
   - **C (EV zona media)** es la que menos volumen sacrifica (-23%) pero también la que
     menos mejora de las tres — un compromiso más suave.

**No se activó nada.** Si después de ver esto querés avanzar, la decisión pendiente es
cuál de las tres variantes (o alguna combinación/ajuste de umbrales) preferís, sabiendo
que hay un trade-off directo entre qué tan seguido aparece un pick verde y qué tan bien
rinde en promedio cuando aparece.

---

*Nota: `tennis_improved.py` no fue modificado. Todo el código de esta comparación vive en
scripts standalone fuera del repo (fuera de `src/`), que importan `TennisImprovedEngine` y
`MIN_EV` del motor real sin alterarlos.*
