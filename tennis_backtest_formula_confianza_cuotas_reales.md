# Revalidación con cuotas reales — fórmulas de `_calc_confianza`

**No se modificó `tennis_improved.py` ni ningún archivo de producción.** Igual que la vez
pasada, todo corrió en scripts standalone fuera del repo que importan las funciones/
constantes reales del motor sin tocarlas. Nada de esto está activado.

## Resumen ejecutivo

El backtest anterior (`tennis_backtest_formula_confianza.md`) tuvo que **simular** las
cuotas de mercado (regresión logística sobre ranking oficial) porque el dataset de 62,128
partidos no tenía cuotas reales. Con **cuotas reales de Tennis-Data.co.uk** (51,864
partidos cruzados, 83.5% de cobertura), el resultado se confirma en la comparación
*relativa* entre fórmulas (mismo orden B > A > C > actual), pero aparece un hallazgo mucho
más importante y más preocupante que el propio ranking de fórmulas: **el conjunto completo
de picks que el modelo marca con EV positivo (≥5%), medido contra cuotas reales de casas de
apuestas, acierta solo 40.17% (Bet365) / 40.75% (Avg de mercado) — por debajo de cara o
cruz.** Con la cuota simulada por ranking ese mismo conjunto daba 55.65%. La diferencia es
la noticia central de este documento — ver Paso 4.

---

## Paso 1 — Descarga de datos

Fuente: **Tennis-Data.co.uk** (`http://www.tennis-data.co.uk/alldata.php`). El sitio es
accesible por HTTP plano (su HTTPS tiene un handshake TLS roto — `SSL routines:
TLSV1_ALERT_INTERNAL_ERROR` — así que se usó `http://` directo). Los archivos son Excel
(`.xlsx`) por año y por tour, listados directamente en `/alldata.php` como
`http://www.tennis-data.co.uk/<año>/<año>.xlsx` (ATP) y `http://www.tennis-data.co.uk/
<año>w/<año>.xlsx` (WTA) — no hizo falta ningún ajuste de enfoque más allá de eso.
`notes.txt` (la referencia de columnas) dio timeout de forma consistente y no se pudo
descargar, pero las columnas de las cuotas son autoexplicativas (`B365W`/`B365L` = cuota
Bet365 al ganador/perdedor real, `AvgW`/`AvgL` = cuota promedio de mercado, `PSW`/`PSL` =
Pinnacle, `MaxW`/`MaxL` = mejor cuota disponible) y coinciden con el mismo esquema que ya
se usa para fútbol en este proyecto.

Se descargaron los 24 archivos (ATP 2015–2026 + WTA 2015–2026, 12 años cada uno — todo el
rango disponible que se solapa con nuestro dataset de 62,128 partidos):

| | Filas | Cobertura de cuotas |
|---|---|---|
| Combinado ATP+WTA | 57,312 partidos | B365: 99.6% · Avg: 99.9% · Pinnacle: 92.6% · Max: 99.9% |

Sin bloqueos ni necesidad de improvisar alternativas — dos descargas individuales (WTA
2017 y 2024) fallaron en el primer intento por un problema transitorio de escritura local,
se reintentaron y funcionaron al toque.

---

## Paso 2 — Cruce contra los 62,128 partidos históricos

**Metodología de matching:** los archivos de Tennis-Data.co.uk identifican jugadores como
`"Apellido Inicial."` (ej. `"Van Assche L."`), mientras que nuestro dataset usa nombre
completo (`"Luca Van Assche"`). Se cruzó por **último token del apellido + inicial del
nombre**, con ventana de fecha de ±25 días (la fecha de Tennis-Data.co.uk es la fecha real
del partido, día a día dentro del torneo; la de nuestro dataset es la fecha de INICIO del
torneo — pueden diferir hasta ~2-3 semanas en un Grand Slam). Con múltiples candidatos en
la ventana, se tomó el más cercano en fecha — mismo criterio de coincidencia flexible que
ya se usó en otros cruces de este proyecto (ej. género por apellido en el análisis de
picks reales).

**Validación de calidad del cruce:** sobre una muestra aleatoria de 500 partidos
matcheados, se comparó el ranking oficial del ganador reportado por Tennis-Data.co.uk
contra el mismo campo en nuestro dataset (fuentes independientes) — **solo 1 de 498
casos comparables (0.2%) tuvo una diferencia de ranking mayor a 30 puestos**, lo que da
alta confianza en que el cruce está emparejando los partidos correctos y no hay
mezcla sistemática.

### Cobertura total

| | Partidos | Con cuota real | Cobertura |
|---|---|---|---|
| Dataset histórico completo (62,128) | 62,128 | 51,864 | **83.5%** |
| Ventana evaluada por el backtest (≥2024-01-01, n=14,320) | 14,320 | 12,934 | **90.3%** |

### Cobertura por año

| Año | Partidos | Con cuota | % |
|---|---|---|---|
| 2015 | 5,594 | 4,452 | 79.6% |
| 2016 | 5,864 | 4,470 | 76.2% |
| 2017 | 5,773 | 4,534 | 78.5% |
| 2018 | 5,829 | 4,763 | 81.7% |
| 2019 | 5,373 | 4,463 | 83.1% |
| 2020 | 2,738 | 2,145 | 78.3% |
| 2021 | 5,330 | 4,566 | 85.7% |
| 2022 | 5,511 | 4,633 | 84.1% |
| 2023 | 5,796 | 4,809 | 83.0% |
| 2024 | 5,724 | 4,870 | 85.1% |
| 2025 | 5,080 | 4,767 | 93.8% |
| 2026 (parcial) | 3,516 | 3,297 | 93.8% |

### Cobertura por género y por nivel de torneo

| Género | Partidos | Con cuota | % |
|---|---|---|---|
| ATP (M) | 32,102 | 27,034 | 84.2% |
| WTA (F) | 30,026 | 24,735 | 82.4% |

| Nivel | Partidos | Con cuota | % |
|---|---|---|---|
| Grand Slam | 11,684 | 10,790 | 92.3% |
| Masters 1000 | 6,631 | 6,143 | 92.6% |
| WTA1000 | 3,730 | 3,492 | 93.6% |
| WTA500 | 840 | 814 | 96.9% |
| ATP500 | 884 | 808 | 91.4% |
| ATP250 | 1,432 | 1,317 | 92.0% |
| WTA250 | 1,171 | 1,088 | 92.9% |
| A (tour ATP genérico) | 14,871 | 13,142 | 88.4% |
| I (WTA International) | 8,995 | 7,707 | 85.7% |
| P (WTA Premier) | 5,442 | 4,761 | 87.5% |
| PM (WTA Premier Mandatory) | 1,305 | 1,112 | 85.2% |
| WTA Finals | 75 | 71 | 94.7% |
| W | 290 | 267 | 92.1% |
| Masters Cup | 15 | 11 | 73.3% |
| F (torneos de equipos/finales, categoría chica) | 347 | 246 | 70.9% |
| **D (Davis Cup)** | 4,160 | 0 | **0.0%** |
| **O (Olimpiadas/otros equipos)** | 256 | 0 | **0.0%** |

Los dos huecos de cobertura real (no un error de cruce): **Davis Cup y Olimpiadas no están
cubiertos por Tennis-Data.co.uk** — son competencias por equipos, fuera del alcance de esa
fuente de cuotas. Fuera de esas dos categorías (4,416 partidos, 7.1% del total), la
cobertura es uniformemente alta (76–97%) en todos los años, ambos tours y todos los demás
niveles de torneo — no hay ningún sesgo evidente de qué tipo de partido quedó sin cuota.

---

## Paso 3 — Backtest de las 4 fórmulas con EV real (n=12,934 partidos evaluados, ambos lados)

Mismo walk-forward que la vez pasada (baseline de producción: Elo + decay 0.25 + H2H
weight 0.18/mínimo 2), mismo gate de entrada (`EV ≥ MIN_EV=0.05`, `1.20 ≤ cuota ≤ 6.00`,
sin tocar esos valores), mismas 4 fórmulas — pero el EV ahora se calculó contra la cuota
**real** de cada partido (Bet365 y, por separado, el promedio de mercado, como dos fuentes
independientes de la misma cuota real).

**Como referencia de calibración: el modelo, evaluado SIN ningún filtro de EV, sobre los
mismos partidos (ambos lados, n=25,868) da 64.28% accuracy / Brier 0.21868** — prácticamente
idéntico al valor de referencia ya conocido (64.21%/0.21895), confirmando que el pipeline
de este script está bien calculado y no hay un bug en la comparación que sigue.

### Con cuota Bet365 (n=7,139 picks con EV≥5% real)

| Fórmula | Verde: n / Acc / Brier | Amarillo: n / Acc / Brier | Verde+Amarillo: n / Acc / Brier | Rojo: n / Acc / Brier |
|---|---|---|---|---|
| **Actual (producción)** | 689 / 57.62% / 0.22559 | 1,258 / 37.44% / 0.22697 | 1,947 / **44.58%** / **0.22648** | 5,192 / 38.52% / 0.24682 |
| A — solo probabilidad | 310 / 73.23% / 0.21479 | 766 / 46.48% / 0.21999 | 1,076 / **54.18%** / **0.21849** | 6,063 / 37.69% / 0.24532 |
| B — EV penaliza | 162 / 76.54% / 0.19524 | 450 / 56.89% / 0.22855 | 612 / **62.09%** / **0.21973** | 6,527 / 38.12% / 0.24329 |
| C — EV zona media | 503 / 65.21% / 0.21913 | 919 / 44.29% / 0.22089 | 1,422 / **51.69%** / **0.22027** | 5,717 / 37.31% / 0.24650 |

Referencia sin filtro de confianza: los 7,139 picks con EV≥5% real (Bet365) juntos dan
**40.17% accuracy / 0.24127 Brier**.

### Con cuota Avg (promedio de mercado, n=6,890 picks con EV≥5% real)

| Fórmula | Verde: n / Acc / Brier | Amarillo: n / Acc / Brier | Verde+Amarillo: n / Acc / Brier | Rojo: n / Acc / Brier |
|---|---|---|---|---|
| **Actual (producción)** | 670 / 60.45% / 0.23016 | 1,112 / 39.12% / 0.22939 | 1,782 / **47.14%** / **0.22968** | 5,108 / 38.53% / 0.24675 |
| A — solo probabilidad | 319 / 73.98% / 0.20914 | 713 / 48.39% / 0.22523 | 1,032 / **56.30%** / **0.22026** | 5,858 / 38.02% / 0.24622 |
| B — EV penaliza | 160 / 76.25% / 0.19718 | 449 / 60.58% / 0.21172 | 609 / **64.70%** / **0.20790** | 6,281 / 38.43% / 0.24567 |
| C — EV zona media | 506 / 66.80% / 0.21873 | 828 / 45.77% / 0.22462 | 1,334 / **53.75%** / **0.22238** | 5,556 / 37.63% / 0.24712 |

Referencia sin filtro: los 6,890 picks con EV≥5% real (Avg) juntos dan **40.75% accuracy
/ 0.24233 Brier**.

---

## Paso 4 — ¿Se confirma lo que vimos con cuotas simuladas?

**El orden relativo entre fórmulas SÍ se confirma exactamente igual: B > A > C > actual**,
en accuracy y en Brier, en verde+amarillo, con las dos fuentes de cuota real (Bet365 y
Avg). Eso no cambió.

**Lo que sí cambia, y mucho, es la magnitud — y lo que revela sobre el EV en sí, no solo
sobre la fórmula:**

| | Simulado (ranking) | Real (Bet365) | Real (Avg) |
|---|---|---|---|
| "Todos los picks con EV≥5%" (sin filtro de confianza) | 55.65% | **40.17%** | **40.75%** |
| Actual, verde+amarillo | 68.34% | 44.58% | 47.14% |
| A, verde+amarillo | 73.95% | 54.18% | 56.30% |
| B, verde+amarillo | 77.17% | 62.09% | 64.70% |

Con cuota simulada, el conjunto entero de picks con EV≥5% acertaba 55.65% — parecido a lo
que ya veíamos en producción real (55.56%, ver `tennis_analisis_completo_2026-08-24.md`).
**Con cuota real, ese mismo conjunto acierta 40%, por debajo de cara o cruz.** La
explicación más probable: la cuota simulada se construyó con una regresión logística
sobre el **mismo tipo de información** que ya usa nuestro Elo (ranking oficial, muy
correlacionado con fuerza relativa) — cuando nuestro modelo "discrepaba" de esa cuota
simulada, en gran parte estaba discrepando de una versión ligeramente distinta de sí
mismo, no de una fuente de información realmente independiente. **Una casa de apuestas
real incorpora información que nuestro Elo no tiene** (lesiones, forma de último momento,
especialización por superficie más fina, movimiento de dinero, bajas de último momento) —
así que cuando nuestro modelo se aparta fuerte de la cuota real y "encuentra valor", es
mucho más probable que el modelo esté equivocado que que haya encontrado una ineficiencia
real del mercado. Esto es consistente con lo que ya veníamos viendo, cada vez con más
fuerza: primero en los 117 picks reales (EV+ 44.90% vs EV− 63.24%), y ahora, con la
prueba más dura posible (cuotas reales de casas de apuestas sobre 12,934 partidos), se
confirma que **el conjunto completo de "valor detectado" pierde en términos netos, no
solo rinde peor que el resto.**

**El matiz importante:** el bucket **verde** (alta certeza, `|prob-0.5|` grande) se
mantiene razonable incluso contra cuotas reales — entre 57.6% y 76.5% de accuracy según
la fórmula, muy lejos del 40% del pool completo. El problema no es "el modelo no sirve
para nada", es específicamente la **zona de certeza baja-a-media combinada con EV
alto/moderado** (que hoy cae mayormente en `amarillo` y en el pool sin filtrar) — ahí es
donde el EV declarado resulta más engañoso contra un mercado real.

---

## Paso 5 — Todavía no se activa nada

Igual que la vez pasada, no se tocó `tennis_improved.py`. Pero el hallazgo de este
documento es más grande que "qué fórmula de confianza conviene": **el conjunto de picks
con EV≥5% declarado, medido contra cuotas reales, pierde en términos netos (40% de
accuracy)**. Esto es una pregunta más de fondo que cuál variante de `_calc_confianza`
activar — toca directamente qué tan confiable es el EV como señal, independientemente de
qué fórmula lo use.

Dentro de ese contexto, la comparación entre fórmulas se sostiene y es, si acaso, más
clara que con datos simulados:

- **B (EV penaliza)** es la que mejor filtra ese problema — su mecanismo (penalizar EV
  alto en vez de premiarlo) apunta exactamente al patrón que las cuotas reales confirman:
  EV alto es más señal de error del modelo que de oportunidad real. Sigue siendo la más
  conservadora en volumen (612 de 7,139 picks con valor, ~8.6%).
- **A (solo probabilidad)** vuelve a quedar como punto medio sólido (1,076/7,139, ~15%),
  mejora clara sobre la actual sin necesitar el término de EV en absoluto.
- La fórmula **actual** vuelve a quedar última en las dos fuentes de cuota real.

**No se activó nada.** Antes de decidir cuál variante (si alguna) activar, vale la pena
discutir junto con vos si el problema de fondo no es solo la fórmula de confianza sino el
propio uso del EV como filtro de entrada (`MIN_EV`) — eso es una hipótesis nueva que
salió de este backtest, no algo para activar ahora, sino para eventualmente validar aparte
(por ejemplo, viendo qué pasaría si el gate de entrada a verde/amarillo exigiera más
certeza del modelo en vez de, o además de, EV mínimo).

---

*Nota: `tennis_improved.py` no fue modificado. Los archivos de cuotas descargados
(`tennis_odds_raw/`, `odds_full.pkl`, `odds_matched.json`) quedaron en la carpeta de
trabajo temporal, fuera de `src/data/` — no se movieron a producción.*
