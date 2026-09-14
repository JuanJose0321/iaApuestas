# Análisis completo — tenis, todo lo acumulado hasta el 24/08/2026

Análisis puramente descriptivo sobre los picks de tenis ya registrados y ya resueltos en
Supabase (tabla `apuestas`). No se corrió ningún backtest nuevo ni se tocó
`tennis_improved.py` — todo lo que sigue son datos ya existentes, cruzados y agrupados de
distintas formas.

## Metodología

- **Fuente:** tabla `apuestas` de Supabase, filtrada a `liga = "Tenis"` (133 de 135 filas
  totales; las otras 2 son de Eredivisie). Para accuracy solo se usan filas con
  `resultado` en `('ganada', 'perdida')` — se ignoran `pendiente` y `void`/`cashout`.
- **Género del jugador pickeado:** se extrajo el nombre del jugador de `pick_descripcion`
  (patrón `"<jugador> gana"`) y se buscó en `src/data/jugadores_por_genero.json` (2,467
  jugadores) por nombre completo normalizado, con fallback por apellido si no hubo match
  exacto. **131 de 133 filas son picks de tipo "X gana" (match winner)**; las otras 2 son
  picks de "Over N.5 games" (total de games), que no tienen un "jugador pickeado" y por
  lo tanto quedan fuera de los cortes de género y favorito/no favorito. De las 131, **el
  100% matcheó género** (0 "desconocido").
- **Superficie y formato:** se cruzaron con `predicciones_tenis` por nombre completo de
  los dos jugadores (o por apellido si no hubo match exacto). 126 de 133 filas matchearon;
  las 7 restantes (IDs 1, 2, 5, 7, 8, 11, 12) no tienen fila correspondiente en
  `predicciones_tenis` — son de la sesión de registro más antigua (09–10 de agosto), la
  misma que ya se había excluido en el análisis combinado anterior de Aug10+11. Se listan
  aparte en el Paso 3.
- **Favorito vs no favorito:** `prob_predicha` es la probabilidad que el modelo le asignó
  al lado efectivamente pickeado. `prob_predicha ≥ 0.50` ⇒ se pickeó al favorito del
  modelo; `< 0.50` ⇒ se pickeó en contra del favorito.
- **Día:** no existe ningún valor en `fecha_partido` (vacío en el 100% de las 133 filas),
  así que el "día" usado en todo este documento es la fecha de `fecha_registro` (día en
  que se cargó el pick en la app), no necesariamente el día calendario en que se jugó el
  partido. Ver advertencia en el Paso 3 — esto ya se sabía que era un problema para el
  9–11 de agosto específicamente.

---

## Paso 1 — Panorama general

| Métrica | Valor |
|---|---|
| Días distintos con datos (por `fecha_registro`) | 11 (09, 10, 11, 13, 17, 18, 19, 20, 21, 23, 24 de agosto) |
| Apuestas de tenis totales | 133 |
| Con resultado cargado (`ganada`/`perdida`) | 117 |
| `pendiente` | 16 (las 16 son del 24/08, hoy — normal, aún no hay resultado) |
| `void` / `cashout` | 0 |
| **Accuracy global** (117 resueltas) | **65/117 = 55.56%** |

### Accuracy día por día (fecha de registro)

| Día | Picks resueltos | Aciertos | % Acierto |
|---|---|---|---|
| 09/08 | 4 | 2 | 50.00% ⚠️ muestra insuficiente |
| 10/08 | 3 | 2 | 66.67% ⚠️ muestra insuficiente |
| 11/08 | 45 | 24 | 53.33% |
| 13/08 | 28 | 17 | 60.71% |
| 17/08 | 8 | 7 | 87.50% ⚠️ muestra insuficiente |
| 18/08 | 11 | 4 | 36.36% |
| 19/08 | 1 | 0 | 0.00% ⚠️ muestra insuficiente |
| 20/08 | 4 | 3 | 75.00% ⚠️ muestra insuficiente |
| 21/08 | 4 | 1 | 25.00% ⚠️ muestra insuficiente |
| 23/08 | 9 | 5 | 55.56% ⚠️ muestra insuficiente |

**¿Tendencia?** Comparando la primera mitad del período (09–13 agosto, n=80): **56.25%**
de acierto, contra la segunda mitad (17–23 agosto, n=37): **54.05%**. Prácticamente
idéntico — **no hay mejora ni empeoramiento real**, solo **mucha volatilidad día a día**
(de 0% a 87.5%), explicada casi por completo por lo chico que es el volumen diario (la
mayoría de los días tiene entre 1 y 11 picks). Los dos únicos días con volumen grande
(11/08 con 45 y 13/08 con 28) dan 53.33% y 60.71% — más parecidos entre sí que cualquiera
de los días chicos, como es esperable con más muestra.

---

## Paso 2 — Cortes (muestra completa, n=117 resueltas salvo que se indique lo contrario)

### 1. Las 4 estrategias

| Estrategia | Picks | Aciertos | % Acierto |
|---|---|---|---|
| Todos los picks | 117 | 65 | 55.56% |
| Prob ≥ 55% | 83 | 51 | 61.45% |
| Prob ≥ 60% | 43 | 29 | 67.44% |
| EV positivo | 49 | 22 | 44.90% |

El acierto **sube de forma monótona con el umbral de probabilidad** en los tres escalones,
y ahora con muestras de sobra (117 → 83 → 43, todas ≥10). Es la misma dirección que ya
había aparecido en los dos análisis anteriores más chicos (Aug10 solo y Aug10+11
combinado).

### 2. Género del jugador pickeado (ATP vs WTA)

Solo picks "X gana" con resultado cargado (n=115 de 117; los 2 restantes son "Over N.5
games", ver nota de mercado más abajo).

| Grupo | Picks | Aciertos | % Acierto |
|---|---|---|---|
| ATP (M) | 59 | 36 | 61.02% |
| WTA (F) | 56 | 29 | 51.79% |

Desglose por día:

| Día | ATP (M) | WTA (F) |
|---|---|---|
| 09/08 | 1/1 = 100% | 1/1 = 100% |
| 10/08 | 1/2 = 50% | 1/1 = 100% |
| 11/08 | 14/23 = 60.87% | 10/22 = 45.45% |
| 13/08 | 7/10 = 70.00% | 10/18 = 55.56% |
| 17/08 | 5/5 = 100% | 2/3 = 66.67% |
| 18/08 | 3/7 = 42.86% | 1/4 = 25.00% |
| 19/08 | 0/1 = 0% | — (0 picks) |
| 20/08 | 1/2 = 50% | 2/2 = 100% |
| 21/08 | 0/2 = 0% | 1/2 = 50% |
| 23/08 | 4/6 = 66.67% | 1/3 = 33.33% |

En 6 de 9 días comparables ATP rindió igual o mejor que WTA, en 2 fue al revés (20/08,
21/08) y en 1 empataron (09/08). Es más consistente que lo que había mostrado el análisis
de Aug10+11 (donde los dos únicos días se contradecían), pero **ver Paso 4**: el backtest
histórico sobre miles de partidos no encuentra ninguna asimetría real por género, así que
esto sigue siendo una diferencia a vigilar, no una conclusión.

### 3. EV predicho (positivo vs negativo/cero)

| Grupo | Picks | Aciertos | % Acierto |
|---|---|---|---|
| EV positivo | 49 | 22 | 44.90% |
| EV negativo o cero | 68 | 43 | 63.24% |

**Se sigue sosteniendo, y ahora con una muestra mucho más grande (n=49 y n=68, ambas
≥10) sigue yendo exactamente al revés de lo esperado**: EV positivo pierde más de lo que
gana. La brecha (~18 puntos) es del mismo orden que la que había mostrado el análisis de
Aug10 solo (~32 puntos) y más grande que la de Aug11 solo (~2 puntos) — con esta muestra
ya no depende de un solo día.

Un detalle que ayuda a entender el patrón: los picks con EV+ no tienen probabilidad más
baja que los de EV− — al contrario, tienen probabilidad promedio **más alta** (62.45% vs
58.47%), pero cuota promedio bastante más alta (2.06 vs 1.50). Es decir, el EV+ aparece
en los partidos donde el modelo **discrepa más fuerte con el mercado** (cuota generosa
para una probabilidad que el modelo ya consideraba alta), y son justo esos los que peor
resultado dan en la práctica.

### 4. Badge de confianza

| Badge | Picks | Aciertos | % Acierto |
|---|---|---|---|
| manual | 107 | 60 | 56.07% |
| amarillo | 6 | 3 | 50.00% ⚠️ muestra insuficiente, no sacar conclusiones |
| verde | 4 | 2 | 50.00% ⚠️ muestra insuficiente, no sacar conclusiones |

Con 107 de 117 filas en `manual`, este corte casi no aporta comparación real todavía —
`verde` y `amarillo` siguen siendo casos aislados.

### 5. Superficie y formato

**Sin variación posible**, igual que en el análisis anterior: de las 110 filas resueltas
que sí matchearon con `predicciones_tenis`, el **100% son `hard` / `best_of_3`**. Las
otras 7 filas resueltas no tienen superficie/formato conocido (ver Paso 3). No hay otra
superficie ni otro formato en toda la muestra acumulada hasta ahora — este corte sigue
sin poder armarse.

### 6. Favorito vs no favorito

| Grupo | Picks | Aciertos | % Acierto |
|---|---|---|---|
| Favorito (prob ≥ 50%) | 114 | 65 | 57.02% |
| No favorito (prob < 50%) | 1 | 0 | 0.00% ⚠️ un solo caso, no dice nada |

Apareció el **primer caso** en toda la historia de picks contra el favorito del modelo:
ID 109 (18/08), Juan Manuel Cerundolo (prob 29.5%, cuota 4.36, EV +28.7%) — perdió. Con
un solo dato no se puede sacar ninguna conclusión, pero es la primera vez que este corte
tiene algo que reportar más allá de "sin variación".

### Cruce: género × umbral de probabilidad (celdas con ≥10 picks)

| | Todos | Prob ≥ 55% | Prob ≥ 60% |
|---|---|---|---|
| ATP (M) | 59 picks, 61.02% | 40 picks, 72.50% | 19 picks, 78.95% |
| WTA (F) | 56 picks, 51.79% | 41 picks, 53.66% | 22 picks, 63.64% |

El patrón "sube con el umbral de probabilidad" **se sostiene dentro de los dos géneros
por separado**, con muestras ya razonables en las seis celdas (todas ≥19). Es la
confirmación más sólida de todo este análisis.

### Nota aparte: mercado (match winner vs total de games)

| Mercado | Picks | Aciertos | % Acierto |
|---|---|---|---|
| Match winner ("X gana") | 115 | 65 | 56.52% |
| Total games ("Over N.5") | 2 | 0 | 0.00% ⚠️ n=2, anecdótico |

Los 2 picks de total de games (IDs 1 y 5, ambos "Over" de la sesión más antigua) perdieron
los dos. Con n=2 no dice nada, solo se deja registrado porque son las únicas filas de este
tipo en toda la muestra.

---

## Paso 3 — Verificación de calidad de datos

- **Bug del commit `572ad33` (local/visitante desincronizados de pick_descripcion):**
  revisadas las 131 filas de tipo "X gana", **0 incoherencias** — en todas, el jugador
  pickeado aparece efectivamente como `local` o `visitante` de esa fila (match exacto o
  por apellido). **El bug no reapareció** en ninguna fila posterior al fix (11/08 14:27),
  ni tampoco en las filas anteriores al fix que quedaron en esta muestra.
- **Duplicados exactos (mismo partido + mismo día de registro):** 0 encontrados.
- **Duplicado histórico ya conocido:** IDs 7 y 12, "Elina Svitolina gana", registrados en
  días de registro distintos (09/08 y 10/08) — es el mismo duplicado que ya se había
  detectado y excluido en `tennis_patrones_agosto10_11.md`. No es un problema nuevo, pero
  como sigue estando en la tabla y se incluyó en los cálculos de este documento (a
  diferencia del análisis anterior que lo excluyó explícitamente), **estos dos picks
  cuentan dos veces el mismo partido** dentro del panorama general y de los cortes de
  arriba. Con n=117 el efecto es mínimo (1 partido de más, mismo resultado en ambas
  filas), pero se deja documentado.
- **Campos faltantes en filas con resultado cargado:** ninguno. Las 117 filas resueltas
  tienen `prob_predicha`, `ev_predicho`, `confianza_score`, `confianza_badge`, `cuota` y
  `stake` completos — no hay nulls que corregir.
- **Filas sin superficie/formato conocido:** IDs 1, 2, 5, 7, 8, 11, 12 (7 filas, todas de
  la sesión del 09–10/08) no matchean contra ninguna fila de `predicciones_tenis` —
  probablemente de antes de que quedara enlazado el log de predicciones con el registro
  de apuestas. Quedaron incluidas en el panorama general y en los cortes que no dependen
  de superficie/formato, pero **excluidas del corte de superficie/formato** (Paso 2.5).
- **Advertencia sobre el "día" usado en este análisis:** `fecha_partido` está vacío en el
  100% de las 133 filas, así que todo el análisis día-por-día usa `fecha_registro` (día
  en que se cargó el pick) como proxy. Ya se sabía, por el análisis de Aug10+11, que esto
  es impreciso para esa franja puntual: los 48 partidos de esa tanda se registraron **todos
  el 11/08 entre 07:41 y 07:46**, aunque 35 de ellos correspondían a partidos jugados
  realmente el 10/08 (verificado entonces contra una fuente externa). Esto **no se pudo
  re-verificar para el resto del período** (13, 17–24 de agosto) por no tener una lista
  externa de resultados reales para esos días — así que el desglose "día por día" de este
  documento debe leerse como **día de registro**, no necesariamente día de partido, y
  probablemente **subestima el acierto del "10/08" y lo mezcla con el "11/08"** de la
  misma forma que ya se documentó antes. No afecta los cortes agregados (estrategias,
  género, EV, etc.), que no dependen de a qué día calendario se le asigna cada fila.

Ningún otro problema de calidad detectado (no hay filas con `resultado` fuera de los 4
valores esperados, no hay `stake`/`cuota` en cero o negativos, `pick_tipo` es "TENIS" en
el 100% de las filas).

---

## Paso 4 — Comparación contra el backtest histórico

Referencia (`report_tennis_audit.md`, sección 13; `tennis_backtest_results.md`):
motor de producción actual (Elo con burn-in de **62,128 partidos históricos 2015–2026** +
decay por inactividad + H2H, ambos activos), evaluado walk-forward sobre los **14,320**
partidos reales de 2024–2026: **Brier 0.21895, accuracy 64.21%**.

| | Backtest de referencia | Producción real (este análisis) |
|---|---|---|
| Accuracy | 64.21% | 55.56% |
| n | 14,320 (Elo calibrado sobre 62,128) | 117 |

**La accuracy real está 8.65 puntos por debajo del backtest de referencia.** Antes de
sacar ninguna conclusión, dos datos del propio backtest ayudan a explicar buena parte de
esa brecha:

1. **El backtest desglosa accuracy por lo parejo que estaba el partido** (gap de Elo entre
   los dos jugadores): partidos desbalanceados (gap>150) aciertan **79.82%**, moderados
   (50-150) **62.88%**, y partidos **parejos (gap<50) apenas 51.73%** — casi coin-flip,
   por definición. La muestra real de picks tiene una mediana de `prob_predicha` de
   **57.85%**, y el 63% de los picks (74 de 117) caen en la banda 50–60% de probabilidad —
   es decir, **el usuario elige mayormente partidos parejos**, justo la categoría que el
   propio backtest ya marca como la más cercana a azar. El 55.56% real está mucho más
   cerca del 51.73% de esa categoría específica que del 64.21% general (que mezcla
   partidos parejos con desbalanceados).
2. **El backtest también desglosa por superficie:** Hard 60.60% (la *más baja* de las
   tres, contra Clay 61.32% y Grass 62.23%). La muestra real es 100% hard (ver Paso 2.5),
   así que la composición de superficie de la muestra ya empuja el accuracy esperado
   hacia abajo relativo al 64.21% general, aunque no alcanza para explicar toda la
   brecha por sí sola.
3. **Calibración de la muestra real:** la probabilidad promedio que el modelo le asignó al
   lado pickeado es 60.13%, contra un 55.56% de acierto real — una sobreconfianza de
   **4.58 puntos** en este batch. Es coherente con el punto 1 (partidos parejos son
   más difíciles de calibrar bien con esta cantidad de historial por jugador) más que con
   un problema de calibración general del modelo (que el backtest de 62,128 partidos ya
   descarta).

**En voz alta, sin conclusión firme todavía:** con solo 117 datos reales es imposible
separar "esto es simplemente lo que pasa cuando uno elige partidos parejos y busca valor,
consistente con lo que el propio backtest predeciría para esa franja" de "hay algo
específico del proceso de selección manual del usuario (o del momento del mercado en que
se cargan las cuotas) que rinde peor de lo esperado incluso para partidos parejos". La
diferencia de 8.65pp es grande, pero el punto 1 por sí solo (51.73% esperado en partidos
parejos vs 55.56% real) sugiere que buena parte — quizás la mayor parte — de la brecha es
composición de muestra, no necesariamente una señal de alarma.

---

## Paso 5 — Qué se puede mejorar

### Ya hay evidencia suficiente para decirlo con confianza

1. **El umbral de probabilidad predice acierto de forma consistente y ahora con muestra
   grande.** 55.56% (todos, n=117) → 61.45% (≥55%, n=83) → 67.44% (≥60%, n=43). Se
   sostiene dentro de ATP (61%→72.5%→79%) y dentro de WTA (52%→54%→64%) por separado, con
   todas las celdas ≥19. Esto ya se había visto en los dos análisis anteriores más chicos
   y se repite limpio con el triple de datos. **Vale la pena que, al elegir qué apostar,
   el umbral de probabilidad pese más que hasta ahora** — no como cambio al motor, sino
   como criterio propio del usuario al decidir qué picks registrar/jugar.
2. **El primer pick contra el favorito del modelo (ID 109) perdió.** Con n=1 no prueba
   nada por sí solo, pero es consistente con el patrón de probabilidad de arriba: apostar
   contra el favorito implica por definición una probabilidad más baja.

### Dudas abiertas (necesitan más datos o hay señal contradictoria — no tocar el motor)

1. **EV positivo sigue rindiendo peor que EV negativo/cero, y ya con muestra grande
   (n=49 vs n=68, ambas ≥10) — el patrón es demasiado consistente para ignorarlo, pero
   demasiado extraño para actuar sobre él sin backtestearlo.** Los picks EV+ tienen
   probabilidad promedio *más alta*, no más baja, que los EV−, así que no es simplemente
   "el EV+ favorece partidos parejos". Lo que sí los distingue es una cuota mucho más
   generosa relativa a lo que el modelo cree (mayor divergencia modelo-vs-mercado).
   **Hipótesis a validar después con `backtest_tennis.py`** (no activar nada todavía): ¿el
   modelo está sobreconfiado específicamente en los partidos donde su probabilidad se
   aleja mucho de la probabilidad implícita en la cuota? Se podría probar segmentando el
   backtest histórico por el gap entre `prob_modelo` y `prob_implícita_cuota` (si hay
   cuotas históricas disponibles) y comparando Brier/accuracy en el segmento de mayor
   divergencia contra el resto — el mismo tipo de análisis de calibración por segmento
   que ya se hizo para `shrink_elo` y Elo por superficie, que en su momento se descartaron
   por no sostenerse en el backtest.
2. **Género (ATP vs WTA): la brecha (61.02% vs 51.79%) es ahora más consistente día a día
   que en el análisis anterior, pero sigue contradicha por el backtest histórico**, que
   sobre 14,320 partidos no encuentra ninguna asimetría real (F 64.43% vs M 64.01%, 0.4pp,
   "dentro de ruido"). Con una fuente mucho más grande diciendo que no debería haber
   diferencia, lo más prudente es seguir tratando esto como ruido de muestra chica o
   sesgo de qué partidos WTA/ATP elige registrar el usuario, no como una señal real del
   modelo — exactamente el mismo criterio con el que se descartaron `shrink_elo` y Elo
   por superficie en su momento (el backtest grande no lo sostiene).
3. **Badge `verde`/`amarillo` vs `manual`:** siguen con muestra ínfima (n=4 y n=6). No hay
   forma de sacar ninguna conclusión todavía — haría falta bastante más volumen de picks
   con valor detectado por el modelo (verde/amarillo) para comparar contra los manuales.
4. **Superficie y formato:** sigue sin haber ninguna variación en la muestra acumulada
   (100% hard / best_of_3). El backtest ya mostró que hard es la superficie de *menor*
   accuracy relativa (60.60% vs 61-62% en clay/grass) — si en algún momento el usuario
   empieza a registrar partidos en otra superficie, vale la pena repetir este corte,
   porque el propio backtest sugiere que podría rendir distinto.
5. **Favorito vs no favorito:** prácticamente sin variación (1 solo caso en contra del
   favorito en 133 picks). Es más un patrón de comportamiento del usuario (casi siempre
   pickea al favorito del modelo) que algo que se pueda evaluar con datos todavía.
6. **Tendencia temporal:** no hay mejora ni empeoramiento claro (56.25% primera mitad del
   período vs 54.05% segunda mitad) — estable, pero con muestra chica por día. Vale la
   pena seguir mirando esto a medida que se acumulen más días, más que sacar una
   conclusión ahora.

---

*Nota: análisis puramente descriptivo sobre 133 partidos de tenis acumulados hasta el
24/08/2026. No se modificó `tennis_improved.py` ni se activó ningún cambio del motor. La
única hipótesis que amerita un backtest futuro es la del punto 1 de "dudas abiertas" (EV
vs divergencia modelo-mercado) — se deja propuesta, no ejecutada.*
